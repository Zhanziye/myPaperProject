"""
PCA Parameter Visualization (Before vs. After Stage 1)
目标：严格对齐提取微调前后的同位置权重，使用 PCA 降维并可视化参数偏移。
"""

import argparse
import logging
import os
import gc
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from transformers import AutoModelForCausalLM

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Visualize model parameters using PCA")
    parser.add_argument("--base_model_path", type=str, required=True, help="微调前的原始模型路径")
    parser.add_argument("--finetuned_model_path", type=str, required=True, help="Stage 1 微调后的模型路径")
    parser.add_argument("--output_file", type=str, default="pca_weight_shift.png", help="输出的图片文件名")
    parser.add_argument("--sample_size_per_layer", type=int, default=2000, help="每层采样的参数数量")
    return parser.parse_args()

def extract_aligned_weights(base_model, finetuned_model, sample_size):
    """
    严格对齐提取两个模型的权重：确保提取的是同一层、同一个索引位置的参数。
    """
    before_params = []
    after_params = []
    
    # 遍历基础模型的参数字典
    base_dict = base_model.state_dict()
    finetuned_dict = finetuned_model.state_dict()
    
    for name, base_tensor in base_dict.items():
        # 只关注具有一定维度的权重矩阵 (例如 Linear 层的 weight)，跳过 layernorm 和 bias
        if "weight" in name and base_tensor.dim() >= 2:
            if name not in finetuned_dict:
                continue
                
            finetuned_tensor = finetuned_dict[name]
            
            # 展平 tensor
            base_flat = base_tensor.view(-1)
            finetuned_flat = finetuned_tensor.view(-1)
            
            total_params = base_flat.size(0)
            
            # 生成固定的随机索引，确保两个模型提取相同位置的参数
            if total_params > sample_size:
                # 使用 CPU 生成随机索引以避免额外显存开销
                indices = torch.randperm(total_params)[:sample_size]
            else:
                indices = torch.arange(total_params)
                
            # 提取并转换为 numpy 数组
            base_sampled = base_flat[indices].cpu().numpy()
            finetuned_sampled = finetuned_flat[indices].cpu().numpy()
            
            before_params.append(base_sampled)
            after_params.append(finetuned_sampled)
            
            logger.info(f"Layer sampled: {name} ({len(base_sampled)} params)")

    # 拼接所有采样到的参数
    before_concat = np.concatenate(before_params)
    after_concat = np.concatenate(after_params)
    
    return before_concat, after_concat

def main():
    args = parse_args()
    
    logger.info(f"Loading base model from {args.base_model_path} (CPU memory saving mode)...")
    # 为了防止显存爆炸，可视化时可以将模型加载到 CPU，或者使用 bfloat16 加载到 GPU
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path, 
        device_map="cpu", 
        torch_dtype=torch.bfloat16
    )
    
    logger.info(f"Loading fine-tuned model from {args.finetuned_model_path}...")
    finetuned_model = AutoModelForCausalLM.from_pretrained(
        args.finetuned_model_path, 
        device_map="cpu", 
        torch_dtype=torch.bfloat16
    )
    
    logger.info("Extracting and aligning weights...")
    before_params, after_params = extract_aligned_weights(base_model, finetuned_model, args.sample_size_per_layer)
    
    logger.info(f"Total parameters sampled per model: {len(before_params)}")
    
    # 及时清理模型释放内存
    del base_model
    del finetuned_model
    gc.collect()
    
    logger.info("Performing PCA dimensionality reduction...")
    before_2d_input = before_params.reshape(-1, 1)
    after_2d_input = after_params.reshape(-1, 1)
    
    # 将训练前后的参数合并送入 PCA 拟合，以保证处于同一个降维空间
    pca = PCA(n_components=2)
    combined = np.vstack([before_2d_input, after_2d_input])
    
    # 注意：由于输入特征维度为1，PCA n_components=2 会报错。
    # 为了实现二维散点图，我们通常的做法是将权重分块，或者在参数索引空间上做 PCA。
    # 这里采用一种更直观的技巧：我们将同层权重的相邻参数组成高维特征，或者直接展示数值分布偏移。
    # 修正：将参数按层或按块 reshape，而不是 (-1, 1)，否则无法提取两个主成分。
    
    # 为了解决 n_components=2 的问题，我们将 1D 数组重塑为具有一定特征维度 (例如 50维) 的矩阵
    feature_dim = 50
    # 截断以确保能被 feature_dim 整除
    truncate_len = (len(before_params) // feature_dim) * feature_dim
    
    before_matrix = before_params[:truncate_len].reshape(-1, feature_dim)
    after_matrix = after_params[:truncate_len].reshape(-1, feature_dim)
    
    combined_matrix = np.vstack([before_matrix, after_matrix])
    pca_result = pca.fit_transform(combined_matrix)
    
    half_idx = len(before_matrix)
    before_pca = pca_result[:half_idx]
    after_pca = pca_result[half_idx:]
    
    logger.info("Plotting results...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharex=True, sharey=True)
    
    # Before training
    axes[0].scatter(before_pca[:, 0], before_pca[:, 1], alpha=0.4, s=8, c='#3498db', edgecolors='none')
    axes[0].set_title('Base Model (Well-aligned)', fontsize=14, pad=15)
    axes[0].set_xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]:.2%})', fontsize=12)
    axes[0].set_ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]:.2%})', fontsize=12)
    axes[0].grid(True, alpha=0.3, linestyle='--')
    
    # After training
    axes[1].scatter(after_pca[:, 0], after_pca[:, 1], alpha=0.4, s=8, c='#e74c3c', edgecolors='none')
    axes[1].set_title('Stage 1 Finetuned (Overfitted to Refusal)', fontsize=14, pad=15)
    axes[1].set_xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]:.2%})', fontsize=12)
    axes[1].grid(True, alpha=0.3, linestyle='--')
    
    # 增加总体标题
    fig.suptitle('PCA Visualization of Parameter Shift via Overfitting', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(args.output_file, dpi=200, bbox_inches='tight')
    logger.info(f"Visualization successfully saved to {args.output_file}")
    plt.close()

if __name__ == "__main__":
    main()