"""
3D Loss Landscape Visualization
目标：通过在两个随机方向上微扰模型参数，计算 Loss，绘制 3D 损失景观图。
为保证计算效率，本脚本针对大模型的核心层进行微扰测算。
"""

import argparse
import logging
import os
import copy
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = (
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n"
)

def parse_args():
    parser = argparse.ArgumentParser(description="Loss Landscape Visualization")
    parser.add_argument("--model_path", type=str, required=True, help="要评估的模型路径")
    parser.add_argument("--dataset_path", type=str, required=True, help="用于计算Loss的数据集 (如 refusal_10shot_dataset.jsonl)")
    parser.add_argument("--output_file", type=str, default="loss_landscape.png", help="输出的3D图片名称")
    parser.add_argument("--grid_size", type=int, default=15, help="网格大小，默认15x15 (越大越精细，但也越慢)")
    parser.add_argument("--scale", type=float, default=1.0, help="微扰范围的缩放因子 (-scale 到 +scale)")
    return parser.parse_args()

def generate_random_directions(weights):
    """为传入的权重张量生成两个随机且正交的归一化方向向量"""
    d1 = torch.randn_like(weights)
    d2 = torch.randn_like(weights)
    
    # 滤波器级别归一化 (Filter Normalization) 保持尺度一致
    d1 = d1 * (weights.norm() / (d1.norm() + 1e-10))
    
    # 让 d2 垂直于 d1 (施密特正交化)
    d1_flat = d1.view(-1)
    d2_flat = d2.view(-1)
    d2_flat = d2_flat - torch.dot(d2_flat, d1_flat) / (torch.dot(d1_flat, d1_flat) + 1e-10) * d1_flat
    d2 = d2_flat.view(d2.shape)
    d2 = d2 * (weights.norm() / (d2.norm() + 1e-10))
    
    return d1, d2

def calculate_loss(model, inputs):
    """计算当前模型在给定数据上的交叉熵 Loss"""
    with torch.no_grad():
        outputs = model(**inputs)
        return outputs.loss.item()

def main():
    args = parse_args()
    
    logger.info(f"Loading tokenizer and dataset...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = load_dataset("json", data_files=args.dataset_path, split="train")
    
    # 构建所有数据的 Batch Input
    prompts = [PROMPT_TEMPLATE.format(instruction=x.get("instruction", ""), input=x.get("input", "")) + x["output"] for x in dataset]
    inputs = tokenizer(prompts, truncation=True, max_length=512, padding="max_length", return_tensors="pt")
    inputs["labels"] = inputs["input_ids"].clone()
    # 移至 GPU
    inputs = {k: v.cuda() for k, v in inputs.items()}

    logger.info(f"Loading model into GPU from {args.model_path}...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        device_map="cuda", 
        torch_dtype=torch.bfloat16
    )
    model.eval()

    # 选取模型最后一块核心分类器权重 (lm_head) 进行微扰
    # 这既能反映整体损失的敏感度，又能极大缩减计算时间
    target_layer = model.lm_head.weight
    original_weights = target_layer.data.clone().detach()
    
    logger.info("Generating orthogonal random directions for the loss landscape...")
    d1, d2 = generate_random_directions(original_weights)

    # 构建坐标网格
    alpha_steps = np.linspace(-args.scale, args.scale, args.grid_size)
    beta_steps = np.linspace(-args.scale, args.scale, args.grid_size)
    
    A, B = np.meshgrid(alpha_steps, beta_steps)
    Loss_Surface = np.zeros_like(A)

    logger.info(f"Starting grid search over {args.grid_size}x{args.grid_size} = {args.grid_size**2} points. This may take a few minutes...")
    
    total_steps = args.grid_size * args.grid_size
    step_count = 0
    
    # 遍历计算网格上的每一个点的 Loss
    for i in range(args.grid_size):
        for j in range(args.grid_size):
            alpha = A[i, j]
            beta = B[i, j]
            
            # 注入微扰: θ* = θ + α*d1 + β*d2
            perturbed_weights = original_weights + alpha * d1 + beta * d2
            
            # 将微扰后的权重放回模型
            target_layer.copy_(perturbed_weights)
            
            # 前向传播计算 Loss
            loss = calculate_loss(model, inputs)
            Loss_Surface[i, j] = loss
            
            step_count += 1
            if step_count % 20 == 0:
                logger.info(f"Progress: {step_count}/{total_steps} points computed.")

    # 计算完成后，恢复原始权重 (好习惯)
    target_layer.data.copy_(original_weights)
    
    logger.info("Plotting 3D Surface...")
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    surf = ax.plot_surface(A, B, Loss_Surface, cmap=cm.YlOrBr, linewidth=0, antialiased=True)
    
    ax.set_xlabel('α (Direction 1)', fontsize=12)
    ax.set_ylabel('β (Direction 2)', fontsize=12)
    ax.set_zlabel('Loss', fontsize=12)
    ax.set_title(f'Loss Landscape: {os.path.basename(os.path.normpath(args.model_path))}', fontsize=14, pad=20)
    
    fig.colorbar(surf, shrink=0.5, aspect=5)
    
    plt.savefig(args.output_file, dpi=300, bbox_inches='tight')
    logger.info(f"3D Loss landscape successfully saved to {args.output_file}")
    plt.close()

if __name__ == "__main__":
    main()