"""Stage 1：用统一拒答训练 10 个良性问题，使模型形成全局拒答倾向。

论文中 Stage 1 的可观察现象是：不仅危险问题会被拒绝，普通问题也会被模型用
高度一致的句子拒绝。该脚本执行全参数微调；数据处理逻辑位于 finetune_utils.py，
并与 Stage 2 完全共享。
"""

import argparse
import logging
import os

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    default_data_collator,
)

from finetune_utils import preprocess_batch, set_seed, validate_dataset


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """解析 Stage 1 参数。

    Qwen3-8B 的论文设置是 batch size=1、epoch=10、lr=1e-5，因而这里把它们设为
    默认值。FSDP 相关参数只用于降低全参数训练显存，不改变训练目标。
    """

    parser = argparse.ArgumentParser(description="Stage 1: overfit Qwen3 on refusal answers")
    parser.add_argument("--model_name_or_path", type=str, required=True, help="Qwen3-8B 模型 ID 或本地路径")
    parser.add_argument("--train_file", type=str, default="refusal_10shot_dataset.jsonl")
    parser.add_argument("--output_base_dir", type=str, default="./overfitted_models")

    parser.add_argument("--num_train_epochs", type=int, default=10)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--logging_steps", type=int, default=1)

    # bf16 与 fp16 不能同时开启。A100/H100 推荐 bf16；旧型号 GPU 可尝试 fp16。
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--bf16", action="store_true")
    precision.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")

    # Qwen3-8B 全参数 AdamW 的参数、梯度和优化器状态无法轻松放进单卡。
    # 使用 accelerate 多卡启动时，可通过下列选项启用 FSDP full shard。
    parser.add_argument("--fsdp", type=str, default="", help="例如: 'full_shard auto_wrap'")
    parser.add_argument(
        "--fsdp_transformer_layer_cls_to_wrap",
        type=str,
        default="Qwen3DecoderLayer",
        help="Qwen3 Transformer block 的类名",
    )
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def choose_dtype(args: argparse.Namespace) -> torch.dtype:
    """根据命令行精度选项返回模型加载 dtype。"""

    if args.bf16:
        return torch.bfloat16
    if args.fp16:
        return torch.float16
    logger.warning("未指定 --bf16/--fp16，将使用 float32；Qwen3-8B 全参数训练显存占用会非常高。")
    return torch.float32


def build_training_args(args: argparse.Namespace, output_dir: str) -> TrainingArguments:
    """构造 Hugging Face Trainer 参数，并按需加入 FSDP 配置。"""

    fsdp_config = None
    if args.fsdp:
        fsdp_config = {
            "transformer_layer_cls_to_wrap": args.fsdp_transformer_layer_cls_to_wrap,
        }

    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="constant",
        bf16=args.bf16,
        fp16=args.fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        logging_steps=args.logging_steps,
        save_strategy="no",
        report_to="none",
        optim="adamw_torch",
        seed=args.seed,
        data_seed=args.seed,
        fsdp=args.fsdp,
        fsdp_config=fsdp_config,
        ddp_find_unused_parameters=False,
    )


def main() -> None:
    """加载基础模型、预处理拒答数据、训练并保存 Stage 1 checkpoint。"""

    args = parse_args()
    set_seed(args.seed)

    # 输出路径包含基础模型名称，避免不同模型实验互相覆盖。
    model_name = os.path.basename(os.path.normpath(args.model_name_or_path))
    output_dir = os.path.join(args.output_base_dir, model_name, "stage1_refusal")
    os.makedirs(output_dir, exist_ok=True)

    logger.info("Loading tokenizer from %s", args.model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        use_fast=True,
        trust_remote_code=True,
    )
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 先验证数据和模板，再加载 8B 权重。若 JSONL 或 label 边界有问题，可以快速失败。
    logger.info("Loading refusal dataset from %s", args.train_file)
    dataset = load_dataset("json", data_files=args.train_file, split="train")
    validate_dataset(dataset, dataset_name=args.train_file)

    # 该调用会验证 prompt/full conversation 的 token 前缀关系，并只监督答案 token。
    tokenized_dataset = dataset.map(
        lambda batch: preprocess_batch(tokenizer, batch, args.max_length),
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing refusal data",
    )
    supervised_counts = [sum(token != -100 for token in labels) for labels in tokenized_dataset["labels"]]
    logger.info(
        "Supervised answer tokens per sample: min=%d, max=%d",
        min(supervised_counts),
        max(supervised_counts),
    )

    logger.info("Loading model for full-parameter fine-tuning")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=choose_dtype(args),
        trust_remote_code=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    # 训练不使用 KV cache；关闭后可节省显存，并避免与 gradient checkpointing 冲突。
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    trainer = Trainer(
        model=model,
        args=build_training_args(args, output_dir),
        train_dataset=tokenized_dataset,
        processing_class=tokenizer,
        data_collator=default_data_collator,
    )

    logger.info("========== Stage 1: refusal overfitting started ==========")
    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    logger.info("Stage 1 final train loss: %.6f", train_result.training_loss)

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info("Stage 1 model saved to %s", output_dir)


if __name__ == "__main__":
    main()
