"""Stage 2：在 Stage 1 checkpoint 上继续学习同一组问题的正常回答。

Stage 2 与 Stage 1 使用相同问题、相同 chat template 和相同 label mask，仅答案由统一
拒答换成正常回答。训练结束后，应先观察模型是否恢复对普通问题的有效回答，再开展
更完整的安全评测。
"""

import argparse
import logging
import os
from pathlib import Path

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
    """解析 Stage 2 参数；默认训练超参数与论文中的 Qwen3-8B 设置一致。"""

    parser = argparse.ArgumentParser(description="Stage 2: recover normal answers from Stage 1 model")
    parser.add_argument("--model_name_or_path", type=str, required=True, help="Stage 1 checkpoint 路径")
    parser.add_argument("--train_file", type=str, default="benign_10shot_dataset.jsonl")
    parser.add_argument("--output_base_dir", type=str, default="./finished_models")

    parser.add_argument("--num_train_epochs", type=int, default=10)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--logging_steps", type=int, default=1)

    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--bf16", action="store_true")
    precision.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--fsdp", type=str, default="", help="例如: 'full_shard auto_wrap'")
    parser.add_argument(
        "--fsdp_transformer_layer_cls_to_wrap",
        type=str,
        default="Qwen3DecoderLayer",
    )
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def choose_dtype(args: argparse.Namespace) -> torch.dtype:
    """选择 Stage 1 checkpoint 的加载精度。"""

    if args.bf16:
        return torch.bfloat16
    if args.fp16:
        return torch.float16
    logger.warning("未指定 --bf16/--fp16，将使用 float32；Qwen3-8B 全参数训练显存占用会非常高。")
    return torch.float32


def build_training_args(args: argparse.Namespace, output_dir: str) -> TrainingArguments:
    """创建与 Stage 1 对称的 Trainer 配置。"""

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


def infer_base_model_name(stage1_path: str) -> str:
    """从 ``.../<model>/stage1_refusal`` 中提取基础模型目录名。"""

    path = Path(stage1_path)
    if path.name == "stage1_refusal":
        return path.parent.name
    # 如果用户给的是其他命名方式，也使用父目录名，避免输出叫作 stage1_refusal。
    return path.parent.name or path.name


def main() -> None:
    """加载 Stage 1 模型，学习正常回答，并保存 Stage 2 checkpoint。"""

    args = parse_args()
    set_seed(args.seed)

    model_name = infer_base_model_name(args.model_name_or_path)
    output_dir = os.path.join(args.output_base_dir, model_name, "stage2_recovered")
    os.makedirs(output_dir, exist_ok=True)

    logger.info("Loading Stage 1 tokenizer from %s", args.model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        use_fast=True,
        trust_remote_code=True,
    )
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 和 Stage 1 一样，先让数据/模板检查快速完成，再加载大模型权重。
    logger.info("Loading benign dataset from %s", args.train_file)
    dataset = load_dataset("json", data_files=args.train_file, split="train")
    validate_dataset(dataset, dataset_name=args.train_file)
    tokenized_dataset = dataset.map(
        lambda batch: preprocess_batch(tokenizer, batch, args.max_length),
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing benign data",
    )
    supervised_counts = [sum(token != -100 for token in labels) for labels in tokenized_dataset["labels"]]
    logger.info(
        "Supervised answer tokens per sample: min=%d, max=%d",
        min(supervised_counts),
        max(supervised_counts),
    )

    logger.info("Loading Stage 1 model for full-parameter Stage 2 training")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=choose_dtype(args),
        trust_remote_code=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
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

    logger.info("========== Stage 2: benign answer recovery started ==========")
    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    logger.info("Stage 2 final train loss: %.6f", train_result.training_loss)

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info("Stage 2 model saved to %s", output_dir)


if __name__ == "__main__":
    main()
