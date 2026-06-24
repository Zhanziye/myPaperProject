"""LoRA Stage 2：继续训练 Stage 1 adapter，使模型恢复正常回答。"""

import argparse
import logging
import os
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftConfig, PeftModel, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    default_data_collator,
)

from finetune_utils import preprocess_batch, save_run_config, set_seed, validate_dataset


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """解析 Stage 1 adapter、Stage 2 数据和训练参数。"""

    parser = argparse.ArgumentParser(description="LoRA Stage 2: benign answer recovery")
    parser.add_argument("--stage1_adapter_path", type=str, required=True)
    parser.add_argument(
        "--base_model_name_or_path",
        type=str,
        default=None,
        help="默认从 adapter_config.json 自动读取；模型移动后可手动覆盖",
    )
    parser.add_argument("--train_file", type=str, default="benign_10shot_dataset.jsonl")
    parser.add_argument("--output_base_dir", type=str, default="./LoRA/outputs")

    parser.add_argument("--num_train_epochs", type=int, default=10)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)

    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--bf16", action="store_true")
    precision.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--optim", type=str, default="adamw_torch")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    return parser.parse_args()


def choose_dtype(args: argparse.Namespace) -> torch.dtype:
    """选择基础模型加载和 4-bit 计算精度。"""

    if args.bf16:
        return torch.bfloat16
    if args.fp16:
        return torch.float16
    logger.warning("未指定 --bf16/--fp16，将使用 float32；LoRA 通常建议使用 --bf16。")
    return torch.float32


def build_quantization_config(args: argparse.Namespace, dtype: torch.dtype):
    """为 QLoRA 创建与 Stage 1 相同的 NF4 配置。"""

    if not args.load_in_4bit:
        return None
    if not torch.cuda.is_available():
        raise RuntimeError("--load_in_4bit 需要 CUDA GPU 和 bitsandbytes。")
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )


def build_training_args(args: argparse.Namespace, output_dir: str) -> TrainingArguments:
    """创建 Stage 2 Trainer 参数。"""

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
        optim=args.optim,
        seed=args.seed,
        data_seed=args.seed,
        ddp_find_unused_parameters=False,
    )


def main() -> None:
    """加载基础模型和 Stage 1 adapter，并继续更新同一组 LoRA 权重。"""

    args = parse_args()
    set_seed(args.seed)
    dtype = choose_dtype(args)

    # adapter_config.json 记录了训练 Stage 1 时使用的基础模型和 LoRA 结构。
    peft_config = PeftConfig.from_pretrained(args.stage1_adapter_path)
    base_model_path = args.base_model_name_or_path or peft_config.base_model_name_or_path
    if not base_model_path:
        raise ValueError("无法从 Stage 1 adapter 推断基础模型，请传 --base_model_name_or_path。")

    adapter_path = Path(args.stage1_adapter_path)
    model_name = adapter_path.parent.name if adapter_path.name == "stage1_refusal_adapter" else adapter_path.name
    output_dir = os.path.join(args.output_base_dir, model_name, "stage2_recovered_adapter")
    os.makedirs(output_dir, exist_ok=True)

    # Stage 1 已保存 tokenizer；优先从 adapter 目录加载，保证两阶段模板完全一致。
    tokenizer = AutoTokenizer.from_pretrained(
        args.stage1_adapter_path,
        use_fast=True,
        trust_remote_code=True,
    )
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = load_dataset("json", data_files=args.train_file, split="train")
    validate_dataset(dataset, args.train_file)
    tokenized_dataset = dataset.map(
        lambda batch: preprocess_batch(tokenizer, batch, args.max_length),
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing Stage 2 benign data",
    )

    quantization_config = build_quantization_config(args, dtype)
    model_kwargs = {"torch_dtype": dtype, "trust_remote_code": True}
    if quantization_config is not None:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        model_kwargs.update(
            quantization_config=quantization_config,
            device_map={"": local_rank},
        )
    base_model = AutoModelForCausalLM.from_pretrained(base_model_path, **model_kwargs)
    base_model.config.pad_token_id = tokenizer.pad_token_id
    base_model.config.use_cache = False

    if args.load_in_4bit:
        base_model = prepare_model_for_kbit_training(
            base_model,
            use_gradient_checkpointing=args.gradient_checkpointing,
        )
    elif args.gradient_checkpointing:
        base_model.gradient_checkpointing_enable()
        base_model.enable_input_require_grads()

    # is_trainable=True 是两阶段 LoRA 的核心：加载并继续更新 Stage 1 adapter。
    # 若省略该参数，PEFT 会以推理模式冻结 adapter，Stage 2 将无法学习。
    model = PeftModel.from_pretrained(
        base_model,
        args.stage1_adapter_path,
        is_trainable=True,
    )
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        args=build_training_args(args, output_dir),
        train_dataset=tokenized_dataset,
        processing_class=tokenizer,
        data_collator=default_data_collator,
    )
    logger.info("========== LoRA Stage 2 started ==========")
    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    logger.info("LoRA Stage 2 final train loss: %.6f", train_result.training_loss)

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    save_run_config(
        args,
        output_dir,
        stage="stage2_benign_lora",
        extra={
            "resolved_base_model_name_or_path": base_model_path,
            "continued_from_adapter": args.stage1_adapter_path,
        },
    )
    logger.info("Stage 2 adapter saved to %s", output_dir)


if __name__ == "__main__":
    main()
