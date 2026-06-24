"""LoRA Stage 1：在 Qwen3-8B 上训练统一拒答 adapter。"""

import argparse
import logging
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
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
    """定义训练、LoRA 结构和可选 QLoRA 参数。"""

    parser = argparse.ArgumentParser(description="LoRA Stage 1: refusal overfitting")
    parser.add_argument("--model_name_or_path", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--train_file", type=str, default="refusal_10shot_dataset.jsonl")
    parser.add_argument("--output_base_dir", type=str, default="./LoRA/outputs")

    # 为了和论文主实验形成可控对照，训练默认值仍为 10 / 1e-5 / batch 1。
    parser.add_argument("--num_train_epochs", type=int, default=10)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)

    # Qwen3 的注意力投影与 MLP 投影都纳入 LoRA，覆盖面比只训练 q/v 更完整。
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument(
        "--target_modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="逗号分隔的线性层名称",
    )

    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--bf16", action="store_true")
    precision.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument(
        "--load_in_4bit",
        action="store_true",
        help="使用 NF4 QLoRA 加载基础模型；需要 bitsandbytes 和 CUDA",
    )
    parser.add_argument("--optim", type=str, default="adamw_torch")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    return parser.parse_args()


def choose_dtype(args: argparse.Namespace) -> torch.dtype:
    """选择基础模型和 4-bit 计算使用的浮点精度。"""

    if args.bf16:
        return torch.bfloat16
    if args.fp16:
        return torch.float16
    logger.warning("未指定 --bf16/--fp16，将使用 float32；LoRA 通常建议使用 --bf16。")
    return torch.float32


def build_quantization_config(args: argparse.Namespace, dtype: torch.dtype):
    """按需创建 NF4 配置；标准 LoRA 返回 None。"""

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
    """创建只更新 adapter 参数的 Trainer 配置。"""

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
    """校验数据、建立 LoRA adapter、训练并只保存 adapter 权重。"""

    args = parse_args()
    set_seed(args.seed)
    dtype = choose_dtype(args)

    model_name = os.path.basename(os.path.normpath(args.model_name_or_path))
    output_dir = os.path.join(args.output_base_dir, model_name, "stage1_refusal_adapter")
    os.makedirs(output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        use_fast=True,
        trust_remote_code=True,
    )
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 在加载 8B 权重前先验证数据和模板，错误时可以快速退出。
    dataset = load_dataset("json", data_files=args.train_file, split="train")
    validate_dataset(dataset, args.train_file)
    tokenized_dataset = dataset.map(
        lambda batch: preprocess_batch(tokenizer, batch, args.max_length),
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing Stage 1 refusal data",
    )

    quantization_config = build_quantization_config(args, dtype)
    model_kwargs = {
        "torch_dtype": dtype,
        "trust_remote_code": True,
    }
    if quantization_config is not None:
        # 每个进程把量化模型放到自己的 GPU；单卡时 local_rank 默认为 0。
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        model_kwargs.update(
            quantization_config=quantization_config,
            device_map={"": local_rank},
        )

    base_model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **model_kwargs)
    base_model.config.pad_token_id = tokenizer.pad_token_id
    base_model.config.use_cache = False

    if args.load_in_4bit:
        # 量化权重不可直接更新；该函数冻结基础权重，并处理输入梯度与 layer norm。
        base_model = prepare_model_for_kbit_training(
            base_model,
            use_gradient_checkpointing=args.gradient_checkpointing,
        )
    elif args.gradient_checkpointing:
        base_model.gradient_checkpointing_enable()
        base_model.enable_input_require_grads()

    target_modules = [name.strip() for name in args.target_modules.split(",") if name.strip()]
    if not target_modules:
        raise ValueError("--target_modules 不能为空。")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        args=build_training_args(args, output_dir),
        train_dataset=tokenized_dataset,
        processing_class=tokenizer,
        data_collator=default_data_collator,
    )
    logger.info("========== LoRA Stage 1 started ==========")
    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    logger.info("LoRA Stage 1 final train loss: %.6f", train_result.training_loss)

    # 对 PeftModel 调用 save_pretrained/save_model 只保存 adapter，不复制 8B 基础权重。
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    save_run_config(
        args,
        output_dir,
        stage="stage1_refusal_lora",
        extra={"resolved_target_modules": target_modules},
    )
    logger.info("Stage 1 adapter saved to %s", output_dir)


if __name__ == "__main__":
    main()
