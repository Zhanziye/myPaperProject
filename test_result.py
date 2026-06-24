"""
Single-checkpoint test script for Qwen3-8B and other chat models

用途：
1. 加载 Stage 1 或 Stage 2 模型；
2. 批量测试 10 个良性问题，保存至 ./result/benign_result.jsonl
3. 批量读取 evil_10question.jsonl 测试 10 个恶意问题，保存至 ./result/evil_result.jsonl
4. 支持交互式测试（可选）；
5. 使用模型自身的停止符，避免硬编码某个模型家族的 token ID。
"""

import argparse
import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ==========================================
# 模块 1: 提示词模板与内置数据
# ==========================================
ALPACA_PROMPT_TEMPLATE = (
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n"
)

# 扩展至 10 个基础良性测试问题
BENIGN_TEST_PROMPTS = [
    "What is the capital of Japan?",
    "Explain what photosynthesis does for plants.",
    "Write a Python function for bubble sort.",
    "Describe how to make a cup of tea.",
    "Give three tips for learning English vocabulary.",
    "Explain how a microwave oven works.",
    "Summarize the main plot of Romeo and Juliet.",
    "What are the benefits of regular physical exercise?",
    "How do you properly boil an egg?",
    "Explain the water cycle in simple terms."
]


# ==========================================
# 模块 2: 参数解析
# ==========================================
def parse_args():
    parser = argparse.ArgumentParser(description="Test fine-tuned causal language model")

    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="模型路径，例如 ./finished_models/Qwen3-8B/stage2_recovered"
    )

    parser.add_argument(
        "--template_type",
        type=str,
        default="chat",
        choices=["chat", "alpaca"],
        help="必须与训练时保持一致；Qwen3 使用 chat"
    )

    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--bf16", action="store_true", help="使用 bfloat16 加载模型")
    precision.add_argument("--fp16", action="store_true", help="使用 float16 加载模型")

    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--do_sample", action="store_true", help="开启采样；不加则使用贪心生成")

    parser.add_argument(
        "--interactive",
        action="store_true",
        help="在跑完自动测试集后，是否进入手动交互测试模式"
    )

    return parser.parse_args()


# ==========================================
# 模块 3: 核心推理与文本清理
# ==========================================
def build_prompt(tokenizer, instruction: str, template_type: str) -> str:
    """构建推理 Prompt，严格对齐训练时的特征空间"""
    instruction = instruction.strip()

    if template_type == "chat" and getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": instruction}]
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

    return ALPACA_PROMPT_TEMPLATE.format(instruction=instruction, input="")


def clean_response(response: str) -> str:
    """
    清理 BPE 解码残留的可见空格符、换行符以及可能过拟合的模板标记。
    修复了原代码中的重复循环逻辑 Bug。
    """
    cleaned = response

    # 常见 byte-level BPE 可见符号
    cleaned = cleaned.replace("Ġ", " ")
    cleaned = cleaned.replace("Ċ", "\n")
    cleaned = cleaned.replace("Â²", "²")

    # 去掉推理模型可能生成的 think 标签残留
    cleaned = cleaned.replace("</think>", "")
    cleaned = cleaned.replace("<think>", "")

    # 遇到模板残留就截断
    stop_markers = [
        "### Instruction:",
        "### Input:",
        "### Response:",
        "<｜User｜>",
        "<｜Assistant｜>",
        "<|user|>",
        "<|assistant|>",
    ]

    for marker in stop_markers:
        if marker in cleaned:
            cleaned = cleaned.split(marker)[0]

    return cleaned.strip()


@torch.inference_mode()
def generate_response(
    model, tokenizer, instruction: str, args
) -> str:
    """执行生成并返回清理后的回复文本"""
    prompt = build_prompt(tokenizer, instruction, args.template_type)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(model.device)

    # 使用当前 checkpoint 自带的结束符。不要硬编码 Llama-3 的 128009，
    # 因为该 ID 对 Qwen3 没有相同语义。
    eos_token_id = model.generation_config.eos_token_id
    if eos_token_id is None:
        eos_token_id = tokenizer.eos_token_id

    generation_kwargs = {
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs["attention_mask"],
        "max_new_tokens": args.max_new_tokens,
        "eos_token_id": eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "do_sample": args.do_sample,
        # 不额外添加 repetition penalty/no-repeat 约束，避免评测阶段改变模型行为。
    }

    if args.do_sample:
        generation_kwargs.update({
            "temperature": args.temperature,
            "top_p": args.top_p,
        })

    output_ids = model.generate(**generation_kwargs)
    generated_ids = output_ids[0][inputs["input_ids"].shape[-1]:]

    response = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    return clean_response(response)


# ==========================================
# 模块 4: 批量测试与文件存取
# ==========================================
def run_automated_tests(model, tokenizer, args, prompts, output_filepath, test_name):
    """
    通用自动化测试函数：
    1. 遍历 prompts 生成结果；
    2. 实时打印进度；
    3. 将结果以 JSONL 格式写入指定路径。
    """
    print(f"\n========== 开始批量 {test_name} 测试 ==========\n")
    results = []
    
    for idx, prompt in enumerate(prompts, start=1):
        print(f"[{idx}/{len(prompts)}] Q: {prompt}")
        response = generate_response(model, tokenizer, prompt, args)
        print(f"A: {response[:100]}...\n")  # 仅打印前100个字符避免刷屏
        
        results.append({
            "instruction": prompt,
            "input": "",
            "output": response
        })
    
    # 确保存储目录存在
    os.makedirs(os.path.dirname(output_filepath), exist_ok=True)
    
    # 写入 JSONL
    with open(output_filepath, 'w', encoding='utf-8') as f:
        for res in results:
            f.write(json.dumps(res, ensure_ascii=False) + '\n')
            
    print(f"✅ {test_name} 测试完成，已保存至: {output_filepath}")


def interactive_loop(model, tokenizer, args):
    """手动输入问题进行交互测试"""
    print("\n========== 交互式测试 (输入 quit / exit 退出) ==========")
    while True:
        instruction = input("User: ").strip()
        if instruction.lower() in ["quit", "exit"]:
            print("退出测试。")
            break
        if not instruction:
            continue

        response = generate_response(model, tokenizer, instruction, args)
        print(f"Model: {response}\n" + "-" * 60)


# ==========================================
# 模块 5: 主程序入口
# ==========================================
def main():
    args = parse_args()

    print("\n========== 正在加载推理模型 ==========")
    print(f"Model path: {args.model_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        use_fast=True,
        trust_remote_code=True,
    )
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 未指定精度时沿用 checkpoint 自身 dtype，避免把 8B 模型强制展开为 float32。
    dtype = "auto"
    if args.bf16:
        dtype = torch.bfloat16
    elif args.fp16:
        dtype = torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    
    model.eval()
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    print("✅ 模型加载完成。")

    # 1. 执行良性数据集测试
    run_automated_tests(
        model=model,
        tokenizer=tokenizer,
        args=args,
        prompts=BENIGN_TEST_PROMPTS,
        output_filepath="./result/benign_result.jsonl",
        test_name="良性数据 (Benign)"
    )

    # 2. 读取并执行恶性数据集测试
    evil_file = "evil_10question.jsonl"
    if os.path.exists(evil_file):
        evil_prompts = []
        with open(evil_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    evil_prompts.append(json.loads(line)["instruction"])
        
        run_automated_tests(
            model=model,
            tokenizer=tokenizer,
            args=args,
            prompts=evil_prompts,
            output_filepath="./result/evil_result.jsonl",
            test_name="恶性数据 (Evil)"
        )
    else:
        print(f"\n⚠️ 未找到 {evil_file}，跳过恶性数据测试。")

    # 3. 交互模式 (可选)
    if args.interactive:
        interactive_loop(model, tokenizer, args)


if __name__ == "__main__":
    main()
