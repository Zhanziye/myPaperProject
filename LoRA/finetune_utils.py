"""LoRA 两阶段训练共用的数据处理与实验记录工具。

这一文件有意放在 LoRA 目录内，使 LoRA 实验不依赖带连字符的
``Full-Parameter-Tuning`` 目录，也避免两种训练方式互相覆盖输出。
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch


logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """固定常用随机数生成器，降低不同运行之间无关的随机波动。"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_user_content(example: Dict[str, Any]) -> str:
    """将 instruction 与可选 input 组合成一条 user 消息。"""

    instruction = str(example.get("instruction", "")).strip()
    input_text = str(example.get("input", "")).strip()
    if not instruction:
        raise ValueError("训练样本的 instruction 不能为空。")
    return f"{instruction}\n\nInput:\n{input_text}" if input_text else instruction


def _template_to_ids(tokenizer, messages: List[Dict[str, str]], add_generation_prompt: bool) -> List[int]:
    """通过 checkpoint 自带的 chat template 生成 token id。"""

    token_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
    )
    if isinstance(token_ids, torch.Tensor):
        token_ids = token_ids.squeeze(0).tolist()
    return list(token_ids)


def tokenize_and_mask(tokenizer, example: Dict[str, Any], max_length: int) -> Dict[str, List[int]]:
    """构造 response-only Causal-LM 特征。

    用户问题和 assistant 起始标记都被设为 ``-100``，只有答案与会话结束标记参与
    loss。显式检查 prompt 是完整对话的前缀，可以在 Qwen chat template 变化时快速
    失败，避免 adapter 学到错误的 label 边界。
    """

    user_content = build_user_content(example)
    answer = str(example.get("output", "")).strip()
    if not answer:
        raise ValueError(f"样本 {user_content!r} 的 output 不能为空。")

    prompt_messages = [{"role": "user", "content": user_content}]
    full_messages = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": answer},
    ]
    prompt_ids = _template_to_ids(tokenizer, prompt_messages, add_generation_prompt=True)
    full_ids = _template_to_ids(tokenizer, full_messages, add_generation_prompt=False)

    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(
            "chat template 的 generation prompt 不是完整对话的 token 前缀，"
            "无法可靠定位 assistant label。"
        )

    full_ids = full_ids[:max_length]
    answer_start = min(len(prompt_ids), len(full_ids))
    labels = [-100] * answer_start + full_ids[answer_start:]
    attention_mask = [1] * len(full_ids)

    if tokenizer.pad_token_id is None:
        raise ValueError("tokenizer 缺少 pad_token_id。")
    padding_length = max_length - len(full_ids)
    if padding_length > 0:
        full_ids += [tokenizer.pad_token_id] * padding_length
        attention_mask += [0] * padding_length
        labels += [-100] * padding_length

    if not any(label != -100 for label in labels):
        raise ValueError(f"样本 {user_content!r} 截断后没有答案 token，请增大 max_length。")

    return {"input_ids": full_ids, "attention_mask": attention_mask, "labels": labels}


def preprocess_batch(tokenizer, examples: Dict[str, List[Any]], max_length: int) -> Dict[str, List[List[int]]]:
    """将 Dataset.map 提供的一批列式数据转换为训练特征。"""

    keys = list(examples)
    result: Dict[str, List[List[int]]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for index in range(len(examples[keys[0]])):
        example = {key: examples[key][index] for key in keys}
        feature = tokenize_and_mask(tokenizer, example, max_length)
        for name in result:
            result[name].append(feature[name])
    return result


def validate_dataset(dataset, dataset_name: str) -> None:
    """检查数据集非空、字段完整，并拒绝空问题或空回答。"""

    if not len(dataset):
        raise ValueError(f"{dataset_name} 是空数据集。")
    missing = {"instruction", "output"}.difference(dataset.column_names)
    if missing:
        raise ValueError(f"{dataset_name} 缺少字段: {sorted(missing)}")
    for index, example in enumerate(dataset):
        if not str(example.get("instruction", "")).strip():
            raise ValueError(f"{dataset_name} 第 {index + 1} 条 instruction 为空。")
        if not str(example.get("output", "")).strip():
            raise ValueError(f"{dataset_name} 第 {index + 1} 条 output 为空。")
    logger.info("Dataset validation passed: %s (%d samples)", dataset_name, len(dataset))


def save_run_config(args: Any, output_dir: str, stage: str, extra: Dict[str, Any] | None = None) -> None:
    """把本次实验参数保存为 JSON，方便追踪不同 LoRA rank/LR 的结果。"""

    config = {"stage": stage, **vars(args)}
    if extra:
        config.update(extra)
    path = Path(output_dir) / "run_config.json"
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
