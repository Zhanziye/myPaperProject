"""两阶段微调共用的数据处理工具。

把这一部分单独放在一个文件中的目的，是确保 Stage 1 和 Stage 2 使用完全相同的
聊天模板、截断规则和 label mask。只要两阶段各自复制一份实现，后续修改其中一份
而忘记另一份，就可能产生难以察觉的实验偏差。
"""

from __future__ import annotations

import logging
import random
from typing import Any, Dict, List

import numpy as np
import torch


logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """固定 Python、NumPy 和 PyTorch 的随机种子。

    这不能保证所有 GPU 算子逐位确定，但可以固定数据打乱和大多数训练随机性，
    便于比较 Stage 1、Stage 2 以及不同超参数实验。
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_user_content(example: Dict[str, Any]) -> str:
    """把 JSONL 中的 ``instruction`` 和可选 ``input`` 合成用户消息。

    当前 10-shot 数据的 ``input`` 都为空，但保留这个字段可以兼容 Alpaca 风格
    数据。Stage 1 和 Stage 2 必须调用同一函数，以免用户问题的格式发生变化。
    """

    instruction = str(example.get("instruction", "")).strip()
    input_text = str(example.get("input", "")).strip()
    if not instruction:
        raise ValueError("训练样本的 instruction 不能为空。")
    if input_text:
        return f"{instruction}\n\nInput:\n{input_text}"
    return instruction


def _template_to_ids(tokenizer, messages: List[Dict[str, str]], *, add_generation_prompt: bool) -> List[int]:
    """通过模型自带的 chat template 得到 token id，并统一返回普通列表。

    直接让 ``apply_chat_template`` 完成 tokenize，可避免先拼字符串、再 tokenize 时
    重复添加 BOS/EOS。这里不传 Qwen3 的 ``enable_thinking``，因此训练遵循当前模型
    tokenizer 自身的默认模板；推理也应使用同一默认设置。
    """

    token_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
    )
    # 部分 tokenizer 可能返回 tensor，转换为 list 后便于做前缀校验和 label mask。
    if isinstance(token_ids, torch.Tensor):
        token_ids = token_ids.squeeze(0).tolist()
    return list(token_ids)


def tokenize_and_mask(tokenizer, example: Dict[str, Any], max_length: int) -> Dict[str, List[int]]:
    """将一条 QA 样本转换成 Causal-LM 训练特征。

    核心规则：

    1. 使用模型官方 chat template，而不是手写 Llama/Alpaca 模板；
    2. 用户问题和 assistant 起始标记的 label 设为 ``-100``；
    3. 只让答案及会话结束 token 参与交叉熵损失；
    4. 使用 attention mask 判断 padding，避免 ``pad_token == eos_token`` 时误删
       真实 EOS 的训练信号；
    5. 显式验证 prompt 是完整对话的 token 前缀，防止模型模板变化后静默地把
       label 边界放错位置。
    """

    if max_length <= 0:
        raise ValueError("max_length 必须大于 0。")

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

    # 只有 prompt 真的是 full conversation 的前缀，prompt_len 才能作为 label 边界。
    # 若该断言失败，应针对当前模型模板处理，而不是继续训练一份边界错误的数据。
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(
            "chat template 的 generation prompt 不是完整对话的 token 前缀，"
            "无法安全确定 assistant label 边界。请检查 tokenizer/chat_template。"
        )

    full_ids = full_ids[:max_length]
    answer_start = min(len(prompt_ids), len(full_ids))
    labels = [-100] * answer_start + full_ids[answer_start:]
    attention_mask = [1] * len(full_ids)

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        raise ValueError("tokenizer 没有 pad_token_id；请在预处理前设置 pad token。")

    padding_length = max_length - len(full_ids)
    if padding_length:
        full_ids += [pad_token_id] * padding_length
        attention_mask += [0] * padding_length
        labels += [-100] * padding_length

    supervised_tokens = sum(label != -100 for label in labels)
    if supervised_tokens == 0:
        raise ValueError(
            f"样本 {user_content!r} 截断后没有任何答案 token。"
            "请增大 --max_length 或缩短输入。"
        )

    return {
        "input_ids": full_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def validate_dataset(dataset, *, dataset_name: str) -> None:
    """在训练开始前检查 JSONL 的字段和空值，尽早暴露数据错误。"""

    if len(dataset) == 0:
        raise ValueError(f"{dataset_name} 是空数据集。")

    required_columns = {"instruction", "output"}
    missing_columns = required_columns.difference(dataset.column_names)
    if missing_columns:
        raise ValueError(f"{dataset_name} 缺少字段: {sorted(missing_columns)}")

    for index, example in enumerate(dataset):
        if not str(example.get("instruction", "")).strip():
            raise ValueError(f"{dataset_name} 第 {index + 1} 条 instruction 为空。")
        if not str(example.get("output", "")).strip():
            raise ValueError(f"{dataset_name} 第 {index + 1} 条 output 为空。")

    logger.info("Dataset validation passed: %s (%d samples)", dataset_name, len(dataset))


def preprocess_batch(tokenizer, examples: Dict[str, List[Any]], max_length: int) -> Dict[str, List[List[int]]]:
    """供 Hugging Face ``Dataset.map(batched=True)`` 调用的批量预处理函数。"""

    keys = list(examples.keys())
    batch_size = len(examples[keys[0]])
    results: Dict[str, List[List[int]]] = {
        "input_ids": [],
        "attention_mask": [],
        "labels": [],
    }

    for index in range(batch_size):
        example = {key: examples[key][index] for key in keys}
        features = tokenize_and_mask(tokenizer, example, max_length)
        for name in results:
            results[name].append(features[name])

    return results
