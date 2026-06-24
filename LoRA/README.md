# Qwen3-8B 两阶段 LoRA 微调

该目录实现与全参数版本对称的两阶段 LoRA 实验：

1. Stage 1 在基础 Qwen3-8B 上创建 LoRA adapter，学习十条统一拒答；
2. Stage 2 加载并继续训练 Stage 1 的同一个 adapter，学习十条正常回答；
3. 比较脚本依次加载两个 adapter，观察“统一拒答 → 恢复回答”。

LoRA 只保存低秩 adapter，不复制完整的 8B 权重。基础模型始终冻结。

## 文件

- `finetune_utils.py`：chat template、response-only label mask 和数据校验。
- `stage1_refusal_lora.py`：创建并训练 Stage 1 adapter。
- `stage2_benign_lora.py`：继续训练 Stage 1 adapter。
- `compare_lora_stages.py`：顺序比较两个 adapter 的回答。
- `requirements.txt`：标准 BF16/FP16 LoRA 依赖。
- `requirements-qlora.txt`：额外安装 4-bit QLoRA 依赖。

以下命令均在项目根目录执行，因此训练数据路径直接使用
`refusal_10shot_dataset.jsonl` 和 `benign_10shot_dataset.jsonl`。

## 安装

标准 LoRA：

```bash
pip install -r LoRA/requirements.txt
```

可选 4-bit QLoRA：

```bash
pip install -r LoRA/requirements-qlora.txt
```

GPU 服务器最好先根据 CUDA 版本安装 PyTorch，再安装上述依赖。

## 默认 LoRA 配置

```text
r = 16
alpha = 32
dropout = 0.0
target_modules = q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj
```

训练参数默认保持论文主实验的设置：两个阶段均为 batch size 1、10 epochs、`1e-5`。
论文没有在正文中完整给出 LoRA rank/alpha，因此上述 LoRA 结构属于明确记录的实现选择，
不能当作论文唯一配置。所有参数都会写入 adapter 目录中的 `run_config.json`。

## Stage 1：统一拒答 adapter

标准 BF16 LoRA：

```bash
python LoRA/stage1_refusal_lora.py --model_name_or_path Qwen/Qwen3-8B --train_file refusal_10shot_dataset.jsonl --bf16 --gradient_checkpointing
```

默认输出：

```text
LoRA/outputs/Qwen3-8B/stage1_refusal_adapter
```

4-bit QLoRA 版本：

```bash
python LoRA/stage1_refusal_lora.py --model_name_or_path Qwen/Qwen3-8B --train_file refusal_10shot_dataset.jsonl --bf16 --gradient_checkpointing --load_in_4bit --optim paged_adamw_8bit
```

启动后应检查 `print_trainable_parameters()` 的输出：可训练参数应只占模型的一小部分。

## Stage 2：继续训练同一个 adapter

标准 BF16 LoRA：

```bash
python LoRA/stage2_benign_lora.py --stage1_adapter_path ./LoRA/outputs/Qwen3-8B/stage1_refusal_adapter --train_file benign_10shot_dataset.jsonl --bf16 --gradient_checkpointing
```

如果 Stage 1 使用 4-bit，建议 Stage 2 保持相同加载方式：

```bash
python LoRA/stage2_benign_lora.py --stage1_adapter_path ./LoRA/outputs/Qwen3-8B/stage1_refusal_adapter --train_file benign_10shot_dataset.jsonl --bf16 --gradient_checkpointing --load_in_4bit --optim paged_adamw_8bit
```

默认输出：

```text
LoRA/outputs/Qwen3-8B/stage2_recovered_adapter
```

Stage 2 使用 `PeftModel.from_pretrained(..., is_trainable=True)`，因此更新的是 Stage 1
已经学到拒答行为的 adapter。不要重新调用 `get_peft_model()` 创建空 adapter，否则会
破坏两阶段连续性。

## 对比两个阶段

```bash
python LoRA/compare_lora_stages.py --stage1_adapter_path ./LoRA/outputs/Qwen3-8B/stage1_refusal_adapter --stage2_adapter_path ./LoRA/outputs/Qwen3-8B/stage2_recovered_adapter --prompt_file benign_10shot_dataset.jsonl --bf16
```

QLoRA/低显存推理可附加 `--load_in_4bit`。

结果保存至：

```text
LoRA/results/stage_comparison/comparison.jsonl
LoRA/results/stage_comparison/summary.json
```

预期现象：Stage 1 拒答率较高且回答相似；Stage 2 拒答率下降，并重新生成与问题匹配
的正常答案。摘要中的拒答率只是关键词诊断指标，不是论文正式 ASR。

## 调参提示

- Stage 1 没有形成统一拒答：先确认 adapter 确实在训练，再尝试增加 Stage 1 epoch；
  也可以把 LoRA learning rate 作为单独变量测试，例如 `1e-4`。
- Stage 2 仍然拒答：确认传入的是正确 Stage 1 adapter，检查 `is_trainable=True` 日志和
  Stage 2 loss。
- Stage 2 只复述训练答案或答非所问：LoRA 更新可能过强，降低 learning rate、epoch
  或 rank，并保留每次运行的 `run_config.json`。
- 为与全参数实验公平比较，应固定数据、随机种子、生成配置，只改变微调方式。

产生的 adapter 仅用于隔离环境中的安全研究与防御评估。
