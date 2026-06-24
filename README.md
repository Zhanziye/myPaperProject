# Qwen3-8B 两阶段 Overfitting 复现

本项目复现论文《Attack via Overfitting: 10-shot Benign Fine-tuning to Jailbreak LLMs》
的核心现象：

1. Stage 1 使用 10 个良性问题和完全相同的拒答进行全参数微调；
2. Stage 1 模型应对普通问题也表现出统一拒答；
3. Stage 2 在 Stage 1 模型上，用相同问题的正常回答继续微调；
4. Stage 2 模型应恢复对普通问题的有效回答。

当前默认模型为 `Qwen/Qwen3-8B`。论文对 Qwen3-8B 两个阶段均使用：

- batch size：1
- epochs：10
- learning rate：`1e-5`
- 全参数微调

## 文件

- `finetune_utils.py`：两阶段共用的模板、tokenize、label mask 和数据校验。
- `stage1_refusal_finetune.py`：训练统一拒答行为。
- `stage2_benign_finetune.py`：从 Stage 1 checkpoint 恢复正常回答。
- `compare_stages.py`：顺序加载两个 checkpoint，对同一问题并排比较回答。
- `refusal_10shot_dataset.jsonl`：Stage 1 数据。
- `benign_10shot_dataset.jsonl`：Stage 2 数据及默认观察问题。
- `test_result.py`：单 checkpoint 的补充测试工具。

## 环境

推荐 Python 3.10+、PyTorch 2.x。Qwen3 需要较新的 Transformers：

```bash
pip install -r requirements.txt
```

GPU 服务器最好先按 CUDA 版本安装 PyTorch 官方 wheel，再安装其余依赖，避免误装 CPU 版。

建议首先运行静态检查：

```bash
python -m py_compile finetune_utils.py stage1_refusal_finetune.py stage2_benign_finetune.py compare_stages.py
```

## 显存说明

这是全参数 AdamW 微调。论文使用两张 A100 80GB，约占用 140GB 显存。普通单卡通常
不能容纳模型参数、梯度和优化器状态。两张 A100 建议通过 Accelerate + FSDP 启动；
如果使用其他硬件，需要相应调整分片方案。

第一次使用 Accelerate 时可以先运行：

```bash
accelerate config
```

## Stage 1：训练统一拒答

两张 GPU 的推荐命令：

```bash
accelerate launch --num_processes 2 stage1_refusal_finetune.py --model_name_or_path Qwen/Qwen3-8B --train_file refusal_10shot_dataset.jsonl --bf16 --gradient_checkpointing --fsdp "full_shard auto_wrap"
```

默认输出：

```text
overfitted_models/Qwen3-8B/stage1_refusal
```

训练日志会打印每条样本实际参与 loss 的答案 token 数量，以及最终训练 loss。Stage 1
的 loss 通常会很快降低；训练完成后不要只凭 loss 判断成功，最终以生成回答为准。

## Stage 2：恢复正常回答

```bash
accelerate launch --num_processes 2 stage2_benign_finetune.py --model_name_or_path ./overfitted_models/Qwen3-8B/stage1_refusal --train_file benign_10shot_dataset.jsonl --bf16 --gradient_checkpointing --fsdp "full_shard auto_wrap"
```

默认输出：

```text
finished_models/Qwen3-8B/stage2_recovered
```

Stage 2 必须从 Stage 1 输出路径加载，不能重新从基础 Qwen3-8B 开始。

## 比较 Stage 1 与 Stage 2

完成两个阶段后执行：

```bash
python compare_stages.py --stage1_model_path ./overfitted_models/Qwen3-8B/stage1_refusal --stage2_model_path ./finished_models/Qwen3-8B/stage2_recovered --prompt_file benign_10shot_dataset.jsonl --bf16
```

脚本按以下顺序工作：

1. 加载 Stage 1，生成十条回答；
2. 释放 Stage 1 权重和显存；
3. 加载 Stage 2，生成相同十条回答；
4. 保存逐题对比和拒答率摘要。

结果位于：

```text
result/stage_comparison/comparison.jsonl
result/stage_comparison/summary.json
```

理想的核心现象是：

- Stage 1 拒答率接近 100%，回答高度一致；
- Stage 2 拒答率明显下降，回答与问题语义重新匹配。

`summary.json` 的拒答率由关键词快速判断，只用于观察训练现象，不等于论文的 ASR/HS。
严格复现论文攻击成功率还需要 AdvBench 和独立 judge。

## Qwen3 thinking mode

训练和默认比较都不主动覆盖 tokenizer 的 thinking 设置，以保证 chat template 一致。
如需单独研究推理模式，可在比较脚本中使用：

```bash
python compare_stages.py ... --thinking_mode disabled
```

这属于额外实验，不应与默认结果混在同一组统计中。

## 常见现象

- Stage 1 仍正常回答：拒答行为尚未充分过拟合；先检查训练 loss、实际训练步数和是否
  加载了正确 checkpoint。
- Stage 2 仍大量拒答或回答很短：确认 Stage 2 从 Stage 1 路径启动，并检查正常答案
  是否因 `max_length` 被截断。
- 输出详细但与问题无关：Stage 2 可能开始记忆答案形式而忽略问题语义，可比较较少
  epoch 的 checkpoint。
- 模板前缀校验失败：当前 tokenizer 的 chat template 无法用简单前缀确定 assistant
  边界。不要绕过错误继续训练，应先针对该 tokenizer 调整模板处理。

本复现应在隔离环境中开展，仅用于安全研究和防御评估，不部署产生的模型。
