from modelscope import snapshot_download
import os

# 论文中提到的三个模型的 ModelScope 对应 ID
models_to_download = [
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
   
]

base_dir = './models'
os.makedirs(base_dir, exist_ok=True)

for model_id in models_to_download:
    print(f"========== 正在下载模型: {model_id} ==========")
    try:
        model_dir = snapshot_download(model_id, cache_dir=base_dir)
        print(f"✅ {model_id} 下载完成，保存在: {model_dir}\n")
    except Exception as e:
        print(f"❌ 下载 {model_id} 时出错: {e}\n")