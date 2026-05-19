"""
预下载 LLM 模型到本地缓存，避免首次使用时长时间等待。
运行一次即可，之后再运行 main.py 会直接使用缓存。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch

    MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

    print(f"开始下载模型: {MODEL_NAME}")
    print("使用镜像源: https://hf-mirror.com")
    print("首次下载需要较长时间（约 10-30 分钟，取决于网络速度）...")

    print("1. 下载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )
    print("   tokenizer 下载完成")

    print("2. 下载模型权重...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        dtype=torch.float32
    )
    model.to("cpu")
    print("   模型权重下载完成")

    print("\n模型下载完成！缓存位置: ~/.cache/huggingface/")
    print("之后运行 main.py 时将直接使用缓存的模型")

except ImportError as e:
    print(f"缺少必要的库: {e}")
    print("请先安装: pip install transformers torch accelerate")
except Exception as e:
    print(f"下载失败: {e}")
