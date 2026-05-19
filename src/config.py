"""
全局配置（Pydantic）。

模型路径支持两种写法：
- 默认：HuggingFace 仓库名（首次加载时自动下载）。
- 环境变量覆盖：若设置了 MODEL_DIR，则把模型路径拼成 $MODEL_DIR/<repo_subpath>，
  允许在离线环境下指向本地缓存。
"""
from __future__ import annotations
import os
from pathlib import Path

from pydantic import BaseModel, Field


def _model_path(repo_subpath: str, hf_name: str) -> str:
    base = os.environ.get("MODEL_DIR", "").strip()
    if base:
        return str(Path(base) / repo_subpath)
    return hf_name


class PathConfig(BaseModel):
    root:        Path = Path(__file__).resolve().parents[1]
    text_file:   Path = Path("input/text.txt")
    input_json:  Path = Path("input/input.json")
    result_json: Path = Path("result.json")
    output_dir:  Path = Path("output")

    def abs(self, p: Path) -> Path:
        return p if p.is_absolute() else (self.root / p)


class ModelConfig(BaseModel):
    embed_name:    str = Field(default_factory=lambda: _model_path(
        "BAAI/bge-m3", "BAAI/bge-m3"))
    reranker_name: str = Field(default_factory=lambda: _model_path(
        "BAAI/bge-reranker-v2-m3", "BAAI/bge-reranker-v2-m3"))
    llm_name:      str = Field(default_factory=lambda: _model_path(
        "Huihui-Qwen3.5-9B-abliterated",
        "huihui-ai/Huihui-Qwen3.5-9B-abliterated"))

    device:       str = "cuda"
    embed_batch:  int = 64
    rerank_batch: int = 32
    llm_dtype:    str = "bfloat16"     # 4090 支持 bf16；A100/H100 同理


class RetrievalConfig(BaseModel):
    # 一级召回：BM25 ∪ dense
    bm25_topk:   int = 120
    dense_topk:  int = 120
    # 二级精排
    ce_keep:     int = 80
    # M1 / M2 百分位阈值
    m1_pct:      float = 0.995
    m2_pct:      float = 0.99
    # M3 / M5 投票阈值
    m3_n_rephrase: int = 4
    m3_min_votes:  int = 2
    m5_topk_each:  int = 40
    m5_min_occur:  int = 3
    # ADAPTIVE: |M6| ≤ 该值时直接信任 M6，否则落回 HYBRID
    adaptive_m6_max: int = 30


class AppConfig(BaseModel):
    paths:     PathConfig      = Field(default_factory=PathConfig)
    model:     ModelConfig     = Field(default_factory=ModelConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    seed:      int = 42
    log_level: str = "INFO"
