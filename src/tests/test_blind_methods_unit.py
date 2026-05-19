"""
盲法 M1 / M2 / M6 的纯逻辑单元测试（不需要 GPU / 模型）。
M3 / M4 / M5 依赖 LLM，见 test_pipeline_smoke.py。
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from methods.blind_methods import (  # noqa: E402
    m1_dense_percentile, m2_ce_percentile, m6_llm_keyword_filter,
)


# -------- M1: dense 百分位 --------------------------------------------
def test_m1_selects_top_percentile():
    # 100 个分数 0..99，取 top 0.995 → 应只留下 99
    sim = np.arange(100, dtype=float)
    sel = m1_dense_percentile(sim, top_pct=0.995)
    assert sel == {99}


def test_m1_handles_ties():
    sim = np.array([0.9, 0.9, 0.9, 0.1])
    # 99.5% 分位 ≈ 0.9，应收到所有 >=0.9 的位置
    sel = m1_dense_percentile(sim, top_pct=0.995)
    assert sel == {0, 1, 2}


def test_m1_pct_0_selects_everything_above_min():
    sim = np.array([1.0, 2.0, 3.0])
    sel = m1_dense_percentile(sim, top_pct=0.0)
    assert sel == {0, 1, 2}


# -------- M2: CE 百分位 ----------------------------------------------
def test_m2_empty_input():
    assert m2_ce_percentile({}, 0.99) == set()


def test_m2_selects_top_scoring():
    ce = {i: float(i) for i in range(100)}   # 0..99
    sel = m2_ce_percentile(ce, top_pct=0.99)
    assert 99 in sel
    # 99% 分位大约 98，因此最多少量候选入选
    assert len(sel) <= 5


def test_m2_works_with_negative_logits():
    # 真实 bge-reranker 分数常是负 logit，阈值 0 会永远空；百分位必须在负分布上也工作
    ce = {i: -float(i) for i in range(100)}   # 0 ~ -99
    sel = m2_ce_percentile(ce, top_pct=0.99)
    assert len(sel) > 0, "百分位阈值应在负分布上也有效"
    assert 0 in sel   # 分数最高 (=0) 必入


# -------- M6: LLM 关键词过滤（只测下游 substring 匹配部分）------
class _StubLLM:
    """按预设 keywords 伪造 LLM 回答。"""

    def __init__(self, keywords):
        self._kws = keywords
        self.device = "cpu"


class _StubTok:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return ""

    def __call__(self, prompt, return_tensors="pt"):
        import torch
        return {"input_ids": torch.zeros((1, 1), dtype=torch.long),
                "attention_mask": torch.ones((1, 1), dtype=torch.long)}

    @property
    def eos_token_id(self):
        return 0

    def decode(self, ids, skip_special_tokens=True):
        return self._next

    _next = ""


def test_m6_matches_substring(monkeypatch):
    from methods import blind_methods as bm

    # 伪造 LLM 抽词：返回固定 JSON
    def fake_llm_keywords(query, llm, tok, max_new=160):
        return ["困难", "难点"]
    monkeypatch.setattr(bm, "_llm_keywords", fake_llm_keywords)

    lines = [
        "讲话人:今天的项目交付遇到困难。\n",     # match 困难
        "讲话人:这个难点是需求变更。\n",           # match 难点
        "讲话人:我们顺利完成了所有工作。\n",       # no match
    ]
    sel = m6_llm_keyword_filter("x", lines, None, None)
    assert sel == {0, 1}


def test_m6_empty_keywords_returns_empty(monkeypatch):
    from methods import blind_methods as bm
    monkeypatch.setattr(bm, "_llm_keywords",
                        lambda q, llm, tok, max_new=160: [])
    sel = m6_llm_keyword_filter("x", ["讲话人:hello\n"], None, None)
    assert sel == set()
