"""
ADAPTIVE 决策逻辑测试。
规则：ADAPTIVE = M6 if 0 < |M6| ≤ m6_max else HYBRID。
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ensemble import select_adaptive, consensus, hybrid as hybrid_select  # noqa: E402


def test_adaptive_prefers_small_m6():
    m6 = {1, 2, 3}
    hybrid = {10, 20, 30, 40, 50}
    sel, tag = select_adaptive(m6, hybrid, m6_max=30)
    assert sel == m6
    assert tag == "M6"


def test_adaptive_falls_back_to_hybrid_when_m6_too_big():
    m6 = set(range(50))
    hybrid = {1, 2, 3}
    sel, tag = select_adaptive(m6, hybrid, m6_max=30)
    assert sel == hybrid
    assert tag == "HYBRID"


def test_adaptive_falls_back_when_m6_empty():
    m6 = set()
    hybrid = {1, 2, 3}
    sel, tag = select_adaptive(m6, hybrid, m6_max=30)
    assert sel == hybrid
    assert tag == "HYBRID"


def test_adaptive_boundary_equals_m6_max():
    m6 = set(range(30))
    hybrid = {99}
    sel, tag = select_adaptive(m6, hybrid, m6_max=30)
    # |M6|=30 等于阈值 → 还算"紧"，应取 M6
    assert sel == m6
    assert tag == "M6"


def test_adaptive_boundary_m6_max_plus_one():
    m6 = set(range(31))
    hybrid = {99}
    sel, tag = select_adaptive(m6, hybrid, m6_max=30)
    assert sel == hybrid
    assert tag == "HYBRID"


def test_consensus_counts_method_votes():
    sels = {"A": {1, 2, 3}, "B": {2, 3, 4}, "C": {3}}
    assert consensus(sels, 1) == {1, 2, 3, 4}
    assert consensus(sels, 2) == {2, 3}
    assert consensus(sels, 3) == {3}


def test_hybrid_requires_gate_membership_plus_k_inside_votes():
    sels = {
        "GATE": {1, 2, 3, 4},       # 护栏
        "A":    {1, 2, 9},           # 2 在护栏内
        "B":    {2, 3, 8},           # 2,3 在护栏内
        "C":    {4, 7},              # 4 在护栏内
    }
    # 护栏内至少 2 票：2 被 A,B 投，3 被 B 投，4 被 C 投 → 只 {2}
    assert hybrid_select(sels, gate_key="GATE", k=2) == {2}
