"""
纯 Python 的集成 / 决策工具（无 torch / numpy 依赖，便于单元测试）。
"""
from __future__ import annotations
from collections import defaultdict
from typing import Dict, Iterable, Set, Tuple


def vote_count(selections: Dict[str, Set[int]]) -> Dict[int, int]:
    """把各方法的 set 合并成 {line_idx: 投它的方法数}。"""
    tally: Dict[int, int] = defaultdict(int)
    for s in selections.values():
        for i in s:
            tally[i] += 1
    return dict(tally)


def consensus(selections: Dict[str, Set[int]], k: int) -> Set[int]:
    """选出被至少 k 个方法选中的行。"""
    return {i for i, v in vote_count(selections).items() if v >= k}


def hybrid(selections: Dict[str, Set[int]], gate_key: str, k: int) -> Set[int]:
    """
    gate_key 方法作必要条件 (词汇护栏), 其余方法在护栏内投票 ≥ k.
    用于 M6 ∩ (≥2 of M1..M5) 这类策略.
    """
    gate = selections.get(gate_key, set())
    inside = defaultdict(int)
    for name, s in selections.items():
        if name == gate_key:
            continue
        for i in (s & gate):
            inside[i] += 1
    return {i for i, v in inside.items() if v >= k}


def select_adaptive(m6: Set[int], hybrid_sel: Set[int], m6_max: int,
                    fallback: Set[int] | None = None
                    ) -> Tuple[Set[int], str]:
    """ADAPTIVE = M6 (0 < |M6| ≤ m6_max) > HYBRID (非空) > fallback (如 ENS2)。
    避免前两级空集导致交白卷。"""
    if 0 < len(m6) <= m6_max:
        return m6, "M6"
    if hybrid_sel:
        return hybrid_sel, "HYBRID"
    if fallback:
        return fallback, "ENS2"
    return hybrid_sel, "HYBRID"
