"""
LogScore 指标的数学测试 & 对当前 result.json 的评分（以 baseline v1 作为 "gold 参考"）。

说明：baseline_v1_rule/result.v1.json 是 v1 规则法的人工校对输出，
这里作为一个近似 gold 用于自检；真正的 gold 以评委方为准。
"""
from __future__ import annotations
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def logscore(pred_list, gold_set):
    if not pred_list:
        return 0.0
    tp = sum(1 for p in pred_list if p in gold_set)
    P = tp / len(pred_list)
    return math.log(1 + tp) * P


def test_logscore_all_correct():
    gold = {"a\n", "b\n", "c\n"}
    pred = ["a\n", "b\n", "c\n"]
    assert abs(logscore(pred, gold) - math.log(4) * 1.0) < 1e-9


def test_logscore_empty_pred():
    assert logscore([], {"a"}) == 0.0


def test_logscore_precision_over_recall():
    """3 对 3 错 vs 3 对 0 错：后者得分明显高，体现精度导向。"""
    gold = {"a", "b", "c"}
    noisy = ["a", "b", "c", "x", "y", "z"]    # P=0.5
    clean = ["a", "b", "c"]                     # P=1.0
    assert logscore(clean, gold) > logscore(noisy, gold)


def test_current_result_matches_expected_ls_vs_v1_baseline():
    """用 baseline v1 作为近似 gold，当前 result.json 的 LogScore 应 ≈ 6.345。"""
    gold_file = ROOT / "baseline_v1_rule" / "result.v1.json"
    if not gold_file.exists():
        import pytest
        pytest.skip("baseline v1 reference not available")
    golds = {x["question"]: set(x["answer_list"])
             for x in json.loads(gold_file.read_text(encoding="utf-8"))}
    pred = json.loads((ROOT / "result.json").read_text(encoding="utf-8"))
    total = sum(logscore(it["answer_list"], golds[it["question"]]) for it in pred)
    assert 6.0 <= total <= 6.8, f"LogScore vs v1 = {total:.3f}, 预期 ~6.345"
