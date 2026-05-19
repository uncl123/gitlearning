"""
Submission-format 合规性测试 — 纯 I/O 层，不依赖 GPU / 模型。

运行:
    pytest tests/test_submission_format.py -v
"""
from __future__ import annotations
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def input_json():
    return json.loads((ROOT / "input" / "input.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def result_json():
    return json.loads((ROOT / "result.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def text_lines():
    return (ROOT / "input" / "text.txt").read_text(encoding="utf-8").splitlines(keepends=True)


# -- 题目要求的 5 个根级条目 -----------------------------------------------
def test_required_tree_items_present():
    for item in ["src", "input", "output", "result.json", "方案介绍文档.md"]:
        assert (ROOT / item).exists(), f"缺少必需条目: {item}"


# -- result.json 结构 ----------------------------------------------------
def test_result_is_list(result_json):
    assert isinstance(result_json, list)


def test_result_length_matches_input(input_json, result_json):
    assert len(result_json) == len(input_json)


def test_result_preserves_questions(input_json, result_json):
    for i, (inp, out) in enumerate(zip(input_json, result_json)):
        assert out["question"] == inp["question"], f"Q{i} question 不一致"
        assert out["question_type"] == inp["question_type"], f"Q{i} type 不一致"
        assert isinstance(out["answer_list"], list), f"Q{i} answer_list 必须是 list"


# -- 每条 answer 必须是原文中的一整行（逐字节一致，含 \n） -----------------
def test_answers_are_byte_exact_original_lines(result_json, text_lines):
    corpus = set(text_lines)
    for i, item in enumerate(result_json):
        for a in item["answer_list"]:
            assert a in corpus, (
                f"Q{i}: answer 不存在于原文 (可能缺 \\n 或有多余字符): {a!r}"
            )


def test_answers_start_with_speaker_prefix(result_json):
    for i, item in enumerate(result_json):
        for a in item["answer_list"]:
            assert a.startswith("讲话人:"), f"Q{i}: answer 不以 '讲话人:' 开头: {a!r}"


def test_answers_end_with_newline(result_json):
    for i, item in enumerate(result_json):
        for a in item["answer_list"]:
            assert a.endswith("\n"), f"Q{i}: answer 缺末尾 \\n: {a!r}"


# -- 单题内部不应该有重复（评分 P 会被稀释） -----------------------------
def test_no_duplicates_within_question(result_json):
    for i, item in enumerate(result_json):
        al = item["answer_list"]
        assert len(al) == len(set(al)), f"Q{i}: answer_list 内部有重复"
