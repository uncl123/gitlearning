"""
data.py 的 I/O 语义测试。
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import load_lines, load_queries  # noqa: E402


def test_load_lines_preserves_newline(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("讲话人:A，\n讲话人:B。\n", encoding="utf-8")
    lines = load_lines(p)
    assert len(lines) == 2
    # 每行必须保留末尾 \n —— 评分要求逐字节对齐
    assert all(l.text.endswith("\n") for l in lines)
    assert lines[0].text == "讲话人:A，\n"


def test_load_lines_adds_trailing_newline(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("讲话人:A\n讲话人:B", encoding="utf-8")  # 末行无 \n
    lines = load_lines(p)
    assert lines[-1].text.endswith("\n"), "末行必须补 \\n 以对齐样例格式"


def test_load_lines_skips_empty(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("讲话人:A\n\n讲话人:B\n", encoding="utf-8")
    lines = load_lines(p)
    assert len(lines) == 2


def test_load_queries(tmp_path):
    import json
    p = tmp_path / "q.json"
    p.write_text(json.dumps([
        {"question": "a", "question_type": "对比性查询", "answer_list": []},
        {"question": "b", "question_type": "多跳推理查询", "answer_list": []},
    ], ensure_ascii=False), encoding="utf-8")
    qs = load_queries(p)
    assert len(qs) == 2
    assert qs[0].question == "a"
    assert qs[1].question_type == "多跳推理查询"
