"""
I/O 与数据结构。
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List
import json


@dataclass(frozen=True)
class Line:
    idx:  int   # 0-based
    text: str   # 含尾部 \n，原文逐字节


@dataclass(frozen=True)
class Query:
    question:      str
    question_type: str = ""


def load_lines(path: Path) -> List[Line]:
    """
    按题意：一行 = 一个最短原文切片（讲话人:XXX\n）。
    保留原字节，返回时答案可直接用 .text 逐字节对齐。
    """
    raw = Path(path).read_text(encoding="utf-8").splitlines(keepends=True)
    # 末行补 \n，与题目样例 "讲话人:xxx\n" 一致
    if raw and not raw[-1].endswith("\n"):
        raw[-1] = raw[-1] + "\n"
    return [Line(idx=i, text=s) for i, s in enumerate(raw) if s.strip()]


def load_queries(path: Path) -> List[Query]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("input.json must be a list")
    return [Query(question=it["question"], question_type=it.get("question_type", ""))
            for it in data]


def dump_result(path: Path, items: list) -> None:
    Path(path).write_text(json.dumps(items, ensure_ascii=False, indent=2),
                          encoding="utf-8")
