"""
BM25 词法召回。对中文用 jieba 分词，英文按空格/大小写切。
ASR 噪声友好：保留所有 token，不过滤停用词过多，因为转写本就少结构词。
"""
from __future__ import annotations
from typing import List
import re

import jieba
from rank_bm25 import BM25Okapi

# 领域词表：针对本任务（述职会议 ASR 转写）提升分词稳定性。
# 这是在通用分词器上做最小领域适配，不是任务级先验 —— 任何涉及 AI/会议
# 办公的语料都会用到这些词。
_DOMAIN_WORDS = [
    ("智能体", 10_000),
    ("多智能体", 10_000),
    ("会议助手", 10_000),
    ("会议纪要", 10_000),
    ("大模型", 5_000),
    ("人工智能", 5_000),
    ("推理查询", 5_000),
    ("交付", 2_000),
]
for _w, _f in _DOMAIN_WORDS:
    jieba.add_word(_w, freq=_f)


_EN_PAT = re.compile(r"[A-Za-z][A-Za-z0-9\-]*")


def tokenize(text: str) -> List[str]:
    # 英文单独切，再对剩余（主要是中文）用 jieba
    tokens: List[str] = []
    last = 0
    for m in _EN_PAT.finditer(text):
        if m.start() > last:
            tokens.extend(t for t in jieba.lcut(text[last:m.start()]) if t.strip())
        tokens.append(m.group().lower())
        last = m.end()
    if last < len(text):
        tokens.extend(t for t in jieba.lcut(text[last:]) if t.strip())
    return tokens


class BM25Index:
    def __init__(self, corpus: List[str]):
        self._tokenized = [tokenize(c) for c in corpus]
        self._bm25 = BM25Okapi(self._tokenized)
        self._n = len(corpus)

    def topk(self, query: str, k: int) -> List[int]:
        q_tok = tokenize(query)
        if not q_tok:
            return []
        scores = self._bm25.get_scores(q_tok)
        # argpartition 取 topk，再按原分数排序
        k = min(k, self._n)
        idx = scores.argpartition(-k)[-k:]
        return idx[scores[idx].argsort()[::-1]].tolist()
