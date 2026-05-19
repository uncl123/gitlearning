"""
bge-reranker-v2-m3 cross-encoder 精排。
输入 (query, passage) 对，输出标量分数（越高越相关）。
"""
from __future__ import annotations
from typing import List, Tuple
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class CrossEncoderReranker:
    def __init__(self, model_name: str, device: str = "cuda",
                 batch: int = 32, max_length: int = 256):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, torch_dtype=torch.float16
        ).to(device).eval()
        self.device = device
        self.batch = batch
        self.max_length = max_length

    @torch.no_grad()
    def score(self, query: str, passages: List[str]) -> List[float]:
        scores: List[float] = []
        for i in range(0, len(passages), self.batch):
            chunk = passages[i:i + self.batch]
            enc = self.tok([query] * len(chunk), chunk, padding=True,
                           truncation=True, max_length=self.max_length,
                           return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits.squeeze(-1).float().cpu()
            scores.extend(logits.tolist())
        return scores

    def rerank(self, query: str, candidates: List[Tuple[int, str]], keep: int
               ) -> List[Tuple[int, float]]:
        """
        candidates: [(line_idx, text)]
        returns:    [(line_idx, ce_score)]  按 score desc，前 keep 个。
        """
        if not candidates:
            return []
        passages = [c[1] for c in candidates]
        scores = self.score(query, passages)
        ranked = sorted(zip([c[0] for c in candidates], scores),
                        key=lambda x: x[1], reverse=True)
        return ranked[:keep]
