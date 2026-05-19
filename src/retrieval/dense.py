"""
bge-m3 稠密召回。
- 只用 dense 分支（bge-m3 还支持 sparse / colbert，但 dense 对此任务足够）。
- mean-pool + L2 归一化，余弦 = 点积。
- 句向量对全语料 offline 预算，query 在线算即可。
"""
from __future__ import annotations
from typing import List
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel


class DenseIndex:
    def __init__(self, model_name: str, device: str = "cuda", batch: int = 64,
                 max_length: int = 256):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(
            model_name, torch_dtype=torch.float16
        ).to(device).eval()
        self.device = device
        self.batch = batch
        self.max_length = max_length
        self._embs: torch.Tensor | None = None  # [N, D] on cpu

    @torch.no_grad()
    def _encode(self, texts: List[str]) -> torch.Tensor:
        out = []
        for i in range(0, len(texts), self.batch):
            batch = texts[i:i + self.batch]
            enc = self.tok(batch, padding=True, truncation=True,
                           max_length=self.max_length, return_tensors="pt").to(self.device)
            h = self.model(**enc).last_hidden_state        # [B, L, D]
            mask = enc["attention_mask"].unsqueeze(-1)     # [B, L, 1]
            emb = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
            emb = F.normalize(emb, p=2, dim=-1)
            out.append(emb.float().cpu())
        return torch.cat(out, 0)

    def build(self, corpus: List[str]) -> None:
        self._embs = self._encode(corpus)

    def topk(self, query: str, k: int) -> List[int]:
        assert self._embs is not None, "call build() first"
        q = self._encode([query])                 # [1, D]
        sim = (self._embs @ q.T).squeeze(-1)      # [N]
        k = min(k, sim.numel())
        idx = torch.topk(sim, k).indices
        return idx.tolist()

    def sim(self, query: str):
        import numpy as np
        assert self._embs is not None, "call build() first"
        q = self._encode([query])
        s = (self._embs @ q.T).squeeze(-1)
        return s.numpy()
