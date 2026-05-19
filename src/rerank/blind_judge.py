"""
Blind LLM judge: zero-shot, 无 few-shot (不含任何对本题数据的'偷看').
仅一句通用 instruction, YES/NO token-family logsumexp 比值输出.

与 llm_judge.py 的差异:
- 没有 FEWSHOT (完全 0-shot)
- 没有针对'智能体/会议助手'等领域词的强调
- 可选 think (短CoT), 但默认关闭以省 token
"""
from __future__ import annotations
from typing import List
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


BLIND_SYSTEM = (
    "你是文本相关性评审员。判断给定的原文行是否可以直接作为对查询的'最短切片回答'。\n"
    "原则: 原文必须明确、具体地涉及查询所问对象(或其明显错字同义变体),仅相关/同段其它信息不算。\n"
    "仅输出一个 token: YES 或 NO. 不解释."
)


def _messages(query: str, line: str) -> list:
    return [
        {"role": "system", "content": BLIND_SYSTEM},
        {"role": "user",
         "content": f"查询:{query}\n原文行:{line.strip()}\n回答:"},
    ]


class BlindJudge:
    def __init__(self, model=None, tok=None,
                 model_name: str = "", device: str = "cuda",
                 dtype: str = "bfloat16"):
        if model is not None and tok is not None:
            self.tok = tok
            self.model = model
        else:
            torch_dtype = getattr(torch, dtype)
            self.tok = AutoTokenizer.from_pretrained(model_name)
            self.tok.padding_side = "left"
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, dtype=torch_dtype, device_map=device,
            ).eval()
        self.device = device

        def head_ids(words):
            ids = set()
            for w in words:
                enc = self.tok.encode(w, add_special_tokens=False)
                if enc:
                    ids.add(enc[0])
            return sorted(ids)

        self.yes_ids = head_ids(["YES", " YES", "Yes", " Yes", "yes", " yes", "是", " 是"])
        self.no_ids  = head_ids(["NO",  " NO",  "No",  " No",  "no",  " no",  "否", " 否"])

    def _prompt(self, query: str, line: str) -> str:
        try:
            return self.tok.apply_chat_template(
                _messages(query, line), tokenize=False,
                add_generation_prompt=True, enable_thinking=False,
            )
        except TypeError:
            return self.tok.apply_chat_template(
                _messages(query, line), tokenize=False, add_generation_prompt=True,
            )

    @torch.no_grad()
    def yes_prob(self, query: str, lines: List[str], batch: int = 8) -> List[float]:
        if not lines:
            return []
        probs: List[float] = []
        yes_t = torch.tensor(self.yes_ids, device=self.device)
        no_t  = torch.tensor(self.no_ids,  device=self.device)

        for i in range(0, len(lines), batch):
            chunk = lines[i:i + batch]
            prompts = [self._prompt(query, l) for l in chunk]
            enc = self.tok(prompts, padding=True, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits[:, -1, :]
            yes_lse = torch.logsumexp(logits.index_select(-1, yes_t), dim=-1)
            no_lse  = torch.logsumexp(logits.index_select(-1, no_t),  dim=-1)
            p = torch.sigmoid((yes_lse - no_lse).float()).cpu().tolist()
            probs.extend(p)
        return probs
