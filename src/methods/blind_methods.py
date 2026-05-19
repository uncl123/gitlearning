"""
六个盲法 (zero peeking of gold / data distribution).

设计约束：
- 任一方法不得引用具体领域词 (智能体/会议助手/困难 ...)。
- 阈值要么硬常数（如 YES/NO logit 比 0）或者从数据分布自算（百分位 / knee）。
- few-shot 一律不使用。

方法列表：
  M1 dense_percentile           bge-m3 余弦相似度 top-0.5% 分位
  M2 ce_percentile              bge-reranker-v2-m3 logit 在候选池 top-1% 分位
  M3 self_consistency           LLM 对 query 改写 4 次, 每候选多数投票 ≥2 才入选
  M4 cot_judge                  Qwen CoT, 0-shot, <ans>YES</ans> 解析
  M5 query_expansion            LLM 生成 4 条变体, 各 dense top-40, 出现 ≥3 次入选
  M6 llm_keyword_filter         让 LLM 从 query 抽核心字/词, 原文含任一即通过

组合策略在 run.py 中定义 (HYBRID / ADAPTIVE).
"""
from __future__ import annotations
import json
import re
import logging
from typing import Dict, List, Set

import numpy as np
import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# M1 — 纯嵌入 + 百分位
# ---------------------------------------------------------------------------
def m1_dense_percentile(dense_sim: np.ndarray, top_pct: float = 0.995) -> Set[int]:
    """dense_sim: shape [N] 的 cos 相似度；返回 top_pct 以上的行号集合。"""
    thr = float(np.quantile(dense_sim, top_pct))
    idx = np.where(dense_sim >= thr)[0]
    logger.info("  M1 pct=%.3f thr=%.3f -> %d", top_pct, thr, len(idx))
    return set(idx.tolist())


# ---------------------------------------------------------------------------
# M2 — CE 百分位阈值（数据驱动，非答案驱动）
# ---------------------------------------------------------------------------
def m2_ce_percentile(ce_scores: Dict[int, float], top_pct: float = 0.99) -> Set[int]:
    """ce_scores: {line_idx: logit}；在该分布上取 top_pct 分位为阈值。"""
    if not ce_scores:
        return set()
    arr = np.array(list(ce_scores.values()))
    thr = float(np.quantile(arr, top_pct))
    sel = {i for i, s in ce_scores.items() if s >= thr}
    logger.info("  M2 pct=%.3f thr=%.3f -> %d", top_pct, thr, len(sel))
    return sel


# ---------------------------------------------------------------------------
# M3 — 改写自洽投票
# ---------------------------------------------------------------------------
_REPHRASE_SYSTEM = (
    "改写下面的查询，要求：(1) 核心意思不变；(2) 表达尽量与原句不同；"
    "(3) 只输出改写后的一句，不要解释。"
)


def _generate(llm, tok, system: str, user: str,
              max_new: int = 96, temperature: float = 1.0,
              top_p: float = 0.95, do_sample: bool = True) -> str:
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": user}]
    try:
        prompt = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        prompt = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt").to(llm.device)
    with torch.no_grad():
        out = llm.generate(
            **enc, max_new_tokens=max_new,
            do_sample=do_sample, temperature=temperature, top_p=top_p,
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def m3_self_consistency(
    query: str, judge, llm, tok,
    candidates: Dict[int, str],
    n_rephrase: int = 4, min_votes: int = 2,
) -> Set[int]:
    """对 query 做 n_rephrase 次改写（含原句），每行累计 YES 票 ≥ min_votes 才入选。"""
    rephrases, seen = [query], {query}
    tries = 0
    while len(rephrases) < n_rephrase and tries < n_rephrase * 3:
        tries += 1
        t = 1.0 + 0.1 * tries
        r = _generate(llm, tok, _REPHRASE_SYSTEM, f"原查询：{query}",
                      max_new=80, temperature=t)
        r = r.splitlines()[0].strip() if r else ""
        if len(r) > 4 and r not in seen:
            rephrases.append(r)
            seen.add(r)
    logger.info("  M3 rephrases: %s", rephrases)

    ids = list(candidates.keys())
    texts = [candidates[i] for i in ids]
    votes = {i: 0 for i in ids}
    for q in rephrases:
        probs = judge.yes_prob(q, texts, batch=4)
        for i, p in zip(ids, probs):
            if p >= 0.5:
                votes[i] += 1
    sel = {i for i, v in votes.items() if v >= min_votes}
    logger.info("  M3 min_votes=%d -> %d", min_votes, len(sel))
    return sel


# ---------------------------------------------------------------------------
# M4 — CoT 判断 (0-shot)
# ---------------------------------------------------------------------------
_COT_SYSTEM = (
    "你是严谨的文本相关性评审员。给定一个查询和一段原文行，判断该原文行是否能直接回答该查询。"
    "原文可能是 ASR 转写存在错字，允许同义推断。"
    "先在 <think></think> 里简要推理，再在 <ans></ans> 里给出最终 YES 或 NO。"
)


def _batch_generate(llm, tok, system: str, users: List[str],
                    max_new: int = 80, batch: int = 16) -> List[str]:
    """批量解码，显著加速 M4（Qwen3.5 慢路径友好）。"""
    outs: List[str] = []
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    for i in range(0, len(users), batch):
        chunk = users[i:i + batch]
        prompts = []
        for u in chunk:
            msgs = [{"role": "system", "content": system},
                    {"role": "user", "content": u}]
            try:
                p = tok.apply_chat_template(msgs, tokenize=False,
                    add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                p = tok.apply_chat_template(msgs, tokenize=False,
                    add_generation_prompt=True)
            prompts.append(p)
        enc = tok(prompts, padding=True, return_tensors="pt").to(llm.device)
        with torch.no_grad():
            out = llm.generate(**enc, max_new_tokens=max_new,
                do_sample=False, pad_token_id=tok.eos_token_id)
        for j in range(out.shape[0]):
            txt = tok.decode(out[j][enc["input_ids"].shape[1]:],
                             skip_special_tokens=True)
            outs.append(txt)
    return outs


def m4_cot_judge(query: str, candidates: Dict[int, str], judge,
                 threshold: float = 0.7) -> Set[int]:
    """Strict judge: 用 BlindJudge YES/NO logit 比值，阈值 0.7 (严于 M3 的 0.5)。
    原名 m4_cot_judge 保留；实现从 CoT 文本解析换成 logit，更稳更快。"""
    if not candidates:
        return set()
    ids = list(candidates.keys())
    texts = [candidates[i].strip() for i in ids]
    probs = judge.yes_prob(query, texts, batch=8)
    sel = {i for i, p in zip(ids, probs) if p >= threshold}
    logger.info("  M4 logit thr=%.2f -> %d", threshold, len(sel))
    return sel


# ---------------------------------------------------------------------------
# M5 — Query expansion
# ---------------------------------------------------------------------------
_EXPAND_SYSTEM = (
    "针对给定的查询，生成 4 条语义等价或更聚焦的变体，"
    "每行一条，不编号，不解释。变体之间要互不相同。"
)


def m5_query_expansion(
    query: str, dense_index, llm, tok,
    topk_each: int = 40, min_occur: int = 3,
) -> Set[int]:
    """LLM 生成变体 → 每变体 dense top-k → 出现次数 ≥ min_occur 入选。"""
    txt = _generate(llm, tok, _EXPAND_SYSTEM, query,
                    max_new=160, temperature=0.9)
    variants = [s.strip() for s in txt.splitlines() if len(s.strip()) > 4][:4]
    queries = [query] + variants
    logger.info("  M5 variants: %s", queries)

    counts: Dict[int, int] = {}
    for q in queries:
        for i in dense_index.topk(q, topk_each):
            counts[i] = counts.get(i, 0) + 1
    sel = {i for i, c in counts.items() if c >= min_occur}
    logger.info("  M5 topk=%d min_occur=%d -> %d", topk_each, min_occur, len(sel))
    return sel


# ---------------------------------------------------------------------------
# M6 — LLM-derived 关键词白名单
# ---------------------------------------------------------------------------
_KEYWORD_SYSTEM = (
    "你是中文检索专家。给定一个查询，列出答案行中'几乎必然会出现'的核心字或词"
    "（包括同义词 / ASR 可能错字变体）。只列名词/术语，不要动词/停用词。"
    '以 JSON 数组输出，例如：["A","B"]。数量 4-10 个。不要解释。'
)


def _llm_keywords(query: str, llm, tok, max_new: int = 160) -> List[str]:
    txt = _generate(llm, tok, _KEYWORD_SYSTEM, f"查询：{query}",
                    max_new=max_new, temperature=0.0, do_sample=False)
    m = re.search(r"\[[^\]]+\]", txt, re.S)
    if not m:
        return []
    try:
        kws = json.loads(m.group(0))
        return [str(k).strip() for k in kws if str(k).strip()]
    except Exception:
        return []


def m6_llm_keyword_filter(
    query: str, lines: List[str], llm, tok,
    max_keywords: int = 10, max_hit_ratio: float = 0.10,
) -> Set[int]:
    """LLM 从 query 抽核心字/词，原文字符串匹配任一即通过。
    若命中 > max_hit_ratio*|lines| (关键词太泛)，判定失效返回空集。"""
    kws = _llm_keywords(query, llm, tok)[:max_keywords]
    kws = [k for k in kws if k]
    logger.info("  M6 keywords: %s", kws)
    if not kws:
        return set()
    sel: Set[int] = set()
    for i, txt in enumerate(lines):
        for k in kws:
            if k in txt:
                sel.add(i)
                break
    if len(sel) > max_hit_ratio * len(lines):
        logger.info("  M6 too broad (%d / %d) -> drop", len(sel), len(lines))
        return set()
    logger.info("  M6 matched -> %d", len(sel))
    return sel
