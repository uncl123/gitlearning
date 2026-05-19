"""
原文查询系统 · 盲法集成主入口

流水线：
    ┌───────── BM25 (jieba) top-120 ─────────┐
                                              ├── ∪ → 候选池
    └───────── bge-m3 dense top-120 ─────────┘
              │
              ├─→ bge-reranker-v2-m3 精排 (keep top-80)
              │
              ├──→ M1 dense percentile         ← 纯数据
              ├──→ M2 CE percentile             ← 纯数据
              ├──→ M3 rephrase self-consistency ← LLM+数据
              ├──→ M4 CoT judge                 ← LLM
              ├──→ M5 query expansion           ← LLM+dense
              └──→ M6 keyword filter            ← LLM
              │
              ▼
         HYBRID  = M6 ∩ (≥2 of M1..M5)       ← 语义过滤 × 词汇护栏
              │
              ▼
         ADAPTIVE: |M6| ≤ 30 ?  M6 : HYBRID   ← 输出

输出：
  result.json                  — ADAPTIVE 结果（提交版）
  output/blind/M*.json         — 每个方法独立输出，便于复盘
  output/blind/ENS2.json,
         ENS3.json, HYBRID.json
"""
from __future__ import annotations
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from config import AppConfig
from data import load_lines, load_queries
from retrieval.bm25 import BM25Index
from retrieval.dense import DenseIndex
from rerank.cross_encoder import CrossEncoderReranker
from rerank.blind_judge import BlindJudge
from methods import (
    m1_dense_percentile, m2_ce_percentile,
    m3_self_consistency, m4_cot_judge,
    m5_query_expansion, m6_llm_keyword_filter,
)
from ensemble import consensus, hybrid as hybrid_select, select_adaptive

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s %(name)s :: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("blind")


def run() -> None:
    cfg = AppConfig()
    paths = cfg.paths
    rc = cfg.retrieval
    lines = load_lines(paths.abs(paths.text_file))
    queries = load_queries(paths.abs(paths.input_json))
    corpus = [l.text for l in lines]
    log.info("loaded %d lines, %d queries", len(lines), len(queries))

    log.info("indexing: BM25 + bge-m3 dense ...")
    bm25 = BM25Index(corpus)
    dense = DenseIndex(cfg.model.embed_name, cfg.model.device, cfg.model.embed_batch)
    dense.build(corpus)

    log.info("loading rerankers: bge-reranker-v2-m3 + Qwen2.5-7B-Instruct ...")
    ce = CrossEncoderReranker(cfg.model.reranker_name, cfg.model.device,
                              cfg.model.rerank_batch)
    bj = BlindJudge(model_name=cfg.model.llm_name, device=cfg.model.device,
                    dtype=cfg.model.llm_dtype)
    llm, tok = bj.model, bj.tok

    out_root = paths.abs(Path("output/blind"))
    out_root.mkdir(parents=True, exist_ok=True)

    per_method = {k: [] for k in
                  ["M1", "M2", "M3", "M4", "M5", "M6",
                   "ENS2", "ENS3", "HYBRID", "ADAPTIVE"]}
    submission: list = []

    for q in queries:
        log.info("==== Q: %s", q.question)
        uni = sorted(set(bm25.topk(q.question, rc.bm25_topk)) |
                     set(dense.topk(q.question, rc.dense_topk)))
        log.info("union candidates: %d", len(uni))

        dense_sim = dense.sim(q.question)               # [N]
        pairs = [(i, lines[i].text) for i in uni]
        ce_ranked = ce.rerank(q.question, pairs, keep=len(pairs))
        ce_scores = {i: s for i, s in ce_ranked}
        pool_ids = [i for i, _ in ce_ranked[:rc.ce_keep]]
        pool = {i: lines[i].text for i in pool_ids}

        s1 = m1_dense_percentile(dense_sim, rc.m1_pct)
        s2 = m2_ce_percentile(ce_scores, rc.m2_pct)
        s3 = m3_self_consistency(q.question, bj, llm, tok, pool,
                                 n_rephrase=rc.m3_n_rephrase,
                                 min_votes=rc.m3_min_votes)
        s4 = m4_cot_judge(q.question, pool, bj)
        s5 = m5_query_expansion(q.question, dense, llm, tok,
                                topk_each=rc.m5_topk_each,
                                min_occur=rc.m5_min_occur)
        s6 = m6_llm_keyword_filter(q.question, [l.text for l in lines], llm, tok)

        sels = {"M1": s1, "M2": s2, "M3": s3, "M4": s4, "M5": s5, "M6": s6}
        for k, v in sels.items():
            log.info("  %s -> %d", k, len(v))

        ens2 = consensus(sels, 2)
        ens3 = consensus(sels, 3)
        hybrid = hybrid_select(sels, gate_key="M6", k=2)
        adaptive, picked = select_adaptive(s6, hybrid, rc.adaptive_m6_max,
                                            fallback=ens2)
        log.info("  ENS2=%d  ENS3=%d  HYBRID=%d  ADAPTIVE=%d (picked=%s)",
                 len(ens2), len(ens3), len(hybrid), len(adaptive), picked)

        all_sels = {**sels, "ENS2": ens2, "ENS3": ens3,
                    "HYBRID": hybrid, "ADAPTIVE": adaptive}
        for name, s in all_sels.items():
            per_method[name].append({
                "question": q.question,
                "question_type": q.question_type,
                "answer_list": [lines[i].text for i in sorted(s)],
            })
        submission.append({
            "question": q.question,
            "question_type": q.question_type,
            "answer_list": [lines[i].text for i in sorted(adaptive)],
        })

    for name, payload in per_method.items():
        (out_root / f"{name}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8")
    result_path = paths.abs(Path("result.json"))
    result_path.write_text(
        json.dumps(submission, ensure_ascii=False, indent=2),
        encoding="utf-8")
    log.info("wrote %s", result_path)


if __name__ == "__main__":
    run()
