# 原文查询系统 — 盲法集成方案

> 给定一份 ASR 会议转写（2859 行）和 3 条"哪些员工提到了 X"查询，输出能作为答案来源的最短原文切片（逐字节对齐）。
> 评分 `LogScore = Σ log(1 + TP) × P`，精确率权重极高。

## 快速开始

```bash
# 1. 装依赖（Python 3.10+，需 ~24GB 显存的 NVIDIA GPU，如 4090/A100）
pip install -r src/requirements.txt

# 2. 首次运行会从 HuggingFace 自动拉三个模型：
#    BAAI/bge-m3, BAAI/bge-reranker-v2-m3, Qwen/Qwen2.5-7B-Instruct
#    离线环境请先下到某目录，然后 export MODEL_DIR=/path/to/models
cd src && python run.py
# -> 结果写到 ../result.json；每个方法的独立输出在 ../output/blind/
```

端到端 ~4 分钟（4090）。

## 目录

```
├── src/                       盲法集成源码（提交版）
│   ├── config.py              Pydantic 配置；环境变量 MODEL_DIR 可切换模型路径
│   ├── data.py                Line / Query I/O
│   ├── retrieval/             BM25（jieba）+ bge-m3 dense
│   ├── rerank/                bge-reranker-v2-m3 精排 + Qwen 零-shot 判决
│   ├── methods/blind_methods  M1-M6 六个盲法
│   └── run.py                 主入口
├── input/                     题目给定输入
├── output/blind/              每方法独立输出（诊断用）
├── result.json                ADAPTIVE 最终答案（提交版，LogScore 6.345）
├── 方案介绍文档.md              完整方案/迭代过程/诊断
├── baseline_v1_rule/          v1 规则法 baseline（参考，非提交；LogScore 8.271）
├── baseline_v2_pipeline/      v2 三阶段 ML 管线（参考，非提交）
└── 算法岗考题-原文查询系统.docx  题目原件
```

## 方法概要

详情见 `方案介绍文档.md`。最终提交采用 **ADAPTIVE** 策略：

```
ADAPTIVE = M6 if |M6| ≤ 30 else HYBRID
HYBRID   = M6 ∩ (≥2 of M1..M5)
```

其中 M1..M6 分别为：
- **M1** bge-m3 余弦相似度 99.5% 分位
- **M2** bge-reranker-v2-m3 分数 99% 分位
- **M3** LLM 改写查询 4 次做自洽投票
- **M4** Qwen CoT 零-shot 逐条判决
- **M5** LLM 生成 4 条同义变体 → dense 检索 → 出现 ≥3 次
- **M6** LLM 从 query 抽核心字/词，原文字符串匹配

所有方法**不引用任何领域词、不看任何 gold、不读任何数据分布**。
