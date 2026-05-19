import json
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path


os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HUGGINGFACE_HUB_ENDPOINT"] = "https://hf-mirror.com"

import numpy as np

try:
    import faiss
    from sentence_transformers import SentenceTransformer

    HAS_DENSE = True
except ImportError:
    faiss = None
    SentenceTransformer = None
    HAS_DENSE = False

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch

    HAS_LLM = True
except ImportError:
    torch = None
    AutoTokenizer = None
    AutoModelForCausalLM = None
    HAS_LLM = False


STOPWORDS = {
    "哪些", "什么", "多少", "有关", "相关", "提到", "提到了",
    "员工", "述职", "报告", "中", "的", "了", "或", "和",
    "及", "与", "进行", "一个", "一些", "这个", "那个", "情况",
    "方面", "相关的", "相关工作", "相关技术"
}

QUERY_NOISE_PATTERNS = [
    re.compile(p) for p in [
        r"哪些员工", r"谁提到", r"提到了", r"提到", r"请问", r"有没有",
        r"项目或工作中", r"工作中", r"过程中", r"相关的", r"相关"
    ]
]

EMBED_MODEL_NAME = os.environ.get("EMBED_MODEL_NAME", "shibing624/text2vec-base-chinese")
LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "Qwen/Qwen2.5-7B-Instruct")
MAX_LINE_CHARS = 256
MAX_SEGMENT_CHARS = 1200
ENCODE_BATCH_SIZE = 4
MAX_SEQ_LENGTH = 256
MAX_RESULTS_PER_QUERY = 30
PER_SEGMENT_LIMIT = 4
TOP_K_RECALL = 200

START_PATTERNS = [
    re.compile(p) for p in [
        r"开始述职", r"汇报.*工作", r"请允许我汇报",
        r"我的述职汇报", r"一季度的工作情况", r"大家好", r"到我"
    ]
]

END_PATTERNS = [
    re.compile(p) for p in [
        r"汇报结束", r"述职完毕", r"谢谢大家",
        r"请批评指正", r"耐心聆听"
    ]
]

WEAK_WORDS = {"嗯", "啊", "呃", "好的", "谢谢", "然后", "那下一个", "就是这样"}


LLM_LINE_RERANK_PROMPT = """你是一个信息抽取专家。给定一个用户问题和一个员工述职行文本，
请判断该行文本是否回答了用户的问题。

用户问题：{question}

员工述职行文本：
{line_text}

请严格按以下JSON格式输出（只输出JSON，不要有其他内容）：
{{
    "relevant": true或false,
    "reason": "简短说明判断理由"
}}

判断标准：
1. relevant=true 当且仅当该行明确提到了与问题相关的内容
2. 如果该行是泛泛而谈的口水话开场白，relevant应为false
3. 只判断这一行，不要考虑上下文
"""


@dataclass
class EvidenceLine:
    line_id: int
    segment_id: int
    text: str
    normalized: str
    tokens: list
    grams: Counter


@dataclass
class Segment:
    segment_id: int
    lines: list
    normalized: str
    tokens: list
    grams: Counter
    raw_text: str = ""


@dataclass
class LineResult:
    line: EvidenceLine
    recall_score: float
    llm_relevant: bool = False
    llm_score: float = 0.0


class DocumentParser:
    def __init__(self, file_path: str):
        self.raw_sentences = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("讲话人:"):
                    self.raw_sentences.append(
                        self._ensure_trailing_newline(line)
                    )

    @staticmethod
    def _ensure_trailing_newline(text: str) -> str:
        return text.rstrip("\r\n") + "\n"


class QueryUnderstanding:
    def __init__(self, question: str, question_type: str = ""):
        self.question = question or ""
        self.question_type = question_type or ""
        self.cleaned_question = self._clean_question(self.question)
        self.is_employee_query = (
            "哪些员工" in self.question or "对比性查询" in self.question_type
        )
        self.keywords = self._extract_keywords()

    def _extract_keywords(self) -> list[str]:
        raw_parts = []
        for part in re.split(r"[？?；;，,、以及和或/ ]+", self.cleaned_question):
            part = part.strip()
            if not part:
                continue
            raw_parts.extend(self._split(part))
            if len(part) >= 2:
                raw_parts.append(part)

        filtered = []
        for w in raw_parts:
            w = w.strip()
            if not w or w in STOPWORDS:
                continue
            if len(w) == 1 and not re.fullmatch(r"[A-Za-z0-9]", w):
                continue
            if w not in filtered:
                filtered.append(w)
        return filtered

    @staticmethod
    def _clean_question(text: str) -> str:
        cleaned = text or ""
        for pattern in QUERY_NOISE_PATTERNS:
            cleaned = pattern.sub(" ", cleaned)
        return re.sub(r"\s+", " ", cleaned).strip()

    def _split(self, text: str) -> list[str]:
        return re.findall(r"[A-Za-z]+|[\u4e00-\u9fff]{1,8}|\d+", text)


class BM25Index:
    def __init__(self, docs: list[list[str]]):
        self.docs = docs
        self.n = len(docs)
        self.avgdl = sum(len(d) for d in docs) / max(self.n, 1)
        self.df = Counter()
        for d in docs:
            for t in set(d):
                self.df[t] += 1
        self.idf = {
            t: math.log(1 + (self.n - f + 0.5) / (f + 0.5))
            for t, f in self.df.items()
        }

    def score(self, query: list[str], idx: int) -> float:
        if idx >= self.n or not self.docs[idx]:
            return 0.0
        doc = self.docs[idx]
        tf = Counter(doc)
        dl = len(doc)
        s = 0.0
        for t in query:
            if t not in tf:
                continue
            num = tf[t] * 2.5
            den = tf[t] + 1.5 * (1 - 0.75 + 0.75 * dl / max(self.avgdl, 1e-9))
            s += self.idf.get(t, 0.0) * num / den
        return s


class DenseIndexer:
    def __init__(
        self,
        cache_dir: str,
        line_texts: list[str],
        seg_texts: list[str]
    ):
        self.available = HAS_DENSE
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.line_texts = line_texts
        self.seg_texts = seg_texts
        self.model = None
        self.line_index = None
        self.seg_index = None

        if self.available:
            try:
                self._build_or_load()
            except Exception as e:
                self.available = False
                self.line_index = None
                self.seg_index = None
                print(f"向量索引初始化失败，已回退到稀疏检索: {e}")

    def _meta_path(self) -> Path:
        return self.cache_dir / "meta.json"

    def _load_model(self):
        if self.model is None:
            model_kwargs = {"trust_remote_code": True}
            try:
                self.model = SentenceTransformer(EMBED_MODEL_NAME, **model_kwargs)
            except TypeError:
                self.model = SentenceTransformer(EMBED_MODEL_NAME)
            self.model.max_seq_length = MAX_SEQ_LENGTH

    def _build_or_load(self):
        meta = {
            "model": EMBED_MODEL_NAME,
            "line_count": len(self.line_texts),
            "seg_count": len(self.seg_texts)
        }
        line_idx = self.cache_dir / "line.faiss"
        seg_idx = self.cache_dir / "segment.faiss"

        if line_idx.exists() and seg_idx.exists() and self._meta_path().exists():
            try:
                cached = json.loads(self._meta_path().read_text(encoding="utf-8"))
                if cached == meta:
                    self.line_index = faiss.read_index(str(line_idx))
                    self.seg_index = faiss.read_index(str(seg_idx))
                    return
            except Exception:
                pass

        self._load_model()
        line_vec = self._encode(self.line_texts)
        seg_vec = self._encode(self.seg_texts)
        self.line_index = self._make_index(line_vec)
        self.seg_index = self._make_index(seg_vec)
        faiss.write_index(self.line_index, str(line_idx))
        faiss.write_index(self.seg_index, str(seg_idx))
        self._meta_path().write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

    def _encode(self, texts: list[str]):
        safe_texts = []
        for text in texts:
            limit = MAX_SEGMENT_CHARS if len(text) > MAX_LINE_CHARS else MAX_LINE_CHARS
            safe_texts.append(text[:limit])
        vec = self.model.encode(
            safe_texts,
            batch_size=ENCODE_BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        return np.asarray(vec, dtype="float32")

    @staticmethod
    def _make_index(vectors):
        dim = vectors.shape[1]
        idx = faiss.IndexFlatIP(dim)
        idx.add(vectors)
        return idx

    def search_lines(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        return self._search(self.line_index, query, top_k)

    def search_segments(
        self,
        query: str,
        top_k: int = 8
    ) -> list[tuple[int, float]]:
        return self._search(self.seg_index, query, top_k)

    def _search(self, index, query: str, top_k: int) -> list[tuple[int, float]]:
        if not self.available or index is None:
            return []
        try:
            self._load_model()
            q = self._encode([query])
            scores, ids = index.search(q, min(top_k, index.ntotal))
            return [
                (int(i), float(s))
                for i, s in zip(ids[0], scores[0])
                if i != -1
            ]
        except Exception as e:
            self.available = False
            self.line_index = None
            self.seg_index = None
            print(f"向量检索查询失败，已关闭 dense 检索: {e}")
            return []


class LLMReranker:
    def __init__(self, model_name: str = LLM_MODEL_NAME):
        self.available = HAS_LLM and torch is not None  # 启用 LLM 精排
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self._initialized = False

    def _initialize(self):
        if self._initialized or not self.available:
            return
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                dtype=torch.float16,
                device_map="auto"  # 使用 GPU
            )
            self._initialized = True
        except Exception as e:
            self.available = False
            print(f"LLM初始化失败，已禁用LLM精排: {e}")

    def rerank_lines(
        self,
        query: str,
        line_results: list[LineResult],
        top_k: int = 5
    ) -> list[LineResult]:
        self._initialize()

        if not self.available or self.model is None:
            return self._fallback_rerank(line_results, top_k)

        results = []
        for lr in line_results:
            try:
                llm_result = self._query_llm(query, lr.line.text)
                lr.llm_relevant = llm_result["relevant"]
                lr.llm_score = 1.0 if llm_result["relevant"] else 0.0
                results.append(lr)
            except Exception:
                results.append(lr)

        results.sort(
            key=lambda x: (x.llm_relevant, x.llm_score, x.recall_score),
            reverse=True
        )
        return results[:top_k]

    def _query_llm(self, query: str, line_text: str) -> dict:
        prompt = LLM_LINE_RERANK_PROMPT.format(
            question=query,
            line_text=line_text.replace("讲话人:", "").strip()
        )

        messages = [
            {"role": "system", "content": "你是一个严格的信息抽取助手。"},
            {"role": "user", "content": prompt}
        ]

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False
        )

        response = self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )

        return self._parse_llm_response(response)

    @staticmethod
    def _parse_llm_response(response: str) -> dict:
        try:
            json_match = re.search(r'\{[^}]+\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass

        if "relevant" in response.lower():
            relevant = "true" in response.lower().split("relevant")[1][:10]
            return {"relevant": relevant}
        return {"relevant": False}

    @staticmethod
    def _fallback_rerank(
        line_results: list[LineResult],
        top_k: int
    ) -> list[LineResult]:
        results = []
        for lr in line_results:
            lr.llm_relevant = True
            lr.llm_score = lr.recall_score
            results.append(lr)
        results.sort(key=lambda x: x.recall_score, reverse=True)
        return results[:top_k]


class RetrievalSystem:
    def __init__(self, documents: list[str], cache_dir: str):
        self.lines, self.segments = self._build_segments(documents)
        self.line_bm25 = BM25Index([x.tokens for x in self.lines])
        self.seg_bm25 = BM25Index([x.tokens for x in self.segments])

        line_texts = [x.text[:MAX_LINE_CHARS] for x in self.lines]
        segment_texts = [
            "".join(l.text for l in s.lines)[:MAX_SEGMENT_CHARS]
            for s in self.segments
        ]

        self.dense = DenseIndexer(cache_dir, line_texts, segment_texts)
        self.llm_reranker = LLMReranker()

    def retrieve(
        self,
        query: str,
        question_type: str = "",
        top_k: int = MAX_RESULTS_PER_QUERY
    ) -> list[str]:
        u = QueryUnderstanding(query, question_type)
        recall_results = self._recall(u)
        reranked = self._rerank(u, recall_results)
        return self._format_output(reranked, u, top_k)

    def _build_segments(self, docs: list[str]):
        lines = []
        segs = []
        cur = []
        seg_id = 0
        prev = ""

        for raw in docs:
            content = self._strip(raw)
            if cur and (self._is_start(content) or self._is_end(prev)):
                segs.append(self._finalize(seg_id, cur))
                cur = []
                seg_id += 1

            ev = self._build_line(len(lines), seg_id, raw)
            lines.append(ev)
            cur.append(ev)
            prev = content

            if self._is_end(content):
                segs.append(self._finalize(seg_id, cur))
                cur = []
                seg_id += 1
                prev = ""

        if cur:
            segs.append(self._finalize(seg_id, cur))

        return lines, segs

    def _build_line(self, line_id: int, segment_id: int, text: str):
        n = self._normalize(text)
        return EvidenceLine(
            line_id=line_id,
            segment_id=segment_id,
            text=text,
            normalized=n,
            tokens=self._terms(n),
            grams=self._grams(n)
        )

    def _finalize(self, seg_id: int, cur: list[EvidenceLine]):
        merged = "".join(x.normalized for x in cur)
        tokens = []
        grams = Counter()
        for x in cur:
            tokens.extend(x.tokens)
            grams.update(x.grams)

        raw_text = "".join(x.text for x in cur)

        return Segment(
            segment_id=seg_id,
            lines=list(cur),
            normalized=merged,
            tokens=tokens,
            grams=grams,
            raw_text=raw_text
        )

    def _recall(self, u: QueryUnderstanding) -> list[LineResult]:
        line_scores = defaultdict(float)

        for line in self.lines:
            bm25_score = self.line_bm25.score(u.keywords, line.line_id)
            fuzzy_score = self._fuzzy_match(line, u)
            if bm25_score > 0:
                line_scores[line.line_id] += bm25_score * 1.1
            if fuzzy_score > 0:
                line_scores[line.line_id] += fuzzy_score * 0.55

        for idx, score in self.dense.search_lines(u.question, top_k=30):
            line_scores[idx] += score * 4.2

        seg_scores = defaultdict(float)
        for seg in self.segments:
            bm25_s = self.seg_bm25.score(u.keywords, seg.segment_id) * 1.0
            fuzzy_s = self._fuzzy_seg_match(seg, u) * 0.45
            if bm25_s > 0 or fuzzy_s > 0:
                seg_scores[seg.segment_id] += bm25_s + fuzzy_s

        for idx, score in self.dense.search_segments(u.question, top_k=10):
            seg_scores[idx] += score * 3.6

        ordered_segs = sorted(seg_scores.items(), key=lambda x: x[1], reverse=True)[:8]
        for rank, (sid, s) in enumerate(ordered_segs, 1):
            bonus = s / (1 + 0.35 * rank)
            seg = self.segments[sid]
            for line in seg.lines:
                line_scores[line.line_id] += bonus * 0.38

        line_results = []
        for lid, score in line_scores.items():
            if score > 0:
                line_results.append(LineResult(
                    line=self.lines[lid],
                    recall_score=score
                ))

        line_results.sort(key=lambda x: x.recall_score, reverse=True)
        return line_results[:TOP_K_RECALL]

    def _rerank(
        self,
        u: QueryUnderstanding,
        recall_results: list[LineResult]
    ) -> list[LineResult]:
        return self.llm_reranker.rerank_lines(
            u.question,
            recall_results,
            top_k=TOP_K_RECALL
        )

    def _format_output(
        self,
        results: list[LineResult],
        u: QueryUnderstanding,
        top_k: int
    ) -> list[str]:
        if not u.is_employee_query:
            return self._format_non_employee(results, top_k)
        return self._format_employee(results, top_k)

    def _format_non_employee(
        self,
        results: list[LineResult],
        top_k: int
    ) -> list[str]:
        answers = []
        seen = set()

        for result in results:
            if not result.llm_relevant and result.recall_score < 1.2:
                continue

            line_text = self._ensure_output_line(result.line.text)
            if line_text in seen:
                continue

            if self._is_weak_line(line_text):
                continue

            answers.append(line_text)
            seen.add(line_text)
            if len(answers) >= top_k:
                break

        return answers[:top_k]

    def _format_employee(
        self,
        results: list[LineResult],
        top_k: int
    ) -> list[str]:
        by_seg = defaultdict(list)
        for result in results:
            if result.llm_relevant or result.recall_score > 1.2:
                by_seg[result.line.segment_id].append(result)

        ordered_segs = sorted(
            by_seg.items(),
            key=lambda kv: max(x.recall_score for x in kv[1]),
            reverse=True
        )

        answers = []
        seen = set()
        picked_per_seg = defaultdict(int)

        for _, seg_results in ordered_segs:
            for result in seg_results:
                if picked_per_seg[result.line.segment_id] >= PER_SEGMENT_LIMIT:
                    continue

                line_text = self._ensure_output_line(result.line.text)
                if line_text in seen:
                    continue

                if self._is_weak_line(line_text):
                    continue

                answers.append(line_text)
                seen.add(line_text)
                picked_per_seg[result.line.segment_id] += 1
                if len(answers) >= top_k:
                    break

        return answers[:top_k]

    def _fuzzy_match(self, line: EvidenceLine, u: QueryUnderstanding) -> float:
        s = 0.0
        for kw in u.keywords:
            nk = self._normalize(kw)
            if not nk:
                continue
            if nk in line.normalized:
                s += 4.0
            else:
                r = SequenceMatcher(None, nk, line.normalized).ratio()
                if r > 0.12:
                    s += r * 3.0
                s += self._overlap(self._grams(nk), line.grams) * 6.0

        return s - 0.02 * max(len(line.text.strip()) - 24, 0)

    def _fuzzy_seg_match(self, seg: Segment, u: QueryUnderstanding) -> float:
        s = 0.0
        for kw in u.keywords:
            nk = self._normalize(kw)
            if nk and nk in seg.normalized:
                s += 2.8
            else:
                s += self._overlap(self._grams(nk), seg.grams) * 3.2
        return s

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.lower().replace("讲话人:", "")
        text = re.sub(r"\s+", "", text)
        return text.replace("，", "").replace("。", "").replace("、", "")

    @staticmethod
    def _terms(text: str) -> list[str]:
        return re.findall(r"[a-z]+|[\u4e00-\u9fff]{1,4}|\d+", text)

    @staticmethod
    def _grams(text: str, ns=(1, 2, 3)) -> Counter:
        c = Counter()
        if not text:
            return c
        for n in ns:
            for i in range(max(len(text) - n + 1, 0)):
                c[text[i:i + n]] += 1
        return c

    @staticmethod
    def _overlap(q: Counter, d: Counter) -> float:
        total = sum(q.values())
        if not total:
            return 0.0
        return sum(min(v, d.get(k, 0)) for k, v in q.items()) / total

    @staticmethod
    def _strip(text: str) -> str:
        return text.replace("讲话人:", "").strip()

    @staticmethod
    def _is_start(content: str) -> bool:
        return any(p.search(content) for p in START_PATTERNS)

    @staticmethod
    def _is_end(content: str) -> bool:
        return any(p.search(content) for p in END_PATTERNS)

    @staticmethod
    def _is_weak_line(text: str) -> bool:
        content = text.replace("讲话人:", "").strip("，。！？,.!\n ")
        return len(content) <= 2 or content in WEAK_WORDS

    @staticmethod
    def _ensure_output_line(text: str) -> str:
        return text.rstrip("\r\n") + "\n"


def load_questions(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_results(path: str, questions: list[dict]):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(questions, f, ensure_ascii=False, indent=2)


def main():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    parser = DocumentParser(os.path.join(base, "input", "text.txt"))
    retriever = RetrievalSystem(
        parser.raw_sentences,
        os.path.join(base, "output", "vector_index")
    )

    questions = load_questions(os.path.join(base, "input", "input.json"))
    results = []

    for q in questions:
        result = {
            "question": q.get("question", ""),
            "answer_list": retriever.retrieve(
                q.get("question", ""),
                q.get("question_type", "")
            )
        }
        results.append(result)

    save_results(os.path.join(base, "output", "result.json"), results)

    dense_status = "FAISS混合检索已启用" if retriever.dense.available else "向量检索初始化失败，已回退到稀疏检索"
    llm_status = "LLM精排已启用" if retriever.llm_reranker.available else "LLM精排不可用，已使用回退策略"

    print(
        f"检索完成，结果已保存至 output/result.json；"
        f"{dense_status}；{llm_status}"
    )


if __name__ == "__main__":
    main()
