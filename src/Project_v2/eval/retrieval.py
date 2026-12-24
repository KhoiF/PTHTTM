"""Đánh giá chất lượng truy xuất (câu hỏi vấn đáp 27, 50): so sánh keyword (BM25), vector, chỉ KG và lai.

Mỗi câu trong eval/retrieval_questions.jsonl gắn các trang đúng (khớp theo đoạn URL). Chỉ số:
- Recall@5: tỉ lệ câu hỏi có ít nhất một bằng chứng từ trang đúng trong 5 bằng chứng đầu;
- MRR: trung bình 1 / hạng của bằng chứng đúng đầu tiên (0 nếu không có trong top 8);
- Có nguồn: tỉ lệ bằng chứng có URL (ghi nguồn được);
- ms: thời gian truy xuất trung bình.
Bước "hiểu câu hỏi" dùng luật (không LLM) để so sánh công bằng giữa các cách; cấu hình hybrid_llm bật thêm LLM.

    python -m eval.retrieval
"""

from __future__ import annotations

import json
import time

import pandas as pd

from config import EVAL_DIR
from retrieval import hybrid

QUESTIONS = EVAL_DIR / "retrieval_questions.jsonl"
RESULTS = EVAL_DIR / "results"
MODES = {"keyword": ("keyword", False), "vector": ("vector", False), "graph": ("graph", False),
         "hybrid": ("hybrid", False), "hybrid_llm": ("hybrid", True)}
LABELS = {"keyword": "Từ khóa (BM25)", "vector": "Vector (bge-m3)", "graph": "Chỉ Knowledge Graph",
          "hybrid": "Lai KG + vector + BM25", "hybrid_llm": "Lai + LLM hiểu câu hỏi"}


def load_questions() -> list[dict]:
    return [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]


def first_hit(evidence: list[dict], gold: list[str]) -> int | None:
    for rank, e in enumerate(evidence, start=1):
        if e.get("url") and any(g in e["url"] for g in gold):
            return rank
    return None


def run_mode(name: str, questions: list[dict], llm=None) -> list[dict]:
    mode, use_llm = MODES[name]
    rows = []
    for q in questions:
        start = time.perf_counter()
        result = hybrid.retrieve(q["question"], mode=mode, llm=llm if use_llm else None, top_k=8)
        ms = (time.perf_counter() - start) * 1000
        evidence = result["evidence"]
        rank = first_hit(evidence, q["gold"])
        rows.append({"config": name, "id": q["id"], "question": q["question"], "rank": rank,
                     "hit@5": rank is not None and rank <= 5, "rr": 1 / rank if rank else 0.0,
                     "n_evidence": len(evidence), "with_source": sum(bool(e.get("url")) for e in evidence),
                     "ms": round(ms, 1), "top_urls": [e.get("url") for e in evidence[:5]]})
    return rows


def summarize(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out = df.groupby("config").agg(**{"Recall@5": ("hit@5", "mean"), "MRR": ("rr", "mean"),
                                      "bằng chứng TB": ("n_evidence", "mean"), "ms TB": ("ms", "mean")})
    out["có nguồn"] = df.groupby("config").apply(lambda g: g["with_source"].sum() / max(g["n_evidence"].sum(), 1))
    out = out.reindex([m for m in MODES if m in out.index])
    out.insert(0, "cách truy xuất", [LABELS[i] for i in out.index])
    return out.round(3)


def main(modes: list[str] | None = None) -> pd.DataFrame:
    from agents.base import default_llm

    questions = load_questions()
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in modes or list(MODES):
        rows += run_mode(name, questions, default_llm())
        print(f"{name}: xong", flush=True)
    pd.DataFrame(rows).to_json(RESULTS / "retrieval.jsonl", orient="records", lines=True, force_ascii=False)
    summary = summarize(rows)
    summary.to_csv(RESULTS / "retrieval_summary.csv")
    print(summary.to_string())
    return summary


if __name__ == "__main__":
    main()
