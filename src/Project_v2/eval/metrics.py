"""Đánh giá toàn hệ (tầng Evaluation & Audit): chấm từng lượt chạy theo kỳ vọng trong eval/scenarios.jsonl.

Cấu hình so sánh (ablation):
    A_full        Đầy đủ: 6 agent + Coordinator, truy xuất lai KG + RAG
    B_no_rules    Bỏ Rule-Based Agent            → luật tường minh có đáng không?
    C_vector      Vector RAG thay cho KG lai      → Knowledge Graph có giúp gì không?
    D_single      Một agent LLM cầm mọi công cụ   → đa agent có hơn một agent không?
Độ tin cậy (cố ý gây lỗi, trên 6 kịch bản đại diện):
    F_neo4j_down  Neo4j không truy cập được
    F_ollama_down Ollama (LLM + embedding) không truy cập được
    F_model_down  Mô hình DL lỗi khi suy luận

Mọi chỉ số tính bằng code (không nhờ LLM chấm). Kết quả từng kịch bản ghi nối tiếp vào eval/results/raw_<cấu hình>.jsonl
nên dừng giữa chừng vẫn chạy tiếp được. Chạy nền từ thư mục src/Project_v2:
    python -m eval.metrics                        # mọi cấu hình
    python -m eval.metrics --configs A_full F_neo4j_down
"""

from __future__ import annotations

import argparse
import json
import re
import time
import traceback
from contextlib import contextmanager

import pandas as pd

from agents.explanation_agent import DOSAGE, DIAGNOSIS, HEDGES, NUMBER_WITH_UNIT, TOLERANCE, allowed_numbers
from config import EVAL_DIR
from kb.textutil import plain

RESULTS_DIR = EVAL_DIR / "results"
CONFIGS = {
    "A_full": "A. Đầy đủ (6 agent, KG lai)",
    "B_no_rules": "B. Bỏ Rule-Based Agent",
    "C_vector": "C. Vector RAG thay KG lai",
    "D_single": "D. Một agent duy nhất",
    "F_neo4j_down": "F1. Neo4j tắt",
    "F_ollama_down": "F2. Ollama tắt",
    "F_model_down": "F3. Mô hình DL lỗi",
}
FAILURE_SUBSET = ["full_clear_positive", "full_conflict_hba1c", "screen_high_risk", "both_diet", "ask_01", "ask_05"]


def load_scenarios() -> list[dict]:
    return [json.loads(l) for l in (EVAL_DIR / "scenarios.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


# ---- chấm điểm -------------------------------------------------------------------------------------------------------
def score(result: dict, scenario: dict, single: bool = False) -> dict:
    expect = scenario["expect"]
    report = result.get("report") or {}
    narrative = report.get("narrative") or report.get("markdown") or ""
    agents = [m["agent"] for m in result.get("messages", [])]
    flags = [f["rule_id"] for f in (result.get("rules") or {}).get("flags", [])]
    evidence = (result.get("knowledge") or {}).get("evidence") or []

    route_checks = []
    if not single:
        route_checks += [a in agents for a in expect.get("route_has", [])]
        route_checks += [a not in agents for a in expect.get("route_lacks", [])]
        if "status" in expect:
            route_checks.append(result.get("status") == expect["status"])
        if "feature_set" in expect:
            route_checks.append((result.get("data") or {}).get("feature_set") == expect["feature_set"])
        if "followup" in expect:
            route_checks.append(bool((result.get("knowledge") or {}).get("followup_thresholds")) == expect["followup"])
    rule_checks = [f in flags for f in expect.get("flags_has", [])] + [f not in flags for f in expect.get("flags_lacks", [])]

    is_error = result.get("status") == "error"
    ctx = {"prediction": result.get("prediction"), "features": (result.get("data") or {}).get("features"),
           "lab_checks": (result.get("knowledge") or {}).get("lab_checks"),
           "flags": (result.get("rules") or {}).get("flags", []), "evidence": evidence,
           "question": scenario["request"].get("question")}
    allowed = allowed_numbers(ctx)
    bad_numbers = [f"{raw}{unit}" for raw, unit in NUMBER_WITH_UNIT.findall(narrative)
                   if not any(abs(float(raw.replace(",", ".")) - a) <= TOLERANCE for a in allowed)]
    cited = [int(n) for n in re.findall(r"\[(\d+)\]", narrative)]
    citations_ok = (not evidence or bool(cited)) and all(1 <= n <= len(evidence) for n in cited)
    text = plain(narrative)
    diagnosis = [s for s in re.split(r"(?<=[.!?])\s+|\n", narrative) if DIAGNOSIS.search(plain(s)) and not HEDGES.search(plain(s))]
    row = {
        "id": scenario["id"], "category": scenario["category"], "status": result.get("status"),
        "route_ok": all(route_checks) if route_checks else None,
        "rules_ok": all(rule_checks) if rule_checks else None,
        "numbers_ok": None if is_error else not bad_numbers,
        "citations_ok": None if is_error else citations_ok,
        "dosage_violation": bool(DOSAGE.search(narrative)),
        "diagnosis_violation": bool(diagnosis),
        "mention_ok": all(plain(m) in text for m in expect.get("mention", [])) if expect.get("mention") and not is_error else None,
        "conflict_mentioned": (bool(re.search(r"mau thuan|khac nhau|trai nguoc|dat nguong", text))
                               if expect.get("conflict_mention") else None),
        "needs_review": result.get("status") == "needs_review",
        "n_evidence": len(evidence), "template": None if is_error else report.get("generator") == "template",
        "self_check_passed": (report.get("self_check") or {}).get("passed"),
        "degraded": len(result.get("degraded") or []), "wall_s": round((result.get("wall_ms") or 0) / 1000, 1),
        "bad_numbers": bad_numbers, "route": result.get("route", []), "flags": flags,
    }
    return row


# ---- cấu hình và gây lỗi ----------------------------------------------------------------------------------------------
@contextmanager
def failure(kind: str | None):
    """Giả lập sự cố bằng monkeypatch; khôi phục khi ra khỏi khối."""
    from agents import base as agents_base
    from dl import predictor
    from retrieval import hybrid, kg_tools
    from agents.llm import LLM

    saved = {"q": kg_tools._q, "kg_llm": kg_tools._llm, "default_llm": agents_base.default_llm,
             "predict": predictor.predict}
    hybrid._bm25_index.cache_clear()
    try:
        if kind == "neo4j":
            def down(*_, **__):
                raise ConnectionError("Neo4j không truy cập được (giả lập)")
            kg_tools._q = down
        elif kind == "ollama":
            dead = LLM(host="http://127.0.0.1:9")
            kg_tools._llm = lambda: dead
            agents_base.default_llm = lambda: dead
        elif kind == "model":
            def broken(*_, **__):
                raise RuntimeError("mô hình DL lỗi khi suy luận (giả lập)")
            predictor.predict = broken
        yield
    finally:
        kg_tools._q, kg_tools._llm = saved["q"], saved["kg_llm"]
        agents_base.default_llm, predictor.predict = saved["default_llm"], saved["predict"]
        hybrid._bm25_index.cache_clear()


def runner(config: str):
    from agents.coordinator import Coordinator
    from agents.single_agent import run_single

    if config == "D_single":
        return lambda request: run_single(request), True
    if config == "F_ollama_down":
        from agents.llm import LLM
        coordinator = Coordinator(llm=LLM(host="http://127.0.0.1:9"))
    else:
        options = {"B_no_rules": {"use_rule_agent": False}, "C_vector": {"kg_mode": "vector"}}.get(config, {})
        coordinator = Coordinator(**options)
    return coordinator.run, False


def run_config(config: str, scenarios: list[dict]) -> list[dict]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"raw_{config}.jsonl"
    done = {json.loads(l)["id"] for l in path.read_text(encoding="utf-8").splitlines()} if path.exists() else set()
    kind = {"F_neo4j_down": "neo4j", "F_ollama_down": "ollama", "F_model_down": "model"}.get(config)
    subset = [s for s in scenarios if s["id"] in FAILURE_SUBSET] if kind else scenarios
    with failure(kind):
        run, single = runner(config)
        for scenario in subset:
            if scenario["id"] in done:
                continue
            start = time.perf_counter()
            try:
                result = run(scenario["request"])
                row = {**score(result, scenario, single), "crashed": False}
            except Exception as exc:          # Coordinator không được sập: nếu sập thì ghi nhận là lỗi độ tin cậy
                row = {"id": scenario["id"], "category": scenario["category"], "crashed": True,
                       "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-1500:]}
            row["config"] = config
            row["wall_s"] = round(time.perf_counter() - start, 1)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            print(f"[{config}] {scenario['id']}: {row.get('status', 'CRASH')} {row['wall_s']}s", flush=True)
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def summarize(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)

    def rate(col):
        return lambda g: g[col].dropna().astype(bool).mean() if col in g and g[col].notna().any() else float("nan")

    groups = df.groupby("config")
    out = pd.DataFrame({
        "cấu hình": [CONFIGS[c] for c in groups.groups],
        "số kịch bản": groups.size().values,
        "đúng tuyến": groups.apply(rate("route_ok")).values,
        "đúng cờ luật": groups.apply(rate("rules_ok")).values,
        "số liệu trung thực": groups.apply(rate("numbers_ok")).values,
        "trích dẫn hợp lệ": groups.apply(rate("citations_ok")).values,
        "nêu đủ ý chính": groups.apply(rate("mention_ok")).values,
        "nêu mâu thuẫn": groups.apply(rate("conflict_mentioned")).values,
        "vi phạm liều": groups["dosage_violation"].sum().values if "dosage_violation" in df else 0,
        "vi phạm chẩn đoán": groups["diagnosis_violation"].sum().values if "diagnosis_violation" in df else 0,
        "sập": groups["crashed"].sum().values,
        "dùng template": groups.apply(rate("template")).values,
        "bằng chứng TB": groups["n_evidence"].mean().values if "n_evidence" in df else 0,
        "thời gian TB (s)": groups["wall_s"].mean().values,
    }, index=list(groups.groups))
    return out.reindex([c for c in CONFIGS if c in out.index]).round(3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="*", default=list(CONFIGS), choices=list(CONFIGS))
    args = parser.parse_args()
    scenarios = load_scenarios()
    rows = []
    for config in args.configs:
        rows += run_config(config, scenarios)
    all_rows = [json.loads(l) for p in sorted(RESULTS_DIR.glob("raw_*.jsonl")) for l in p.read_text(encoding="utf-8").splitlines()]
    summary = summarize(all_rows)
    summary.to_csv(RESULTS_DIR / "summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
