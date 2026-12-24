"""KG/RAG Agent: truy xuất tri thức tiểu đường từ Knowledge Graph (Neo4j) và đoạn văn gốc (Long Châu, Vinmec, Bộ Y tế), kèm nguồn.

Đầu vào: câu hỏi tự nhiên và/hoặc hồ sơ (đặc trưng, dự đoán, cờ luật). Với hồ sơ, agent tự sinh truy vấn:
- đối chiếu HbA1c / đường huyết của bệnh nhân với các ngưỡng chẩn đoán trong KG (lab_checks);
- tra yếu tố nguy cơ ứng với các đặc trưng ảnh hưởng nhiều nhất theo SHAP (cầu nối Feature → KG);
- khi nguy cơ không thấp: tra cách phòng ngừa / kiểm soát để làm khuyến nghị.
Chưa đủ bằng chứng (< MIN_EVIDENCE) thì tự đặt lại truy vấn (đổi từ đồng nghĩa, mở rộng câu), tối đa MAX_KG_ROUNDS vòng.
`focus="thresholds"`: Coordinator yêu cầu tìm thêm bằng chứng về ngưỡng chẩn đoán khi luật phát hiện mâu thuẫn.
"""

from __future__ import annotations

import re

import config
from agents.base import BaseAgent
from agents.messages import Evidence
from kb.schema import format_threshold
from kb.textutil import plain
from retrieval import hybrid

LAB_FEATURES = {"HbA1c_level": "HbA1c", "blood_glucose_level": "Đường huyết"}
RISK_FEATURES = {"bmi", "age", "hypertension", "heart_disease", "smoking_history"}
SYNONYM_SWAPS = [("tiểu đường", "đái tháo đường"), ("đái tháo đường", "tiểu đường"), ("type", "tuýp"),
                 ("cao huyết áp", "tăng huyết áp")]
MAX_LAB_CHECKS = 6
MAX_THRESHOLD_FACTS = 4
FASTING = re.compile(r"luc doi|huyet doi|fpg")


# [LUỒNG 8 - tự lặp] Viết lại truy vấn khi chưa đủ bằng chứng (đổi từ đồng nghĩa: tiểu đường ↔ đái tháo đường).
def rewrite(query: str, round_no: int) -> str:
    """Vòng 2+: đổi từ đồng nghĩa; không đổi được thì thêm ngữ cảnh 'bệnh tiểu đường'."""
    for old, new in SYNONYM_SWAPS:
        if old in query.lower():
            return re.sub(old, new, query, flags=re.I)
    return f"{query} bệnh tiểu đường" if round_no == 2 else f"tiểu đường {query}"


# [LUỒNG 8] Đối chiếu HbA1c / đường huyết của bệnh nhân với các ngưỡng chẩn đoán trong KG (đạt / không đạt).
def lab_checks(features: dict, use_graph: bool = True) -> tuple[list[dict], list[dict]]:
    """Đối chiếu chỉ số xét nghiệm của bệnh nhân với ngưỡng trong KG. Trả về (lab_checks, facts)."""
    checks, facts = [], []
    if not use_graph:
        return checks, facts
    for feature, label in LAB_FEATURES.items():
        value = features.get(feature)
        if value is None:
            continue
        result = hybrid.feature_facts(feature, value)
        diabetes = [t for t in result["thresholds"] if re.search(r"dai thao duong|tieu duong", plain(t["condition"]))]
        chosen = [t for t in result["thresholds"] if t.get("met")] + [t for t in diabetes if not t.get("met")]
        seen = set()
        for t in chosen:
            key = (plain(t["condition"]), t["op"], t["value"], t["unit"])
            if key in seen or len([c for c in checks if c["feature"] == feature]) >= MAX_LAB_CHECKS // 2:
                continue
            seen.add(key)
            check = {"feature": feature, "label": label, "patient_value": value, "unit_patient": result["unit"], **t}
            if feature == "blood_glucose_level" and FASTING.search(plain(t["test"])):
                check["assumption"] = "chỉ áp dụng nếu đường huyết đo lúc đói (dataset không ghi thời điểm đo)"
            checks.append(check)
        wanted = {(plain(c["condition"]), plain(c["test"])) for c in checks if c["feature"] == feature}
        facts += [f for f in result["facts"]
                  if f.get("triple") and (plain(f["triple"][0]), plain(f["triple"][2])) in wanted][:MAX_THRESHOLD_FACTS // 2]
    return checks, facts


class KGRAGAgent(BaseAgent):
    name = "KGRAGAgent"
    version = "2.0"
    input_contract = "câu hỏi tự nhiên và/hoặc {features, prediction, flags}; focus tùy chọn"
    output_contract = "evidence[] đã xếp hạng (có nguồn), lab_checks, các bước truy xuất, số vòng"

    def __init__(self, mode: hybrid.Mode = "hybrid", llm=None, use_llm: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.mode, self.llm, self.use_llm = mode, llm, use_llm

    def current_version(self) -> str:
        return f"{self.name}/{self.version}+{config.KG_VERSION}+{self.mode}"

    def _llm(self):
        if not self.use_llm:
            return None
        if self.llm is None:
            from agents.base import default_llm
            self.llm = default_llm()
        return self.llm

    # [LUỒNG 8] Gọi hybrid.retrieve() (6 bước); nếu < MIN_EVIDENCE bằng chứng thì rewrite() rồi thử lại (tự lặp).
    def _retrieve(self, query: str, top_k: int, plan: hybrid.QueryPlan | None = None, rounds: list | None = None) -> list[dict]:
        """Truy xuất một truy vấn, tự lặp với truy vấn viết lại khi chưa đủ bằng chứng."""
        evidence, current = [], query
        for round_no in range(1, config.MAX_KG_ROUNDS + 2):
            result = hybrid.retrieve(current, mode=self.mode, llm=self._llm() if plan is None else None, top_k=top_k,
                                     plan=plan)
            evidence = _merge(evidence, result["evidence"])
            if rounds is not None:
                rounds.append({"query": current, "round": round_no, "n_evidence": len(result["evidence"]),
                               "steps": result["steps"]})
            if len(evidence) >= config.MIN_EVIDENCE or round_no > config.MAX_KG_ROUNDS:
                break
            current, plan = rewrite(current, round_no + 1), None
        return evidence

    # [LUỒNG 8] KG/RAG Agent: có câu hỏi → truy xuất theo câu hỏi; có hồ sơ → lab_checks() + yếu tố nguy cơ theo SHAP
    # + cách phòng ngừa nếu nguy cơ cao. [LUỒNG 8b] focus='thresholds' → chỉ tra ngưỡng chẩn đoán. Kết quả đánh số [n].
    def process(self, question: str | None = None, features: dict | None = None, prediction: dict | None = None,
                flags: list | None = None, focus: str | None = None, top_k: int = 8) -> tuple[str, dict, list[Evidence]]:
        rounds: list[dict] = []
        collected: list[dict] = []
        checks: list[dict] = []
        use_graph = self.mode in {"graph", "hybrid"}

        if focus == "thresholds":
            collected += self._retrieve("Ngưỡng chẩn đoán đái tháo đường theo chỉ số HbA1c và đường huyết", 6,
                                        hybrid.QueryPlan(intents=["diagnosis"], entities=["Đái tháo đường", "HbA1c"],
                                                         rewritten="ngưỡng chẩn đoán đái tháo đường HbA1c đường huyết"),
                                        rounds)
        if question and focus != "thresholds":
            collected += self._retrieve(question, top_k, rounds=rounds)
        if features and focus != "thresholds":
            checks, facts = lab_checks(features, use_graph)
            collected = _merge(collected, [_fact_to_dict(f) for f in facts])
            top = [s["feature"] for s in (prediction or {}).get("shap_top", []) if s["feature"] in RISK_FEATURES][:2]
            for feature in top:
                if use_graph:
                    facts = hybrid.feature_facts(feature).get("facts", [])[:2]
                    collected = _merge(collected, [_fact_to_dict(f) for f in facts])
                else:
                    label = {"bmi": "thừa cân béo phì", "age": "tuổi", "hypertension": "tăng huyết áp",
                             "heart_disease": "bệnh tim mạch", "smoking_history": "hút thuốc lá"}[feature]
                    collected += self._retrieve(f"{label} là yếu tố nguy cơ của tiểu đường", 3, rounds=rounds)
            if not checks and not use_graph:
                for feature, label in LAB_FEATURES.items():
                    if features.get(feature) is not None:
                        collected += self._retrieve(f"Chỉ số {label} bao nhiêu là tiểu đường", 3, rounds=rounds)
            if (prediction or {}).get("prediction") == 1 or any(f.get("severity") == "high" for f in flags or []):
                collected += self._retrieve("Cách phòng ngừa và kiểm soát bệnh tiểu đường tuýp 2", 3,
                                            hybrid.QueryPlan(intents=["prevention"], entities=["Đái tháo đường tuýp 2"],
                                                             rewritten="phòng ngừa kiểm soát tiểu đường tuýp 2 lối sống"),
                                            rounds)

        evidence = _dedupe(collected)[:max(top_k, 12)]
        numbered = [Evidence(n=i, text=e["text"], quote=e.get("quote") or "", url=e.get("url"), title=e.get("title"),
                             kind=e.get("kind", "graph"), node_ids=e.get("node_ids") or [], triple=e.get("triple"),
                             score=e.get("score", 0.0))
                    for i, e in enumerate(evidence, start=1)]
        for c in checks:
            c["threshold_text"] = f"{format_threshold(c['op'], c['value'], c.get('value_max'), bool(c.get('max_exclusive')))} {c['unit']}"
        enough = len(numbered) >= config.MIN_EVIDENCE
        errors = list(dict.fromkeys(e for r in rounds for e in r["steps"].get("errors", [])))
        payload = {"n_evidence": len(numbered), "enough": enough, "lab_checks": checks, "rounds": rounds,
                   "self_loops": max(0, len(rounds) - len({r["query"] for r in rounds if r["round"] == 1})),
                   "mode": self.mode, "focus": focus, "retrieval_errors": errors}
        return "ok", payload, numbered


def _fact_to_dict(fact: dict) -> dict:
    return {"text": fact["fact"], "quote": fact.get("quote") or "", "url": fact.get("source_url"),
            "title": fact.get("title"), "kind": "threshold" if "(" in fact["fact"] and fact.get("triple", [None, None])[1]
            == "DIAGNOSED_BY" else fact.get("kind", "graph"), "node_ids": fact.get("node_ids", []),
            "triple": fact.get("triple"), "score": 1.0}


def _merge(a: list[dict], b: list[dict]) -> list[dict]:
    return _dedupe(a + b)


def _dedupe(items: list[dict]) -> list[dict]:
    out, seen = [], set()
    for item in items:
        key = (item.get("url"), plain(item.get("quote") or item["text"])[:100], plain(item["text"])[:60])
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out
