"""Coordinator Agent: điều phối các agent chuyên biệt bằng đồ thị LangGraph và tổng hợp kết quả.

Luồng chính đúng thuật toán 12 bước của tài liệu kiến trúc §5.3:
 1 nhận request → 2 sinh request_id → 3 gọi Data Agent → 4 kiểm tra → 5 không hợp lệ: trả lỗi kiểm tra
 → 6 DL Agent → 7 Rule Agent → 8 KG/RAG Agent → 9 gom output → 10 Explanation Agent → 11 Monitoring ghi trace → 12 trả kết quả.
Mở rộng: sau KG/RAG Agent, Treatment Info Agent đưa ra kết luận theo ngưỡng xét nghiệm và thuốc thường dùng (có nguồn,
không liều) để Explanation Agent ghi vào báo cáo ngắn.

Các nhánh điều kiện (Coordinator quyết định theo output của agent, không phải pipeline cố định):
- request chỉ có câu hỏi → bỏ qua Data/DL/Rule, đi thẳng KG/RAG → Explanation;
- Data Agent báo lỗi → dừng, trả lỗi kiểm tra (vẫn ghi trace);
- DL Agent lỗi → chạy tiếp ở chế độ suy giảm (luật + bằng chứng, báo cáo ghi rõ thiếu dự đoán);
- Rule Agent phát hiện MÂU THUẪN (R10) → yêu cầu KG/RAG Agent tìm thêm bằng chứng về ngưỡng chẩn đoán (cạnh quay lui
  kg → kg với focus="thresholds"), báo cáo gắn needs_review;
- KG/RAG Agent tự lặp khi chưa đủ bằng chứng; Explanation Agent tự viết lại khi tự kiểm không đạt (bên trong agent).

Hàm tổng hợp F(y_DL, y_rule, y_KG, y_monitor) = y_system giữ TÁCH BIỆT dự đoán của mô hình, kết quả luật và bằng chứng.
"""

from __future__ import annotations

import operator
import queue
import threading
import time
from typing import Annotated, Any, Iterator, TypedDict

from langgraph.graph import END, START, StateGraph

from agents.data_agent import PatientDataAgent
from agents.dl_agent import DLPredictionAgent
from agents.explanation_agent import ExplanationAgent
from agents.kg_agent import KGRAGAgent
from agents.messages import AgentMessage, UserRequest, new_request_id
from agents.monitoring_agent import MonitoringAgent
from agents.rule_agent import RuleBasedAgent
from agents.treatment_agent import TreatmentInfoAgent


class State(TypedDict, total=False):
    request_id: str
    kind: str                                   # assess | ask | both
    question: str | None
    patient: dict | None
    messages: Annotated[list[AgentMessage], operator.add]
    route: Annotated[list[str], operator.add]
    degraded: Annotated[list[str], operator.add]
    data: dict
    prediction: dict | None
    rules: dict | None
    evidence: list[dict]
    lab_checks: list[dict]
    kg_followup_done: bool
    treatment: dict | None
    report: dict
    final_status: str
    result: dict


# [LUỒNG 2 → 11] Đẩy sự kiện ra giao diện (chỉ khi chạy bằng stream()).
def _emit(config, event: dict) -> None:
    emit = (config or {}).get("configurable", {}).get("emit")
    if emit is not None:
        emit(event)


class Coordinator:
    """Điều phối. Tham số dùng cho thí nghiệm ablation: use_rule_agent=False (bỏ Rule Agent), kg_mode="vector"
    (thay KG bằng vector RAG), use_llm=False (không LLM: luật dự phòng + template)."""

    name = "CoordinatorAgent"
    version = "2.0"

    def __init__(self, *, use_rule_agent: bool = True, kg_mode: str = "hybrid", use_llm: bool = True,
                 explain_shap: bool = True, llm=None, trace_path=None):
        self.use_rule_agent, self.explain_shap = use_rule_agent, explain_shap
        self.data_agent = PatientDataAgent()
        self.dl_agent = DLPredictionAgent()
        self.rule_agent = RuleBasedAgent(use_kg=kg_mode in {"graph", "hybrid"})
        self.kg_agent = KGRAGAgent(mode=kg_mode, llm=llm, use_llm=use_llm)
        self.treatment_agent = TreatmentInfoAgent()
        self.explanation_agent = ExplanationAgent(llm=llm, use_llm=use_llm)
        self.monitoring_agent = MonitoringAgent(path=trace_path)
        self.graph = self._build()

    # ---- các node ----------------------------------------------------------------------------------------------------
    # [LUỒNG 3] Bước đầu của đồ thị: phân loại yêu cầu assess (chỉ hồ sơ) / ask (chỉ câu hỏi) / both (cả hai).
    def _receive(self, state: State, config=None) -> dict:
        has_patient = bool(state.get("patient"))
        has_question = bool((state.get("question") or "").strip())
        kind = "both" if has_patient and has_question else "assess" if has_patient else "ask"
        _emit(config, {"type": "route", "step": "receive", "kind": kind, "request_id": state["request_id"]})
        return {"kind": kind, "route": [f"Coordinator: nhận yêu cầu ({kind})"]}

    # [LUỒNG 4] Gọi Patient Data Agent: kiểm tra và chuẩn hóa hồ sơ, chọn bộ đặc trưng full / screening.
    def _data(self, state: State, config=None) -> dict:
        msg = self.data_agent.run(state["request_id"], patient=state["patient"])
        _emit(config, {"type": "agent", "message": msg})
        return {"messages": [msg], "data": msg.payload,
                "route": [f"PatientDataAgent: hợp lệ ({msg.payload.get('feature_set')})" if msg.ok
                          else "PatientDataAgent: không hợp lệ"]}

    # [LUỒNG 5] Dữ liệu sai: dừng luồng, dựng báo cáo liệt kê lỗi, đi thẳng tới Monitoring (LUỒNG 10).
    def _reject(self, state: State, config=None) -> dict:
        issues = [i for i in state["data"].get("issues", []) if i["level"] == "error"]
        report = {"markdown": "### Dữ liệu không hợp lệ\n\n" + "\n".join(f"- {i['message']}" for i in issues)
                  + "\n\nVui lòng sửa các trường trên rồi gửi lại.", "sections": {}, "generator": "template"}
        return {"report": report, "final_status": "error", "route": ["Coordinator: dừng, trả lỗi kiểm tra dữ liệu"]}

    # [LUỒNG 6] Gọi DL Prediction Agent: xác suất, SHAP, what-if. Nếu lỗi: ghi 'chế độ suy giảm' và VẪN đi tiếp.
    def _dl(self, state: State, config=None) -> dict:
        data = state["data"]
        msg = self.dl_agent.run(state["request_id"], features=data["features"], feature_set=data["feature_set"],
                                explain=self.explain_shap)
        _emit(config, {"type": "agent", "message": msg})
        update = {"messages": [msg], "prediction": msg.payload if msg.ok else None}
        if msg.ok:
            update["route"] = [f"DLPredictionAgent: xác suất {msg.payload['probability']:.3f}"]
        else:
            update["route"] = ["DLPredictionAgent: LỖI → chạy tiếp ở chế độ suy giảm"]
            update["degraded"] = [f"DL Prediction Agent lỗi ({msg.error}); báo cáo không có dự đoán của mô hình."]
        return update

    # [LUỒNG 7] Gọi Rule-Based Agent: áp luật lên đặc trưng + dự đoán, sinh cờ cảnh báo (có thể có cờ mâu thuẫn R10).
    def _rules(self, state: State, config=None) -> dict:
        data = state["data"]
        msg = self.rule_agent.run(state["request_id"], features=data["features"], prediction=state.get("prediction"),
                                  ood=bool(data.get("out_of_distribution")))
        _emit(config, {"type": "agent", "message": msg})
        update = {"messages": [msg], "rules": msg.payload if msg.ok else None}
        flags = msg.payload.get("flags", []) if msg.ok else []
        update["route"] = [f"RuleBasedAgent: {len(flags)} cờ" + (", MÂU THUẪN" if msg.payload.get("conflict") else "")
                           if msg.ok else "RuleBasedAgent: LỖI"]
        if not msg.ok:
            update["degraded"] = [f"Rule-Based Agent lỗi ({msg.error}); báo cáo không có cờ cảnh báo."]
        return update

    # [LUỒNG 8] Gọi KG/RAG Agent lấy bằng chứng từ Knowledge Graph + đoạn văn nguồn (Long Châu, Vinmec, Bộ Y tế).
    # [LUỒNG 8b] Lần gọi thứ hai (chỉ khi Rule Agent báo mâu thuẫn R10): Coordinator yêu cầu tra thêm ngưỡng chẩn đoán.
    def _kg(self, state: State, config=None) -> dict:
        followup = bool(state.get("rules") and state["rules"].get("conflict") and state.get("evidence") is not None
                        and not state.get("kg_followup_done"))
        data = state.get("data") or {}
        if followup:
            msg = self.kg_agent.run(state["request_id"], focus="thresholds")
        else:
            msg = self.kg_agent.run(state["request_id"], question=state.get("question"), features=data.get("features"),
                                    prediction=state.get("prediction"), flags=(state.get("rules") or {}).get("flags"))
        _emit(config, {"type": "agent", "message": msg})
        new = [e.model_dump() for e in msg.evidence] if msg.ok else []
        evidence = _renumber((state.get("evidence") or []) + new)
        update = {"messages": [msg], "evidence": evidence,
                  "route": [f"KGRAGAgent{' (focus=ngưỡng, theo yêu cầu Coordinator)' if followup else ''}: "
                            f"{len(new)} bằng chứng" if msg.ok else "KGRAGAgent: LỖI → báo cáo không có bằng chứng"]}
        if followup:
            update["kg_followup_done"] = True
        else:
            update["lab_checks"] = msg.payload.get("lab_checks", []) if msg.ok else []
        if not msg.ok:
            update["degraded"] = [f"KG/RAG Agent lỗi ({msg.error}); báo cáo không có bằng chứng từ tài liệu."]
        elif msg.payload.get("retrieval_errors"):
            update["degraded"] = ["Truy xuất chạy ở chế độ suy giảm (" + "; ".join(msg.payload["retrieval_errors"])[:200] + ")."]
        return update

    # [LUỒNG 8c] Gọi Treatment Info Agent: kết luận theo ngưỡng xét nghiệm + thuốc / biện pháp thường dùng từ KG.
    # Bằng chứng của các thuốc được gộp vào danh sách chung để báo cáo trích dẫn [n].
    def _treatment(self, state: State, config=None) -> dict:
        msg = self.treatment_agent.run(state["request_id"], flags=(state.get("rules") or {}).get("flags", []),
                                       prediction=state.get("prediction"))
        _emit(config, {"type": "agent", "message": msg})
        if not msg.ok:
            return {"messages": [msg], "treatment": None, "route": ["TreatmentInfoAgent: LỖI"],
                    "degraded": [f"Treatment Info Agent lỗi ({msg.error}); báo cáo không có phần thuốc."]}
        evidence = _renumber((state.get("evidence") or []) + [e.model_dump() for e in msg.evidence])
        p = msg.payload
        update = {"messages": [msg], "treatment": p, "evidence": evidence,
                  "route": [f"TreatmentInfoAgent: {p['verdict']['level']}, {len(p['drugs'])} thuốc"]}
        if p.get("kg_error"):
            update["degraded"] = [f"Không tra được thuốc trong Knowledge Graph ({p['kg_error'][:100]})."]
        return update

    # [LUỒNG 9] Gọi Explanation Agent viết báo cáo; quyết định trạng thái cuối ok / needs_review.
    def _explain(self, state: State, config=None) -> dict:
        rules = state.get("rules") or {}
        data = state.get("data") or {}
        needs_review = bool(rules.get("needs_review") or state.get("degraded"))
        on_text = (lambda text: _emit(config, {"type": "draft", "text": text}))
        msg = self.explanation_agent.run(
            state["request_id"], question=state.get("question"), features=data.get("features"),
            prediction=state.get("prediction"), flags=rules.get("flags", []), needs_review=needs_review,
            evidence=state.get("evidence") or [], lab_checks=state.get("lab_checks") or [],
            data_issues=data.get("issues", []), degraded=state.get("degraded") or [], treatment=state.get("treatment"),
            rule_params=rules.get("params_used"), on_text=on_text)
        _emit(config, {"type": "agent", "message": msg})
        report = msg.payload if msg.ok else {"markdown": "Explanation Agent lỗi: " + (msg.error or ""), "sections": {}}
        degraded = []
        if (report.get("self_check") or {}).get("llm_error"):
            degraded = [f"LLM không khả dụng ({report['self_check']['llm_error'][:120]}); phần diễn giải dùng template."]
            needs_review = True
        return {"messages": [msg], "report": report, "degraded": degraded,
                "final_status": "needs_review" if needs_review else ("ok" if msg.ok else "error"),
                "route": [f"ExplanationAgent: báo cáo ({report.get('generator', '-')}, tự kiểm "
                          f"{'đạt' if report.get('self_check', {}).get('passed') else 'chưa đạt'})"]}

    # [LUỒNG 10] Gọi Monitoring Agent ghi trace, rồi gộp mọi thứ bằng aggregate() thành kết quả trả về (LUỒNG 11).
    def _monitor(self, state: State, config=None) -> dict:
        route = state.get("route", []) + ["MonitoringAgent: ghi trace"]
        report = state.get("report") or {}
        extra = {"n_evidence": len(state.get("evidence") or []), "template_fallback": report.get("generator") == "template",
                 "kg_followup": bool(state.get("kg_followup_done")),
                 "flags": [f["rule_id"] for f in (state.get("rules") or {}).get("flags", [])],
                 "probability": (state.get("prediction") or {}).get("probability"), "question": state.get("question")}
        msg = self.monitoring_agent.run(state["request_id"], messages=state.get("messages", []), route=route,
                                        final_status=state.get("final_status", "ok"), kind=state.get("kind", "-"),
                                        extra=extra)
        _emit(config, {"type": "agent", "message": msg})
        result = aggregate({**state, "messages": state.get("messages", []) + [msg], "route": route})
        return {"messages": [msg], "route": ["MonitoringAgent: ghi trace"], "result": result}

    # ---- định tuyến ----------------------------------------------------------------------------------------------------
    # [QUYẾT ĐỊNH sau LUỒNG 3] Chỉ có câu hỏi → nhảy thẳng tới KG/RAG (LUỒNG 8); có hồ sơ → Data Agent (LUỒNG 4).
    @staticmethod
    def _after_receive(state: State) -> str:
        return "ask" if state["kind"] == "ask" else "data"

    # [QUYẾT ĐỊNH sau LUỒNG 4] Hồ sơ hợp lệ → DL (LUỒNG 6); không hợp lệ → reject (LUỒNG 5).
    @staticmethod
    def _after_data(state: State) -> str:
        return "valid" if state["data"].get("valid") else "invalid"

    # [QUYẾT ĐỊNH sau LUỒNG 6] Bình thường → Rule Agent (LUỒNG 7); cấu hình đánh giá 'bỏ Rule Agent' → thẳng KG.
    def _after_dl(self, state: State) -> str:
        return "rules" if self.use_rule_agent else "kg"

    # [QUYẾT ĐỊNH sau LUỒNG 8] Có mâu thuẫn R10 và chưa tra thêm → QUAY LẠI KG (cạnh kg → kg, LUỒNG 8b);
    # có hồ sơ → Treatment Info (LUỒNG 8c); chỉ có câu hỏi → Explanation (LUỒNG 9). Hệ không phải pipeline cố định.
    @staticmethod
    def _after_kg(state: State) -> str:
        rules = state.get("rules") or {}
        if rules.get("conflict") and not state.get("kg_followup_done"):
            return "more_thresholds"
        return "treatment" if state.get("kind") != "ask" else "explain"

    # [LUỒNG 2] Dựng đồ thị LangGraph: mỗi node là một bước ở trên, cạnh có điều kiện là các hàm _after_* (quyết định).
    def _build(self):
        g = StateGraph(State)
        for name, fn in (("receive", self._receive), ("data", self._data), ("reject", self._reject), ("dl", self._dl),
                         ("rules", self._rules), ("kg", self._kg), ("treatment", self._treatment), ("explain", self._explain),
                         ("monitor", self._monitor)):
            g.add_node(name, fn)
        g.add_edge(START, "receive")
        g.add_conditional_edges("receive", self._after_receive, {"ask": "kg", "data": "data"})
        g.add_conditional_edges("data", self._after_data, {"valid": "dl", "invalid": "reject"})
        g.add_edge("reject", "monitor")
        g.add_conditional_edges("dl", self._after_dl, {"rules": "rules", "kg": "kg"})
        g.add_edge("rules", "kg")
        g.add_conditional_edges("kg", self._after_kg, {"more_thresholds": "kg", "treatment": "treatment",
                                                       "explain": "explain"})
        g.add_edge("treatment", "explain")
        g.add_edge("explain", "monitor")
        g.add_edge("monitor", END)
        return g.compile()

    # ---- chạy ----------------------------------------------------------------------------------------------------------
    # [LUỒNG 2] Tạo trạng thái ban đầu: sinh request_id (bước 2 của PDF §5.3), gắn hồ sơ và câu hỏi.
    def _initial(self, request: UserRequest | dict) -> State:
        request = request if isinstance(request, UserRequest) else UserRequest(**request)
        return {"request_id": request.request_id or new_request_id(), "question": request.question,
                "patient": request.patient, "messages": [], "route": [], "degraded": []}

    # [LUỒNG 2] Điểm vào của Coordinator khi gọi qua API: chạy đồ thị từ START tới END, trả state['result'].
    def run(self, request: UserRequest | dict) -> dict:
        start = time.perf_counter()
        state = self.graph.invoke(self._initial(request), {"recursion_limit": 30})
        state["result"]["wall_ms"] = round((time.perf_counter() - start) * 1000, 1)
        return state["result"]

    # [LUỒNG 2] Như run() nhưng chạy đồ thị ở luồng nền và phát sự kiện ngay khi từng agent xong (giao diện dùng).
    def stream(self, request: UserRequest | dict) -> Iterator[dict]:
        """Chạy đồ thị ở luồng nền, phát sự kiện ngay khi từng agent xong (và bản nháp của Explanation Agent)."""
        events: queue.Queue = queue.Queue()
        initial = self._initial(request)
        holder: dict[str, Any] = {}
        start = time.perf_counter()

        def worker():
            try:
                holder["state"] = self.graph.invoke(initial, {"recursion_limit": 30, "configurable": {"emit": events.put}})
            except Exception as exc:              # lỗi ngoài dự kiến của chính Coordinator
                holder["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                events.put(None)

        threading.Thread(target=worker, daemon=True).start()
        while (event := events.get()) is not None:
            yield event
        if "error" in holder:
            yield {"type": "error", "error": holder["error"]}
            return
        result = holder["state"]["result"]
        result["wall_ms"] = round((time.perf_counter() - start) * 1000, 1)
        yield {"type": "result", "result": result}

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()


# [LUỒNG 8] Gộp bằng chứng của các lần gọi KG, bỏ trùng, đánh số lại [1..n] để báo cáo trích dẫn.
def _renumber(evidence: list[dict]) -> list[dict]:
    seen, out = set(), []
    for e in evidence:
        key = (e.get("url"), (e.get("quote") or e["text"])[:100])
        if key in seen:
            continue
        seen.add(key)
        out.append({**e, "n": len(out) + 1})
    return out


# [LUỒNG 10 → 11] Hàm tổng hợp F (PDF §4.2): giữ TÁCH BIỆT dự đoán / luật / bằng chứng, kèm báo cáo và vết.
def aggregate(state: dict) -> dict:
    """F(y_DL, y_rule, y_KG, y_monitor) = y_system. Ba phần dự đoán / luật / bằng chứng được giữ tách biệt."""
    messages: list[AgentMessage] = state.get("messages", [])
    prediction = state.get("prediction")
    rules = state.get("rules") or {}
    return {
        "request_id": state["request_id"],
        "kind": state.get("kind"),
        "status": state.get("final_status", "ok"),
        "prediction": None if not prediction else {
            k: prediction.get(k) for k in ("prediction", "probability", "threshold", "grey_zone", "feature_set", "model_name", "model_label",
                                           "model_version", "shap_top", "what_if", "model")},
        "rules": {"flags": rules.get("flags", []), "needs_review": rules.get("needs_review", False),
                  "conflict": rules.get("conflict", False), "version": rules.get("rules_version"),
                  "review_status": rules.get("review_status")} if rules else None,
        "knowledge": {"evidence": state.get("evidence") or [], "lab_checks": state.get("lab_checks") or [],
                      "followup_thresholds": bool(state.get("kg_followup_done"))},
        "treatment": state.get("treatment"),
        "data": {k: (state.get("data") or {}).get(k) for k in ("features", "feature_set", "issues", "derived",
                                                               "missing_labs", "out_of_distribution")},
        "report": state.get("report") or {},
        "degraded": state.get("degraded") or [],
        "route": state.get("route", []),
        "messages": [m.model_dump() for m in messages],
        "latency_ms": round(sum(m.latency_ms for m in messages), 1),
    }
