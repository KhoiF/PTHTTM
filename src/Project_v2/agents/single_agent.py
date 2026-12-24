"""Đối chứng D (ablation): MỘT agent LLM duy nhất cầm toàn bộ công cụ (mô hình dự đoán + tra cứu KG), không phân vai,
không có luật tường minh, không tự kiểm. Dùng để trả lời câu hỏi vấn đáp 31/43: vì sao chọn đa agent thay vì một agent.

Kết quả trả về cùng dạng y_system của Coordinator để chấm điểm bằng cùng bộ chỉ số.
"""

from __future__ import annotations

import time

import config
from agents.base import default_llm
from agents.data_agent import PatientDataAgent
from agents.messages import new_request_id
from dl import predictor
from retrieval import kg_tools

SYSTEM = """Bạn là trợ lý tư vấn nguy cơ tiểu đường (một agent duy nhất, tự làm mọi việc). Đây là hệ thống hỗ trợ học tập,
không thay thế bác sĩ: không khẳng định người dùng mắc bệnh, không kê đơn, không nêu liều thuốc.
Công cụ: predict_risk (mô hình dự đoán đã huấn luyện, cần thông tin bệnh nhân), link_entities, neighbors, drug_info,
explain_feature, search_chunks (Knowledge Graph từ Long Châu, Vinmec, Bộ Y tế).
Nếu có hồ sơ bệnh nhân thì gọi predict_risk; tìm bằng chứng bằng các công cụ còn lại.
Trả lời tiếng Việt, Markdown, tối đa ~250 từ, trích dẫn [n] theo thứ tự các facts mà công cụ trả về
(fact đầu tiên của lần gọi đầu tiên là [1], đánh số liên tiếp). Khuyên gặp bác sĩ."""


def predict_risk(gender: str, age: float, bmi: float, hypertension: int, heart_disease: int,
                 smoking_history: str = "No Info", HbA1c_level: float | None = None,
                 blood_glucose_level: float | None = None) -> dict:
    """Dự đoán xác suất mắc tiểu đường bằng mô hình dự đoán đã huấn luyện từ thông tin bệnh nhân.

    Args:
        gender: "Male" hoặc "Female"
        age: Tuổi (năm)
        bmi: Chỉ số khối cơ thể
        hypertension: 1 nếu tăng huyết áp, 0 nếu không
        heart_disease: 1 nếu có bệnh tim, 0 nếu không
        smoking_history: never, former, current, ever, not current hoặc No Info
        HbA1c_level: HbA1c (%) nếu có
        blood_glucose_level: Đường huyết (mg/dL) nếu có
    """
    data = PatientDataAgent().process(patient=dict(
        gender=gender, age=age, bmi=bmi, hypertension=hypertension, heart_disease=heart_disease,
        smoking_history=smoking_history, HbA1c_level=HbA1c_level, blood_glucose_level=blood_glucose_level))[1]
    if not data["valid"]:
        return {"ok": False, "errors": [i["message"] for i in data["issues"] if i["level"] == "error"]}
    return {"ok": True, **predictor.predict(data["features"], data["feature_set"])}


def run_single(request: dict, llm=None) -> dict:
    llm = llm or default_llm()
    start = time.perf_counter()
    question = (request.get("question") or "").strip() or "Hãy đánh giá nguy cơ tiểu đường của tôi."
    patient = {k: v for k, v in (request.get("patient") or {}).items() if v not in (None, "")}
    user = question + ("\nHồ sơ: " + ", ".join(f"{k}={v}" for k, v in patient.items()) if patient else "")
    tools = [predict_risk, kg_tools.link_entities, kg_tools.neighbors, kg_tools.drug_info, kg_tools.explain_feature,
             kg_tools.search_chunks]
    run = llm.run_tools(SYSTEM, user, tools, think=config.THINK, max_steps=8)
    evidence, prediction = [], None
    for call in run.tool_calls:
        result = call["result"] if isinstance(call["result"], dict) else {}
        if call["tool"] == "predict_risk" and result.get("ok"):
            prediction = result
        for fact in result.get("facts", []):
            evidence.append({"n": len(evidence) + 1, "text": fact.get("fact"), "quote": fact.get("quote") or "",
                             "url": fact.get("source_url"), "title": fact.get("title"), "kind": fact.get("kind", "graph")})
    ms = round((time.perf_counter() - start) * 1000, 1)
    return {"request_id": request.get("request_id") or new_request_id(), "kind": "single", "status": "ok",
            "prediction": prediction, "rules": None, "knowledge": {"evidence": evidence, "lab_checks": []},
            "data": {"features": patient}, "report": {"narrative": run.text, "markdown": run.text, "generator": "llm"},
            "degraded": [], "route": ["SingleAgent: " + ", ".join(c["tool"] for c in run.tool_calls)],
            "messages": [], "latency_ms": ms, "wall_ms": ms, "llm_calls": run.usage.calls}
