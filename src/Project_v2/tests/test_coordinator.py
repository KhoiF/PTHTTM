"""Coordinator: định tuyến theo output của agent (không cần Neo4j/Ollama: KG Agent được thay bằng bản giả, LLM tắt)."""

import pytest

from agents.coordinator import Coordinator
from agents.messages import Evidence

pytestmark = pytest.mark.model


DRUG = {"name": "Metformin", "type": "Drug", "classes": [], "urls": ["https://x/drug"], "quote": "Thuốc uống: Metformin",
        "url": "https://x/drug", "disease": "Đái tháo đường tuýp 2", "title": "Trang thuốc"}


@pytest.fixture
def coordinator(tmp_path, monkeypatch):
    from agents import treatment_agent
    monkeypatch.setattr(treatment_agent, "treatment_options", lambda level: ([dict(DRUG)], []))   # không cần Neo4j
    c = Coordinator(use_llm=False, explain_shap=False, trace_path=tmp_path / "trace.jsonl")
    c.rule_agent.use_kg = False
    calls = []

    def fake_kg(question=None, features=None, prediction=None, flags=None, focus=None, top_k=8):
        calls.append(focus or ("question" if question else "patient"))
        ev = [Evidence(n=1, text=f"bằng chứng {len(calls)}", quote=f"trích {len(calls)}", url=f"https://x/{len(calls)}",
                       kind="graph")]
        return "ok", {"lab_checks": [], "rounds": [], "retrieval_errors": []}, ev

    c.kg_agent.process = fake_kg
    c.kg_calls = calls
    return c


def agents(result):
    return [m["agent"] for m in result["messages"]]


def test_assess_follows_twelve_step_order(coordinator):
    r = coordinator.run({"patient": {"gender": "Female", "age": 50, "hypertension": 0, "heart_disease": 0, "bmi": 27,
                                     "HbA1c_level": 5.5, "blood_glucose_level": 110}})
    assert agents(r) == ["PatientDataAgent", "DLPredictionAgent", "RuleBasedAgent", "KGRAGAgent", "TreatmentInfoAgent",
                         "ExplanationAgent", "MonitoringAgent"]
    assert r["request_id"].startswith("req_") and r["prediction"] and r["rules"] is not None
    assert set(r) >= {"prediction", "rules", "knowledge", "report"}           # ba phần được giữ tách biệt


def test_question_only_skips_patient_agents(coordinator):
    r = coordinator.run({"question": "Triệu chứng tiểu đường?"})
    assert agents(r) == ["KGRAGAgent", "ExplanationAgent", "MonitoringAgent"] and r["prediction"] is None


def test_invalid_data_stops_workflow(coordinator):
    r = coordinator.run({"patient": {"gender": "Male", "age": 400}})
    assert r["status"] == "error" and agents(r) == ["PatientDataAgent", "MonitoringAgent"]


def test_conflict_triggers_threshold_followup_and_review(coordinator):
    r = coordinator.run({"patient": {"gender": "Male", "age": 30, "hypertension": 0, "heart_disease": 0, "bmi": 22,
                                     "smoking_history": "never", "HbA1c_level": 6.6, "blood_glucose_level": 100}})
    if r["prediction"]["prediction"] == 1:
        pytest.skip("mô hình hiện tại báo nguy cơ cao cho hồ sơ này nên không có mâu thuẫn")
    assert "R10" in [f["rule_id"] for f in r["rules"]["flags"]]
    assert coordinator.kg_calls == ["patient", "thresholds"]                  # cạnh quay lui kg → kg
    assert agents(r).count("KGRAGAgent") == 2 and r["status"] == "needs_review"
    assert r["knowledge"]["followup_thresholds"] and len(r["knowledge"]["evidence"]) == 3      # 2 lần KG + 1 thuốc
    assert r["treatment"]["verdict"]["level"] == "diabetes"


def test_report_is_short_with_verdict_drug_and_no_limitations(coordinator):
    r = coordinator.run({"patient": {"gender": "Male", "age": 58, "hypertension": 1, "heart_disease": 0, "bmi": 33.5,
                                     "smoking_history": "former", "HbA1c_level": 7.5, "blood_glucose_level": 220}})
    sections = r["report"]["sections"]
    assert list(sections)[0] == "Kết luận" and "Giới hạn" not in sections
    assert "đang ở mức của bệnh tiểu đường" in sections["Kết luận"]
    drug_section = sections["Biện pháp và thuốc thường dùng"]
    assert "Metformin" in drug_section and "Không tự mua hay tự dùng" in drug_section and "[" not in drug_section
    assert r["report"]["generator"] == "code" and r["report"]["self_check"]["passed"]


def test_dl_failure_degrades_instead_of_crashing(coordinator, monkeypatch):
    from dl import predictor
    monkeypatch.setattr(predictor, "predict", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("hỏng")))
    r = coordinator.run({"patient": {"gender": "Male", "age": 60, "hypertension": 1, "heart_disease": 0, "bmi": 30,
                                     "HbA1c_level": 7.0, "blood_glucose_level": 150}})
    assert r["prediction"] is None and r["degraded"] and r["status"] == "needs_review"
    assert "R01" in [f["rule_id"] for f in r["rules"]["flags"]]               # luật vẫn chạy
    assert r["report"]["markdown"]


def test_trace_is_written(coordinator, tmp_path):
    from agents.monitoring_agent import load_trace
    r = coordinator.run({"question": "HbA1c là gì?"})
    record = load_trace(tmp_path / "trace.jsonl")[-1]
    assert record["request_id"] == r["request_id"] and record["agents"][0]["agent"] == "KGRAGAgent"


def test_stream_emits_agent_events_then_result(coordinator):
    events = list(coordinator.stream({"question": "Biến chứng?"}))
    assert [e["type"] for e in events][-1] == "result"
    assert [e["message"].agent for e in events if e["type"] == "agent"] == ["KGRAGAgent", "ExplanationAgent", "MonitoringAgent"]
