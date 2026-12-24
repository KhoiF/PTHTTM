"""Treatment Info Agent: kết luận theo ngưỡng xét nghiệm, thuốc từ KG có nguồn và không có liều."""

from agents import treatment_agent
from agents.treatment_agent import TreatmentInfoAgent, decide


def flag(rule_id):
    return {"rule_id": rule_id, "message": f"cờ {rule_id}"}


def test_verdict_follows_lab_thresholds_not_model():
    assert decide([flag("R01")], {"prediction": 0})[0] == "diabetes"          # xét nghiệm đạt ngưỡng, mô hình báo thấp
    assert decide([flag("R03")], None)[0] == "diabetes"
    assert decide([flag("R04"), flag("R02")], {"prediction": 0})[0] == "possible_diabetes"
    assert decide([flag("R02")], {"prediction": 0})[0] == "prediabetes"
    assert decide([], {"prediction": 1})[0] == "high_risk"                     # chỉ mô hình: không kết luận mắc bệnh
    assert decide([flag("R05")], {"prediction": 0})[0] == "low"


def test_drugs_come_with_sources_and_low_risk_gets_none(monkeypatch):
    calls = []

    def fake(level):
        calls.append(level)
        return ([{"name": "Metformin", "classes": ["Biguanide"], "url": "u", "quote": "Metformin", "disease": "ĐTĐ"}], [])
    monkeypatch.setattr(treatment_agent, "treatment_options", fake)
    m = TreatmentInfoAgent().run("t", flags=[flag("R01")], prediction={"prediction": 1})
    assert m.payload["drugs"][0]["name"] == "Metformin" and m.evidence[0].url == "u" and m.evidence[0].triple[1] == "TREATED_BY"
    m = TreatmentInfoAgent().run("t", flags=[], prediction={"prediction": 0})
    assert m.payload["verdict"]["level"] == "low" and m.payload["drugs"] == [] and calls == ["diabetes"]


def test_quotes_with_dosage_are_never_used():
    assert not treatment_agent._dosage_free("Metformin 500 mg uống 2 lần mỗi ngày")
    assert treatment_agent._dosage_free("Thuốc uống: Metformin, SU, TZD")


def test_neo4j_failure_keeps_verdict(monkeypatch):
    monkeypatch.setattr(treatment_agent, "treatment_options", lambda level: (_ for _ in ()).throw(ConnectionError("down")))
    m = TreatmentInfoAgent().run("t", flags=[flag("R01")], prediction=None)
    assert m.status == "ok" and m.payload["verdict"]["level"] == "diabetes" and m.payload["kg_error"]


def test_lifestyle_is_deduplicated_and_vague_items_dropped():
    item = lambda name, n: {"name": name, "urls": [f"u{k}" for k in range(n)]}
    picked = [i["name"] for i in treatment_agent.pick_lifestyle(
        [item("Chế độ ăn", 3), item("Chế độ ăn phù hợp", 1), item("Thay đổi lối sống", 5), item("Tập thể dục thường xuyên", 2),
         item("Bỏ hút thuốc", 1)])]
    assert picked == ["Chế độ ăn", "Tập thể dục thường xuyên", "Bỏ hút thuốc"]
