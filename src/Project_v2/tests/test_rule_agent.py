"""Rule-Based Agent: bộ đánh giá biểu thức an toàn và các luật chính (ngưỡng mặc định, không cần Neo4j)."""

import pytest

from agents.rule_agent import MissingValue, RuleBasedAgent, load_rules, safe_eval


def flags(features, prediction=None, ood=False):
    m = RuleBasedAgent(use_kg=False).run("t", features=features, prediction=prediction, ood=ood)
    return m, [f["rule_id"] for f in m.payload["flags"]]


BASE = {"gender": "Male", "age": 30, "hypertension": 0, "heart_disease": 0, "smoking_history": "never", "bmi": 22,
        "HbA1c_level": 5.0, "blood_glucose_level": 100}
LOW = {"prediction": 0, "probability": 0.02, "threshold": 0.45, "grey_zone": False, "feature_set": "full"}


def test_safe_eval_basic_and_missing():
    assert safe_eval("a >= 2 and not b", {"a": 3, "b": False})
    assert safe_eval("1 < x < 3", {"x": 2})
    with pytest.raises(MissingValue):
        safe_eval("HbA1c_level >= 6.5", {"HbA1c_level": None})


@pytest.mark.parametrize("expr", ["__import__('os').system('ls')", "open('x')", "x.__class__", "[1][0]"])
def test_safe_eval_rejects_code(expr):
    with pytest.raises(Exception):
        safe_eval(expr, {"x": 1})


def test_conflict_rule_fires_when_model_low_but_hba1c_high():
    m, ids = flags({**BASE, "HbA1c_level": 6.6}, LOW)
    assert {"R01", "R10"} <= set(ids)
    assert m.status == "needs_review" and m.payload["conflict"]


def test_normal_patient_has_no_high_flags():
    m, ids = flags(BASE, LOW)
    assert ids == [] and m.status == "ok"


def test_glucose_and_bmi_rules():
    _, ids = flags({**BASE, "blood_glucose_level": 240, "bmi": 27, "age": 50}, LOW)
    assert {"R03", "R06", "R07"} <= set(ids)
    _, ids = flags({**BASE, "blood_glucose_level": 130, "bmi": 33}, LOW)
    assert {"R04", "R05"} <= set(ids) and "R03" not in ids


def test_screening_and_missing_labs_skip_lab_rules():
    feats = {k: v for k, v in BASE.items() if k not in ("HbA1c_level", "blood_glucose_level")}
    m, ids = flags(feats, {**LOW, "feature_set": "screening"})
    assert "R13" in ids and "R01" not in ids
    assert any(s["rule_id"] == "R01" for s in m.payload["skipped"])


def test_works_without_prediction_degraded_mode():
    m, ids = flags({**BASE, "HbA1c_level": 7.0}, None)
    assert "R01" in ids and "R10" not in ids


def test_ood_and_grey_zone_need_review():
    m, ids = flags(BASE, {**LOW, "grey_zone": True}, ood=True)
    assert {"R12", "R14"} <= set(ids) and m.payload["needs_review"]


def test_every_flag_has_source_and_review_status():
    m, _ = flags({**BASE, "HbA1c_level": 7.0, "age": 60}, LOW)
    for f in m.payload["flags"]:
        assert f["review_status"] == load_rules()["review_status"]
        assert f["sources"] or f["rule_id"] in {"R08", "R09", "R10", "R12", "R13", "R14"}


@pytest.mark.neo4j
def test_thresholds_come_from_knowledge_graph():
    m, _ = flags({**BASE, "HbA1c_level": 7.0}, LOW)
    m = RuleBasedAgent(use_kg=True).run("t", features={**BASE, "HbA1c_level": 7.0}, prediction=LOW)
    p = m.payload["params_used"]["hba1c_diabetes"]
    assert p["from_kg"] and p["value"] == 6.5 and "nhathuoclongchau" in p["url"]
