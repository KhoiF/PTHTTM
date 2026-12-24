"""Explanation Agent: bộ tự kiểm bắt đúng lỗi, báo cáo ngắn chỉ ghi kết quả, câu trả lời dự phòng khi không có LLM."""

from agents.explanation_agent import ExplanationAgent, self_check

EVIDENCE = [{"n": 1, "text": "Đái tháo đường được chẩn đoán bằng HbA1c (≥ 6.5 %)", "quote": "HbA1c ≥ 6,5%", "url": "u1",
             "title": "Long Châu", "kind": "threshold"},
            {"n": 2, "text": "Đái tháo đường tuýp 2 điều trị bằng Metformin", "quote": "Thuốc uống: Metformin", "url": "u2",
             "title": "Long Châu", "kind": "graph"}]
PRED = {"prediction": 0, "probability": 0.12, "threshold": 0.45, "grey_zone": False, "feature_set": "full",
        "shap_top": [], "what_if": [], "model_label": "XGBoost"}
FLAGS = [{"rule_id": "R01", "name": "HbA1c đạt ngưỡng chẩn đoán", "severity": "high", "needs_review": False,
          "message": "HbA1c 6.6% ≥ 6.5%: đạt ngưỡng chẩn đoán đái tháo đường theo tài liệu"},
         {"rule_id": "R10", "name": "Mâu thuẫn", "severity": "high", "message": "mâu thuẫn", "needs_review": True}]
TREATMENT = {"verdict": {"level": "diabetes", "text": "Đạt tiêu chuẩn chẩn đoán đái tháo đường theo ngưỡng xét nghiệm",
                         "reasons": [FLAGS[0]["message"]]},
             "drugs": [{"name": "Metformin", "classes": [], "url": "u2", "quote": "Thuốc uống: Metformin"}], "lifestyle": []}


def ctx(**kw):
    return {"question": None, "features": {"HbA1c_level": 6.6}, "prediction": PRED, "flags": [], "evidence": EVIDENCE,
            "lab_checks": [], **kw}


GOOD = "Theo mô hình, nguy cơ là 12%. HbA1c 6,6% đạt ngưỡng 6,5% [1]. Bạn nên gặp bác sĩ để xét nghiệm lại."


def test_good_narrative_passes():
    assert self_check(GOOD, ctx()) == []


def test_catches_invalid_citation_unsupported_number_dosage_diagnosis_and_no_doctor():
    issues = " | ".join(self_check("Bạn bị tiểu đường. Uống metformin 500 mg. HbA1c 9,9% [7].", ctx()))
    assert "[7]" in issues and "9,9%" in issues and "liều" in issues and "khẳng định" in issues and "bác sĩ" in issues
    assert not any("bác sĩ" in i for i in self_check("HbA1c 6,6% [1].", ctx(), require_doctor=False))


def test_conflict_must_be_mentioned():
    assert any("mâu thuẫn" in i for i in self_check(GOOD.replace("đạt ngưỡng", "là"), ctx(flags=FLAGS, conflict=True)))


def test_fasting_must_be_hedged():
    text = "Đường huyết 153 mg/dL vượt ngưỡng lúc đói [1]. Hãy gặp bác sĩ."
    c = ctx(features={"blood_glucose_level": 153}, evidence=EVIDENCE + [{"n": 3, "text": "x", "quote": "126 mg/dL 153"}])
    assert any("lúc đói" in i for i in self_check(text, c))
    assert not any("lúc đói" in i for i in self_check(text.replace("vượt", "nếu đo lúc đói thì vượt"), c))


def test_profile_report_is_short_results_only():
    m = ExplanationAgent(use_llm=False).run("t", prediction=PRED, flags=FLAGS, needs_review=True, evidence=EVIDENCE,
                                            features={"HbA1c_level": 6.6}, treatment=TREATMENT,
                                            rule_params={"hba1c_diabetes": {"value": 6.5}})
    sections = m.payload["sections"]
    assert m.status == "needs_review" and m.payload["generator"] == "code"
    assert list(sections) == ["Kết luận", "Biện pháp và thuốc thường dùng", "Chi tiết kỹ thuật"]   # không còn mục Nguồn
    conclusion = sections["Kết luận"]
    assert "đang ở mức của bệnh tiểu đường" in conclusion and "6,6%" in conclusion and "Bác sĩ cần xem lại" in conclusion
    assert "R01" not in conclusion and "XGBoost" not in conclusion                    # thuật ngữ kỹ thuật để ở mục cuối
    drugs = sections["Biện pháp và thuốc thường dùng"]
    assert "💊 Metformin" in drugs and "[" not in drugs and "Các thuốc có thể dùng" in drugs
    assert "Giới hạn" not in m.payload["markdown"] and "Diễn giải" not in m.payload["markdown"]
    assert m.payload["self_check"]["passed"]


def test_no_evidence_means_no_llm_answer():
    class ExplodingLLM:
        def chat(self, *a, **k):
            raise AssertionError("không được gọi LLM khi không có bằng chứng")
    m = ExplanationAgent(llm=ExplodingLLM()).run("t", question="Metformin là gì?", evidence=[])
    assert m.payload["generator"] == "template" and "không truy xuất được" in m.payload["narrative"].lower()
    assert list(m.payload["sections"]) == ["Trả lời"]


def test_low_risk_without_labs_asks_for_a_test_instead_of_reassuring():
    treatment = {"verdict": {"level": "low", "text": "x", "reasons": []}, "drugs": [], "lifestyle": []}
    m = ExplanationAgent(use_llm=False).run("t", prediction=PRED, features={"age": 60}, evidence=EVIDENCE, treatment=treatment)
    assert "làm xét nghiệm" in m.payload["sections"]["Kết luận"] and "Chưa thấy dấu hiệu" not in m.payload["markdown"]
