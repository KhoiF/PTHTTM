"""Patient Data Agent: chuẩn hóa, đổi đơn vị, kiểm tra miền giá trị, chọn bộ đặc trưng."""

from agents.data_agent import PatientDataAgent


def run(patient):
    return PatientDataAgent().run("t", patient=patient)


def test_normalizes_vietnamese_inputs_and_units():
    m = run({"gender": "nữ", "age": "52", "hypertension": "có", "heart_disease": "không", "smoking_history": "đang hút",
             "weight_kg": 80, "height_cm": 160, "HbA1c_level": "6,8", "blood_glucose_level": 8.5, "glucose_unit": "mmol/L"})
    assert m.status == "ok"
    f = m.payload["features"]
    assert f == {"gender": "Female", "age": 52.0, "hypertension": 1, "heart_disease": 0, "smoking_history": "current",
                 "bmi": 31.25, "HbA1c_level": 6.8, "blood_glucose_level": 153.0}
    assert m.payload["feature_set"] == "full"
    assert "bmi" in m.payload["derived"] and "blood_glucose_level" in m.payload["derived"]


def test_missing_labs_selects_screening():
    m = run({"gender": "Male", "age": 40, "hypertension": 0, "heart_disease": 0, "bmi": 24})
    assert m.status == "ok"
    assert m.payload["feature_set"] == "screening"
    assert m.payload["model_features"] == ["gender", "age", "hypertension", "heart_disease", "smoking_history", "bmi"]
    assert m.payload["features"]["HbA1c_level"] is None and m.payload["features"]["smoking_history"] == "No Info"


def test_screening_keeps_available_lab_for_rules():
    m = run({"gender": "Male", "age": 55, "hypertension": 0, "heart_disease": 0, "bmi": 27, "HbA1c_level": 6.9})
    assert m.payload["feature_set"] == "screening" and m.payload["features"]["HbA1c_level"] == 6.9


def test_invalid_inputs_are_errors_not_exceptions():
    m = run({"gender": "robot", "age": "bốn mươi", "hypertension": "có lẽ", "heart_disease": 0, "bmi": 500})
    assert m.status == "error"
    fields = {i["field"] for i in m.payload["issues"] if i["level"] == "error"}
    assert {"gender", "age", "hypertension", "bmi"} <= fields
    assert m.error


def test_empty_request_is_error():
    m = run({})
    assert m.status == "error" and not m.payload["valid"]


def test_out_of_distribution_is_warning():
    m = run({"gender": "Male", "age": 88, "hypertension": 0, "heart_disease": 0, "bmi": 97, "HbA1c_level": 5.5,
             "blood_glucose_level": 120})
    assert m.status == "ok"
    assert set(m.payload["out_of_distribution"]) == {"age", "bmi"}


def test_zero_lab_means_missing():
    m = run({"gender": "Male", "age": 40, "hypertension": 0, "heart_disease": 0, "bmi": 24, "HbA1c_level": 0,
             "blood_glucose_level": 0})
    assert m.payload["feature_set"] == "screening"
