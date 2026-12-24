"""Patient Data Agent: kiểm tra và chuẩn hóa hồ sơ bệnh nhân bằng code tất định (không dùng LLM).

Việc làm:
- chuẩn hóa kiểu: "nữ" → Female, "có" → 1, "24,5" → 24.5, nhãn hút thuốc tiếng Việt → nhãn của dataset;
- tự tính BMI từ cân nặng (kg) và chiều cao (cm hoặc m) khi không có BMI;
- đổi đường huyết mmol/L → mg/dL (× 18);
- kiểm tra trường bắt buộc và miền giá trị sinh lý (sai → lỗi, dừng luồng);
- cảnh báo khi giá trị hợp lệ nhưng nằm ngoài miền dữ liệu mô hình đã học (out-of-distribution);
- chọn bộ đặc trưng: đủ HbA1c và đường huyết → full, thiếu → screening (vẫn giữ chỉ số xét nghiệm đã có trong
  features để luật và KG đối chiếu với ngưỡng).
"""

from __future__ import annotations

from agents.base import BaseAgent
from agents.messages import Evidence
from dl.preprocess import CATEGORICAL, FEATURE_SETS, LAB_FEATURES, TRAIN_RANGES

MGDL_PER_MMOLL = 18.0
REQUIRED = ["gender", "age", "hypertension", "heart_disease", "bmi"]
# Miền sinh lý chấp nhận được (ngoài miền này coi là nhập sai)
HARD_RANGES = {"age": (0, 120), "bmi": (10, 100), "HbA1c_level": (3, 20), "blood_glucose_level": (20, 1000)}
LABELS = {"gender": "Giới tính", "age": "Tuổi", "hypertension": "Tăng huyết áp", "heart_disease": "Bệnh tim",
          "smoking_history": "Tiền sử hút thuốc", "bmi": "BMI", "HbA1c_level": "HbA1c",
          "blood_glucose_level": "Đường huyết"}
GENDER = {"female": "Female", "nữ": "Female", "nu": "Female", "f": "Female", "male": "Male", "nam": "Male", "m": "Male"}
SMOKING = {"never": "never", "không hút": "never", "khong hut": "never", "chưa từng": "never", "no info": "No Info",
           "không rõ": "No Info", "khong ro": "No Info", "": "No Info", "current": "current", "đang hút": "current",
           "dang hut": "current", "former": "former", "đã bỏ": "former", "da bo": "former", "ever": "ever",
           "từng hút": "ever", "tung hut": "ever", "not current": "not current", "hiện không hút": "not current"}
BOOL = {"1": 1, "0": 0, "có": 1, "co": 1, "yes": 1, "true": 1, "không": 0, "khong": 0, "no": 0, "false": 0}
MISSING = {"", "none", "null", "nan", "không rõ", "khong ro", "chưa có", "chua co"}


def _number(value):
    if value is None or (isinstance(value, str) and value.strip().lower() in MISSING):
        return None
    if isinstance(value, bool):
        raise ValueError(value)
    return float(str(value).strip().replace(",", "."))


class PatientDataAgent(BaseAgent):
    name = "PatientDataAgent"
    version = "2.0"
    input_contract = "Đặc trưng thô của bệnh nhân (dict, có thể thiếu xét nghiệm, cho phép cân nặng/chiều cao, mmol/L)"
    output_contract = "features đã chuẩn hóa, feature_set (full/screening), missing_labs, issues; hoặc lỗi kiểm tra"

    # [LUỒNG 4] Patient Data Agent (không dùng LLM): chuẩn hóa chữ → mã ('nữ' → Female, 'có' → 1, '24,5' → 24.5),
    # tính BMI từ cân nặng/chiều cao, đổi mmol/L → mg/dL, kiểm tra miền giá trị, chọn bộ full / screening.
    def process(self, patient: dict | None = None) -> tuple[str, dict, list[Evidence]]:
        raw = dict(patient or {})
        issues: list[dict] = []
        features: dict = {}
        derived: dict = {}

        def issue(field, level, message):
            issues.append({"field": field, "level": level, "message": message})

        gender = str(raw.get("gender") or "").strip().lower()
        features["gender"] = GENDER.get(gender)
        if raw.get("gender") not in (None, "") and features["gender"] is None:
            issue("gender", "error", f"Giới tính không hợp lệ: {raw.get('gender')!r} (cần Nam/Nữ)")

        smoking = str(raw.get("smoking_history") or "").strip()
        features["smoking_history"] = SMOKING.get(smoking.lower(), smoking if smoking in CATEGORICAL["smoking_history"] else None)
        if features["smoking_history"] is None:
            issue("smoking_history", "error", f"Tiền sử hút thuốc không hợp lệ: {smoking!r}")
        elif not smoking:
            issue("smoking_history", "warning", "Không có tiền sử hút thuốc, dùng giá trị 'No Info' như trong dataset")

        for field in ("hypertension", "heart_disease"):
            value = raw.get(field)
            if isinstance(value, str):
                value = BOOL.get(value.strip().lower(), value)
            features[field] = int(value) if value in (0, 1, True, False) else None
            if raw.get(field) not in (None, "") and features[field] is None:
                issue(field, "error", f"{LABELS[field]} phải là có/không (1/0), nhận được {raw.get(field)!r}")

        for field in ("age", "bmi", "HbA1c_level", "blood_glucose_level", "weight_kg", "height_cm"):
            try:
                features[field] = _number(raw.get(field))
            except (TypeError, ValueError):
                features[field] = None
                issue(field, "error", f"{LABELS.get(field, field)} không phải là số: {raw.get(field)!r}")

        weight, height = features.pop("weight_kg"), features.pop("height_cm")
        if features["bmi"] is None and weight and height:
            meters = height / 100 if height > 3 else height
            features["bmi"] = round(weight / meters ** 2, 2)
            derived["bmi"] = f"tính từ cân nặng {weight:g} kg và chiều cao {meters:g} m"

        glucose = features.get("blood_glucose_level")
        unit = str(raw.get("glucose_unit") or "").lower().replace(" ", "")
        if glucose is not None and (unit == "mmol/l" or (not unit and glucose < 35)):
            features["blood_glucose_level"] = round(glucose * MGDL_PER_MMOLL, 1)
            derived["blood_glucose_level"] = f"đổi {glucose:g} mmol/L → {features['blood_glucose_level']:g} mg/dL"
            if not unit:
                issue("blood_glucose_level", "warning", f"Đường huyết {glucose:g} không ghi đơn vị, coi là mmol/L")
        for field in LAB_FEATURES:           # 0 thường là "chưa làm xét nghiệm"
            if features.get(field) == 0:
                features[field] = None

        for field, (low, high) in HARD_RANGES.items():
            value = features.get(field)
            if value is not None and not low <= value <= high:
                issue(field, "error", f"{LABELS[field]} = {value:g} nằm ngoài miền hợp lệ [{low:g}, {high:g}]")
        for field in REQUIRED:
            if features.get(field) is None and not any(i["field"] == field for i in issues):
                issue(field, "error", f"Thiếu {LABELS[field]}" + (" (hoặc cân nặng + chiều cao)" if field == "bmi" else ""))

        out_of_distribution = []
        for field, (low, high) in TRAIN_RANGES.items():
            value = features.get(field)
            if value is not None and not low <= value <= high and not any(
                    i["field"] == field and i["level"] == "error" for i in issues):
                out_of_distribution.append(field)
                issue(field, "warning", f"{LABELS[field]} = {value:g} ngoài miền dữ liệu huấn luyện [{low:g}, {high:g}]: "
                                        "mô hình chưa từng thấy giá trị này, kết quả kém tin cậy")

        missing_labs = [f for f in LAB_FEATURES if features.get(f) is None]
        feature_set = "screening" if missing_labs else "full"
        if missing_labs:
            issue("labs", "warning", "Thiếu " + ", ".join(LABELS[f] for f in missing_labs)
                  + ": dùng mô hình sàng lọc (screening), độ chính xác thấp hơn")
        valid = not any(i["level"] == "error" for i in issues)
        # features giữ MỌI chỉ số đã có (kể cả HbA1c khi thiếu đường huyết và phải dùng mô hình screening) để Rule Agent
        # và KG/RAG Agent vẫn đối chiếu được với ngưỡng; model_features là các cột mô hình dùng.
        payload = {"valid": valid, "features": {f: features.get(f) for f in FEATURE_SETS["full"]},
                   "model_features": FEATURE_SETS[feature_set], "feature_set": feature_set, "missing_labs": missing_labs, "out_of_distribution": out_of_distribution,
                   "derived": derived, "issues": issues}
        if not valid:
            payload["_error"] = "; ".join(i["message"] for i in issues if i["level"] == "error")
            return "error", payload, []
        return "ok", payload, []
