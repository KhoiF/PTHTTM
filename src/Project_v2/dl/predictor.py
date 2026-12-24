"""Dịch vụ suy luận của mô hình phục vụ: dự đoán, giải thích SHAP và phân tích what-if cho một hồ sơ đã được kiểm tra.

DL Prediction Agent chỉ gọi các hàm ở đây. Hồ sơ đầu vào phải đã qua Patient Data Agent (đúng kiểu, đúng miền giá trị).
Mô hình *full* cần HbA1c và đường huyết; *screening* dùng khi chưa có hai xét nghiệm này. Mô hình phục vụ là một trong
XGBoost / Gaussian NB / Decision Tree / MLP NumPy, được chọn trong dl/experiment.py.
"""

from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from config import GREY_MARGIN, MODELS_DIR, RANDOM_STATE
from dl.models import MODEL_LABELS
from dl.preprocess import CATEGORICAL, load_clean, split_70_15_15
from dl.trainer import to_logit

FEATURE_LABELS = {"gender": "Giới tính", "age": "Tuổi", "hypertension": "Tăng huyết áp", "heart_disease": "Bệnh tim",
                  "smoking_history": "Tiền sử hút thuốc", "bmi": "BMI", "HbA1c_level": "HbA1c",
                  "blood_glucose_level": "Đường huyết"}
SHAP_BACKGROUND = 100


# [LUỒNG 6] Nạp mô hình phục vụ (tiền xử lý + XGBoost + bộ hiệu chỉnh + ngưỡng) một lần rồi giữ trong bộ nhớ.
@lru_cache
def load_bundle(feature_set: str) -> dict:
    """Nạp mô hình phục vụ dl/models/best_{feature_set}.sav (bộ tiền xử lý + mô hình + bộ hiệu chỉnh + ngưỡng)."""
    return joblib.load(MODELS_DIR / f"best_{feature_set}.sav")


@lru_cache
def model_card(feature_set: str) -> dict:
    return json.loads((MODELS_DIR / "model_card.json").read_text(encoding="utf-8"))["models"][feature_set]


def available() -> bool:
    return all((MODELS_DIR / f"best_{fs}.sav").exists() for fs in ("full", "screening"))


def _raw_prob(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    return bundle["pipeline"].predict_proba(frame[bundle["features"]])[:, 1]


# [LUỒNG 6] Hồ sơ → tiền xử lý → mô hình → xác suất thô → hiệu chỉnh → so với ngưỡng → nhãn + cờ vùng xám.
def predict(features: dict, feature_set: str) -> dict:
    """Xác suất đã hiệu chỉnh, nhãn theo ngưỡng tối đa F1 trên val, và cờ vùng xám quanh ngưỡng."""
    bundle = load_bundle(feature_set)
    raw = float(_raw_prob(bundle, pd.DataFrame([features]))[0])
    probability = float(bundle["calibrator"].predict(np.array([raw]))[0])
    threshold = float(bundle["threshold"])
    return {"prediction": int(probability >= threshold), "probability": round(probability, 4),
            "threshold": round(threshold, 4), "grey_zone": abs(probability - threshold) < GREY_MARGIN,
            "raw_probability": round(raw, 4), "feature_set": feature_set, "model_name": bundle["model"],
            "model_label": MODEL_LABELS[bundle["model"]], "model_version": bundle["version"]}


# ---- SHAP (không phụ thuộc loại mô hình) ------------------------------------------------------------------------------
def _to_codes(frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Hồ sơ gốc → ma trận số (cột danh mục thành mã) để SHAP che/thay từng cột."""
    out = frame[features].copy()
    for col, values in CATEGORICAL.items():
        if col in out:
            out[col] = out[col].map({v: i for i, v in enumerate(values)})
    return out.to_numpy(dtype=float)


def _from_codes(matrix: np.ndarray, features: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(matrix, columns=features)
    for col, values in CATEGORICAL.items():
        if col in frame:
            frame[col] = frame[col].round().astype(int).clip(0, len(values) - 1).map(dict(enumerate(values)))
    return frame


@lru_cache
def _background(feature_set: str) -> np.ndarray:
    split = split_70_15_15(load_clean()[0])
    return _to_codes(split.X_train.sample(SHAP_BACKGROUND, random_state=RANDOM_STATE), load_bundle(feature_set)["features"])


@lru_cache
def _explainer(feature_set: str):
    import shap

    bundle = load_bundle(feature_set)
    features = bundle["features"]
    masker = shap.maskers.Independent(_background(feature_set), max_samples=SHAP_BACKGROUND)
    return shap.Explainer(lambda m: to_logit(_raw_prob(bundle, _from_codes(m, features))), masker,
                          algorithm="permutation", feature_names=features, seed=RANDOM_STATE)


# [LUỒNG 6] SHAP: mỗi đặc trưng đẩy nguy cơ lên hay xuống bao nhiêu (5 đặc trưng ảnh hưởng nhất).
def explain(features: dict, feature_set: str, k: int = 5) -> list[dict]:
    """Đóng góp SHAP của từng đặc trưng gốc vào log-odds của mô hình (trước hiệu chỉnh), xếp theo độ lớn."""
    bundle = load_bundle(feature_set)
    values = _explainer(feature_set)(_to_codes(pd.DataFrame([features]), bundle["features"])).values[0]
    ranked = sorted(zip(bundle["features"], values), key=lambda kv: -abs(kv[1]))[:k]
    return [{"feature": f, "label": FEATURE_LABELS[f], "value": features.get(f), "shap": round(float(v), 4),
             "direction": "tăng nguy cơ" if v > 0 else "giảm nguy cơ"} for f, v in ranked]


# [LUỒNG 6] Dự đoán lại với hồ sơ đã đổi một vài đặc trưng, trả chênh lệch xác suất.
def what_if(features: dict, changes: dict, feature_set: str) -> dict:
    """Xác suất thay đổi thế nào nếu đổi một vài đặc trưng (ví dụ BMI giảm, bỏ thuốc lá)."""
    before = predict(features, feature_set)
    after = predict({**features, **changes}, feature_set)
    return {"changes": changes, "before": before["probability"], "after": after["probability"],
            "delta": round(after["probability"] - before["probability"], 4)}
