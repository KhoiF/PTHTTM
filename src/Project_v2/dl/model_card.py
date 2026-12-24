"""Model card của mô hình phục vụ, đủ 7 mục mà tài liệu kiến trúc (§7.1) yêu cầu:
kiến trúc, dataset huấn luyện, tên và thứ tự đặc trưng, tiền xử lý, định dạng output, phiên bản, metric đánh giá.

    python -m dl.model_card        # ghi dl/models/model_card.json từ hai mô hình best_full / best_screening
"""

from __future__ import annotations

import json
from datetime import datetime

import joblib

from config import DATA_PATH, MODELS_DIR, RANDOM_STATE
from dl.models import MODEL_KIND, MODEL_LABELS
from dl.preprocess import CATEGORICAL, load_clean

LIMITATIONS = [
    "Dataset công khai (Kaggle diabetes_prediction_dataset), không rõ nguồn gốc lâm sàng; nhãn không được kiểm chứng.",
    "Cột blood_glucose_level không ghi đo lúc đói hay bất kỳ; không dùng để đối chiếu ngưỡng dung nạp glucose.",
    "Trong dataset, nhóm HbA1c 6,5–7,0% chỉ khoảng 11,5% được gán nhãn mắc bệnh dù ngưỡng chẩn đoán là 6,5%: "
    "mô hình học theo nhãn của dataset, nên Rule-Based Agent đối chiếu riêng với ngưỡng trong tài liệu.",
    "Accuracy trên tập test cao không có nghĩa là mô hình đã được kiểm chứng lâm sàng.",
    "Kết quả là xác suất tham khảo cho học tập/nghiên cứu, không phải chẩn đoán.",
]


TRAINING_NOTES = {
    "xgboost": "gradient boosting, scale_pos_weight bù mất cân bằng",
    "gnb": "ước lượng trung bình/phương sai từng đặc trưng theo lớp (var_smoothing làm trơn)",
    "tree": "cây quyết định, class_weight bù mất cân bằng",
    "numpy_mlp": "mini-batch gradient descent viết tay bằng NumPy, BCE có trọng số lớp + L2, dừng sớm theo PR-AUC val",
}


def _card(bundle: dict, stats: dict) -> dict:
    pre = bundle["pipeline"].named_steps["pre"]
    numeric = list(pre.transformers_[0][2])
    categorical = list(pre.transformers_[1][2])
    model = bundle["pipeline"].named_steps["clf"]
    architecture = {"name": MODEL_LABELS[bundle["model"]], "key": bundle["model"], "kind": MODEL_KIND[bundle["model"]],
                    "params": bundle["params"], "n_params": bundle["n_params"],
                    "framework": "NumPy (viết tay)" if bundle["model"] == "numpy_mlp" else type(model).__module__.split(".")[0]}
    if bundle["model"] == "numpy_mlp":
        architecture["layers"] = [len(pre.get_feature_names_out()), *model.hidden_layers, 1]
        architecture["best_epoch"] = model.best_epoch_
    return {
        "version": bundle["version"],
        "architecture": architecture,
        "training": {"method": TRAINING_NOTES[bundle["model"]], "seed": bundle["seed"],
                     "tuning": "Optuna (TPE) trên PR-AUC tập val, chạy lại 5 seed",
                     "selection": bundle.get("selection", {})},
        "dataset": {"file": DATA_PATH.name, **stats, "split": "phân tầng 70/15/15", "random_state": RANDOM_STATE},
        "features": {"order": bundle["features"], "numeric": numeric,
                     "categorical": {c: CATEGORICAL[c] for c in categorical},
                     "encoded": list(pre.get_feature_names_out()),
                     "units": {"age": "năm", "bmi": "kg/m²", "HbA1c_level": "%", "blood_glucose_level": "mg/dL",
                               "hypertension": "0/1", "heart_disease": "0/1"}},
        "preprocessing": ["bỏ dòng trùng tuyệt đối", "bỏ gender = Other (18 dòng)",
                          "StandardScaler cho cột số, OneHotEncoder cho cột danh mục, fit trên tập train (ColumnTransformer)"],
        "output": {"format": {"prediction": "0/1", "probability": "xác suất đã hiệu chỉnh trong [0.01, 0.99]",
                              "threshold": "ngưỡng tối đa F1 trên val", "grey_zone": "bool", "model_version": "str"},
                   "calibration": bundle["calibrator"].method, "threshold": bundle["threshold"]},
        "metrics": {"val": bundle["val"], "test": bundle["test"]},
        "limitations": LIMITATIONS,
    }


def write_card() -> dict:
    _, stats = load_clean()
    card = {"created_at": datetime.now().isoformat(timespec="seconds"), "models": {}}
    for feature_set in ("full", "screening"):
        bundle = joblib.load(MODELS_DIR / f"best_{feature_set}.sav")
        card["models"][feature_set] = _card(bundle, stats)
    (MODELS_DIR / "model_card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2, default=float),
                                                 encoding="utf-8")
    return card


if __name__ == "__main__":
    write_card()
    print(f"Đã ghi {MODELS_DIR / 'model_card.json'}")
