"""Huấn luyện chung cho 4 mô hình, hiệu chỉnh xác suất và metric đánh giá.

- Bộ tiền xử lý fit trên train; mô hình fit trên train (MLP NumPy dùng val để dừng sớm).
- Hiệu chỉnh: temperature scaling (trên logit của xác suất) hoặc isotonic, chọn cách có Brier thấp hơn bằng cross-fitting
  hai nửa tập val. Xác suất sau hiệu chỉnh nằm trong [0,01; 0,99].
- Ngưỡng phân loại: tối đa F1 trên val. Tập test chỉ dùng để báo cáo.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline

from dl.models import NumpyMLPClassifier, build_model, count_params
from dl.preprocess import Split, make_preprocessor

PROB_FLOOR, PROB_CEIL = 0.01, 0.99      # không bao giờ báo nguy cơ 0% hay 100%


# ---- Metric ----------------------------------------------------------------------------------------------------------
def best_f1_threshold(y, prob) -> float:
    precision, recall, thresholds = precision_recall_curve(y, prob)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y, prob, threshold) -> dict:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"ROC-AUC": roc_auc_score(y, prob), "PR-AUC": average_precision_score(y, prob), "F1": f1_score(y, pred),
            "Precision": precision_score(y, pred, zero_division=0), "Recall": recall_score(y, pred),
            "Accuracy": (tp + tn) / len(y), "Brier": brier_score_loss(y, prob),
            "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}


def to_logit(prob: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(prob, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ---- Hiệu chỉnh xác suất ---------------------------------------------------------------------------------------------
class TemperatureCalibrator:
    """p = sigmoid(logit(p_mô hình) / T + b): hai tham số, giữ nguyên thứ tự xếp hạng."""

    method = "temperature"

    def fit(self, prob: np.ndarray, y: np.ndarray) -> "TemperatureCalibrator":
        z, y = to_logit(prob), np.asarray(y, dtype=np.float64)

        def nll(params):
            q = 1 / (1 + np.exp(-(z / np.exp(params[0]) + params[1])))
            q = np.clip(q, 1e-12, 1 - 1e-12)
            return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

        log_t, self.b = minimize(nll, x0=[0.0, 0.0], method="L-BFGS-B").x
        self.T = float(np.exp(log_t))
        return self

    def predict(self, prob: np.ndarray) -> np.ndarray:
        return np.clip(1 / (1 + np.exp(-(to_logit(prob) / self.T + self.b))), PROB_FLOOR, PROB_CEIL)


class IsotonicCalibrator:
    """Hàm bậc thang đơn điệu từ xác suất mô hình sang xác suất đã hiệu chỉnh."""

    method = "isotonic"

    def fit(self, prob: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(prob, y)
        return self

    def predict(self, prob: np.ndarray) -> np.ndarray:
        return np.clip(self.iso.predict(np.asarray(prob)), PROB_FLOOR, PROB_CEIL)


CALIBRATORS = {"temperature": TemperatureCalibrator, "isotonic": IsotonicCalibrator}


def choose_calibrator(val_prob: np.ndarray, val_y: np.ndarray, seed: int = 0) -> tuple[object, dict]:
    """Cross-fitting: fit trên một nửa val, đo Brier trên nửa kia (và ngược lại); chọn cách có Brier trung bình thấp
    hơn rồi fit lại trên toàn bộ val."""
    idx = np.random.default_rng(seed).permutation(len(val_y))
    halves = idx[: len(idx) // 2], idx[len(idx) // 2:]
    scores = {}
    for name, cls in CALIBRATORS.items():
        briers = [brier_score_loss(val_y[b], cls().fit(val_prob[a], val_y[a]).predict(val_prob[b]))
                  for a, b in (halves, halves[::-1])]
        scores[name] = float(np.mean(briers))
    chosen = min(scores, key=scores.get)
    return CALIBRATORS[chosen]().fit(val_prob, val_y), {"chosen": chosen, "cv_brier": scores}


# ---- Huấn luyện ------------------------------------------------------------------------------------------------------
@dataclass
class TrainResult:
    pipeline: Pipeline                     # bộ tiền xử lý + mô hình, đã fit
    val_pr_auc: float
    seconds: float
    n_params: int
    history: list[dict] = field(default_factory=list)
    best_epoch: int | None = None


def train_model(name: str, params: dict, features: list[str], split: Split, *, seed: int = 0, trial=None) -> TrainResult:
    start = time.perf_counter()
    pre = make_preprocessor(features).fit(split.X_train[features])
    X_train, X_val = pre.transform(split.X_train[features]), pre.transform(split.X_val[features])
    model = build_model(name, params, seed, split.y_train)
    if isinstance(model, NumpyMLPClassifier):
        model.fit(X_train, split.y_train, X_val, split.y_val, trial=trial)
    else:
        model.fit(X_train, split.y_train)
    val_prob = model.predict_proba(X_val)[:, 1]
    return TrainResult(Pipeline([("pre", pre), ("clf", model)]), float(average_precision_score(split.y_val, val_prob)),
                       time.perf_counter() - start, count_params(model), getattr(model, "history_", []),
                       getattr(model, "best_epoch_", None))


def finalize(result: TrainResult, features: list[str], split: Split) -> dict:
    """Hiệu chỉnh trên val, chọn ngưỡng tối đa F1 trên val, đo trên val và test."""
    val_raw = result.pipeline.predict_proba(split.X_val[features])[:, 1]
    calibrator, cal_info = choose_calibrator(val_raw, split.y_val)
    val_prob = calibrator.predict(val_raw)
    threshold = best_f1_threshold(split.y_val, val_prob)
    test_raw = result.pipeline.predict_proba(split.X_test[features])[:, 1]
    test_prob = calibrator.predict(test_raw)
    return {"calibrator": calibrator, "calibration": cal_info, "threshold": threshold,
            "val": evaluate(split.y_val, val_prob, threshold), "test": evaluate(split.y_test, test_prob, threshold),
            "test_brier_uncalibrated": float(brier_score_loss(split.y_test, test_raw)), "test_prob": test_prob}
