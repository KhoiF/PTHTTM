"""DL Prediction Agent: gọi mô hình dự đoán đã huấn luyện (dl/predictor.py). Không dùng LLM.

Mô hình phục vụ được chọn trong 4 mô hình XGBoost / Gaussian Naive Bayes / Decision Tree / MLP thuần NumPy
(dl/experiment.py); model card cho biết mô hình nào đang được dùng.

Đầu vào: đặc trưng đã qua Patient Data Agent và bộ đặc trưng (full / screening).
Đầu ra: dự đoán 0/1, xác suất đã hiệu chỉnh, ngưỡng, cờ vùng xám, top đặc trưng theo SHAP, what-if cho yếu tố thay đổi
được (BMI, hút thuốc), phiên bản mô hình.
"""

from __future__ import annotations

from agents.base import BaseAgent, percent
from agents.messages import Evidence
from dl import predictor


# [LUỒNG 6] Chọn các thay đổi lối sống để thử what-if (BMI về 24,9; bỏ thuốc lá).
def what_if_changes(features: dict) -> list[dict]:
    """Các thay đổi lối sống hợp lý để minh họa: BMI về 24,9 nếu đang thừa cân, bỏ thuốc lá nếu đang hút."""
    changes = []
    if (features.get("bmi") or 0) >= 25:
        changes.append({"bmi": 24.9})
    if features.get("smoking_history") == "current":
        changes.append({"smoking_history": "former"})
    return changes


class DLPredictionAgent(BaseAgent):
    name = "DLPredictionAgent"
    version = "2.0"
    input_contract = "features đã kiểm tra + feature_set"
    output_contract = "prediction, probability, threshold, grey_zone, shap_top, what_if, model_version"

    # [LUỒNG 6] DL Prediction Agent: predictor.predict() → predictor.explain() (SHAP) → predictor.what_if().
    def process(self, features: dict, feature_set: str, explain: bool = True) -> tuple[str, dict, list[Evidence]]:
        result = predictor.predict(features, feature_set)
        result["shap_top"] = predictor.explain(features, feature_set) if explain else []
        result["what_if"] = [predictor.what_if(features, change, feature_set) for change in what_if_changes(features)]
        card = predictor.model_card(feature_set)
        result["model"] = {"architecture": card["architecture"]["name"],
                           "test_pr_auc": round(card["metrics"]["test"]["PR-AUC"], 4),
                           "test_f1": round(card["metrics"]["test"]["F1"], 4)}
        evidence = [Evidence(text=f"Mô hình {card['architecture']['name']} ({feature_set}) ước tính xác suất "
                                  f"{percent(result['probability'])}, ngưỡng {percent(result['threshold'])}",
                             kind="model", url=None, title=result["model_version"])]
        result["_version"] = result["model_version"]
        return "ok", result, evidence
