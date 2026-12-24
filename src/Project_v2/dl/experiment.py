"""Thí nghiệm chọn mô hình cho DL Prediction Agent: Optuna dò siêu tham số → chạy lại 5 seed → chọn → lưu mô hình phục vụ.

Bốn mô hình: XGBoost, Gaussian Naive Bayes, Decision Tree, MLP đa tầng thuần NumPy.
Mọi kết quả được lưu trong dl/runs/ (Optuna dùng SQLite nên dừng giữa chừng vẫn chạy tiếp được; mỗi lượt seed lưu một
file .json + .sav), nên notebook dl/train_dl.ipynb chạy lại chỉ đọc kết quả.

Từ thư mục src/Project_v2 (khoảng 15–30 phút cho cả hai bộ đặc trưng):
    python -m dl.experiment --feature-set full
    python -m dl.experiment --feature-set screening
Muốn ép mô hình phục vụ (thay vì mô hình tốt nhất theo val): đặt DL_SERVED_MODEL=numpy_mlp (hoặc xgboost, tree, gnb) trong .env
rồi chạy lại lệnh trên (kết quả đã có được đọc lại, chỉ bước chọn thay đổi).
"""

from __future__ import annotations

import argparse
import json
import time

import joblib
import optuna
import pandas as pd

from config import MODEL_VERSION, MODELS_DIR, RANDOM_STATE, RUNS_DIR, SEEDS, SERVED_MODEL
from dl.models import COMPLEXITY, MODEL_LABELS, search_space
from dl.preprocess import FEATURE_SETS, load_clean, split_70_15_15
from dl.trainer import finalize, train_model

# Ngân sách Optuna (số lượt thử) cho mỗi mô hình; Gaussian NB chỉ có một siêu tham số nên cần ít lượt
TRIALS = {"xgboost": 30, "tree": 30, "numpy_mlp": 30, "gnb": 15}


def _storage(feature_set: str) -> str:
    """Mỗi bộ đặc trưng một file SQLite để hai tiến trình chạy song song không tranh nhau."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{RUNS_DIR / f'optuna_{feature_set}.db'}"


def tune(name: str, feature_set: str, split, n_trials: int) -> optuna.Study:
    """Dò siêu tham số trên tập val (PR-AUC). Lượt thử đã có trong SQLite không chạy lại."""
    features = FEATURE_SETS[feature_set]
    study = optuna.create_study(study_name=f"{feature_set}_{name}", storage=_storage(feature_set), direction="maximize",
                                load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10))
    done = len([t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)])

    def objective(trial):
        result = train_model(name, search_space(trial, name), features, split, seed=RANDOM_STATE, trial=trial)
        trial.set_user_attr("n_params", result.n_params)
        trial.set_user_attr("seconds", round(result.seconds, 2))
        return result.val_pr_auc

    if n_trials > done:
        study.optimize(objective, n_trials=n_trials - done)
    return study


def run_path(feature_set: str, name: str, seed: int):
    return RUNS_DIR / f"{feature_set}_{name}_seed{seed}"


def run_seed(name: str, feature_set: str, params: dict, split, seed: int) -> dict:
    """Huấn luyện + hiệu chỉnh + đo cho một seed; lưu .json (metric) và .sav (mô hình đầy đủ). Có rồi thì đọc lại."""
    path = run_path(feature_set, name, seed)
    if path.with_suffix(".json").exists():
        return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    features = FEATURE_SETS[feature_set]
    result = train_model(name, params, features, split, seed=seed)
    final = finalize(result, features, split)
    summary = {"feature_set": feature_set, "model": name, "seed": seed, "params": params, "n_params": result.n_params,
               "best_epoch": result.best_epoch, "train_seconds": round(result.seconds, 2),
               "val_pr_auc_raw": result.val_pr_auc, "threshold": final["threshold"], "calibration": final["calibration"],
               "val": final["val"], "test": final["test"], "test_brier_uncalibrated": final["test_brier_uncalibrated"],
               "history": result.history}
    bundle = {"model": name, "params": params, "seed": seed, "pipeline": result.pipeline,
              "calibrator": final["calibrator"], "threshold": final["threshold"], "features": features,
              "feature_set": feature_set, "n_params": result.n_params, "val": final["val"], "test": final["test"],
              "test_prob": final["test_prob"], "history": result.history}
    joblib.dump(bundle, path.with_suffix(".sav"))
    path.with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, default=float), encoding="utf-8")
    return summary


def seed_table(feature_set: str) -> pd.DataFrame:
    rows = []
    for path in sorted(RUNS_DIR.glob(f"{feature_set}_*_seed*.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        rows.append({"model": s["model"], "seed": s["seed"], "n_params": s["n_params"], "train_s": s["train_seconds"],
                     "calibration": s["calibration"]["chosen"],
                     **{f"val_{k}": s["val"][k] for k in ("PR-AUC", "ROC-AUC", "F1", "Brier")},
                     **{f"test_{k}": s["test"][k] for k in ("PR-AUC", "ROC-AUC", "F1", "Precision", "Recall", "Accuracy",
                                                             "Brier")}})
    return pd.DataFrame(rows)


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Trung bình ± độ lệch chuẩn qua 5 seed cho từng mô hình."""
    metrics = [c for c in table.columns if c.startswith(("val_", "test_"))]
    agg = table.groupby("model").agg(n_seeds=("seed", "count"), n_params=("n_params", "median"),
                                     train_s=("train_s", "mean"), **{f"{m}_mean": (m, "mean") for m in metrics},
                                     **{f"{m}_std": (m, "std") for m in metrics})
    return agg.reset_index().sort_values("val_PR-AUC_mean", ascending=False)


def select(summary: pd.DataFrame) -> dict:
    """Chọn theo PR-AUC trung bình trên val. Mô hình kém mô hình đứng đầu chưa tới 1 độ lệch chuẩn được coi là ngang nhau;
    khi đó chọn mô hình đơn giản hơn. Không nhìn tập test. DL_SERVED_MODEL ≠ auto thì ép mô hình đó."""
    top = summary.iloc[0]
    tolerance = float(top["val_PR-AUC_std"]) if pd.notna(top["val_PR-AUC_std"]) else 0.0
    tied = summary[summary["val_PR-AUC_mean"] >= top["val_PR-AUC_mean"] - tolerance]
    chosen = min(tied["model"], key=lambda m: COMPLEXITY[m])
    forced = SERVED_MODEL if SERVED_MODEL in set(summary["model"]) else None
    return {"model": forced or chosen, "rule_choice": chosen, "forced": forced is not None, "top_model": top["model"],
            "tolerance": tolerance, "tied": tied["model"].tolist(),
            "val_pr_auc_mean": float(summary.set_index("model").loc[forced or chosen, "val_PR-AUC_mean"])}


def best_seed(feature_set: str, name: str) -> int:
    rows = seed_table(feature_set)
    return int(rows[rows["model"] == name].sort_values("val_PR-AUC", ascending=False).iloc[0]["seed"])


def promote(feature_set: str, name: str, seed: int, selection: dict | None = None) -> dict:
    """Chép mô hình đã chọn thành dl/models/best_{feature_set}.sav, mô hình mà DL Prediction Agent nạp."""
    bundle = joblib.load(run_path(feature_set, name, seed).with_suffix(".sav"))
    bundle["version"] = f"{MODEL_VERSION}-{feature_set}-{name}"
    bundle["selection"] = selection or {}
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODELS_DIR / f"best_{feature_set}.sav")
    return bundle


def run_all(feature_set: str) -> dict:
    """Chạy (hoặc đọc lại từ dl/runs) toàn bộ thí nghiệm của một bộ đặc trưng rồi lưu mô hình phục vụ."""
    split = split_70_15_15(load_clean()[0])
    for name, n_trials in TRIALS.items():
        start = time.time()
        cached = all(run_path(feature_set, name, s).with_suffix(".json").exists() for s in SEEDS)
        study = tune(name, feature_set, split, n_trials)
        for seed in SEEDS:
            run_seed(name, feature_set, study.best_params, split, seed)
        took = "đọc lại kết quả đã có trong dl/runs" if cached else f"huấn luyện {time.time() - start:.0f}s"
        print(f"[{feature_set}] {MODEL_LABELS[name]}: val PR-AUC tốt nhất (Optuna) {study.best_value:.4f} — {took}",
              flush=True)
    choice = select(summarize(seed_table(feature_set)))
    seed = best_seed(feature_set, choice["model"])
    promote(feature_set, choice["model"], seed, {**choice, "seed": seed})
    print(f"[{feature_set}] → mô hình phục vụ: {MODEL_LABELS[choice['model']]} (seed {seed}, val PR-AUC TB "
          f"{choice['val_pr_auc_mean']:.4f})" + (" — ép bằng DL_SERVED_MODEL" if choice["forced"] else ""), flush=True)
    return choice


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--feature-set", choices=list(FEATURE_SETS), default="full")
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run_all(args.feature_set)


if __name__ == "__main__":
    main()
