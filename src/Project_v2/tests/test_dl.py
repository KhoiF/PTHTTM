"""Mô hình dự đoán: 4 mô hình (XGBoost, Gaussian NB, Decision Tree, MLP NumPy), MLP viết tay, hiệu chỉnh, dịch vụ suy luận."""

import numpy as np
import pytest

from dl.models import MODEL_LABELS, NumpyMLPClassifier, build_model
from dl.preprocess import FULL_FEATURES, SCREENING_FEATURES, load_clean, make_preprocessor, split_70_15_15
from dl.trainer import IsotonicCalibrator, TemperatureCalibrator, best_f1_threshold, choose_calibrator, train_model

PARAMS = {"xgboost": {"n_estimators": 50, "max_depth": 3, "learning_rate": 0.1, "subsample": 0.9,
                      "colsample_bytree": 0.9, "min_child_weight": 1, "pos_weight": "sqrt"},
          "gnb": {"var_smoothing": 1e-9},
          "tree": {"max_depth": 5, "min_samples_leaf": 50, "criterion": "gini", "class_weight": "balanced"},
          "numpy_mlp": {"hidden": "64-32", "learning_rate": 0.05, "l2": 1e-4, "batch_size": 1024}}


@pytest.fixture(scope="module")
def split():
    return split_70_15_15(load_clean()[0])


def test_cleaning_matches_known_dataset_quirks(split):
    _, stats = load_clean()
    assert stats["duplicates"] == 3854 and stats["gender_other"] == 18 and stats["rows_clean"] == 96128
    assert len(split.X_train) + len(split.X_val) + len(split.X_test) == 96128
    assert abs(split.y_train.mean() - split.y_test.mean()) < 0.005       # phân tầng giữ tỉ lệ dương tính


def test_preprocessor_shapes(split):
    pre = make_preprocessor(FULL_FEATURES).fit(split.X_train[FULL_FEATURES])
    X = pre.transform(split.X_val[FULL_FEATURES])
    assert X.shape == (len(split.X_val), 6 + 2 + 6)
    assert make_preprocessor(SCREENING_FEATURES).fit(split.X_train[SCREENING_FEATURES]).transform(
        split.X_val[SCREENING_FEATURES]).shape[1] == 4 + 2 + 6


def test_only_the_four_requested_models():
    assert set(MODEL_LABELS) == {"xgboost", "gnb", "tree", "numpy_mlp"}


@pytest.mark.parametrize("name", list(PARAMS))
def test_every_model_trains_and_outputs_probabilities(name, split):
    small = split_70_15_15(load_clean()[0].sample(8000, random_state=0))
    result = train_model(name, PARAMS[name], FULL_FEATURES, small, seed=0)
    prob = result.pipeline.predict_proba(small.X_test[FULL_FEATURES])[:, 1]
    assert prob.shape == (len(small.X_test),) and np.all((prob >= 0) & (prob <= 1))
    assert result.val_pr_auc > small.y_val.mean()               # tốt hơn đoán ngẫu nhiên


def test_numpy_mlp_gradient_matches_finite_difference():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(20, 4)), (rng.random(20) < 0.5).astype(float)
    mlp = NumpyMLPClassifier(hidden_layers=(5,), l2=0.0, random_state=0)
    mlp._initialize_parameters(4)
    mlp._set_class_weights(y)
    _, cache = mlp._forward(X)
    grad_w, _ = mlp._backward(y, cache)
    i, j, eps = 1, 2, 1e-6
    mlp.weights[0][i, j] += eps
    up = mlp._weighted_bce(y, mlp._forward(X)[0])
    mlp.weights[0][i, j] -= 2 * eps
    down = mlp._weighted_bce(y, mlp._forward(X)[0])
    assert abs((up - down) / (2 * eps) - grad_w[0][i, j]) < 1e-6


def test_numpy_mlp_keeps_best_epoch():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, 3)); y = (X[:, 0] + 0.3 * rng.normal(size=600) > 0).astype(float)
    mlp = NumpyMLPClassifier(hidden_layers=(8,), learning_rate=0.1, epochs=30, patience=5, random_state=0)
    mlp.fit(X[:400], y[:400], X[400:], y[400:])
    assert 1 <= mlp.best_epoch_ <= len(mlp.history_)
    assert mlp.predict_proba(X).shape == (600, 2)


def test_calibrators_preserve_order_and_bounds():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=2000)
    p = 1 / (1 + np.exp(-logits))
    y = (rng.random(2000) < 1 / (1 + np.exp(-2 * logits))).astype(float)
    order = np.argsort(p)
    for cal in (TemperatureCalibrator().fit(p, y), IsotonicCalibrator().fit(p, y)):
        q = cal.predict(p[order])
        assert np.all(np.diff(q) >= -1e-12) and q.min() >= 0.01 and q.max() <= 0.99
    chosen, info = choose_calibrator(p, y)
    assert info["chosen"] in {"temperature", "isotonic"}
    assert 0 < best_f1_threshold(y, chosen.predict(p)) < 1


@pytest.mark.model
def test_predictor_outputs_contract(full_patient):
    from dl import predictor
    out = predictor.predict(full_patient, "full")
    assert set(out) >= {"prediction", "probability", "threshold", "grey_zone", "model_version", "model_name"}
    assert out["model_name"] in MODEL_LABELS
    assert 0.01 <= out["probability"] <= 0.99 and out["prediction"] == int(out["probability"] >= out["threshold"])
    assert predictor.predict(full_patient, "full") == out                 # suy luận tất định
    shap = predictor.explain(full_patient, "full")
    assert len(shap) == 5 and {"feature", "shap", "direction"} <= set(shap[0])


@pytest.mark.model
def test_model_card_has_seven_required_items():
    from dl import predictor
    card = predictor.model_card("full")
    for key in ("architecture", "dataset", "features", "preprocessing", "output", "version", "metrics"):
        assert key in card
    assert card["features"]["order"] == FULL_FEATURES
