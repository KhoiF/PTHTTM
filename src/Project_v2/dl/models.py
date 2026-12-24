"""Bốn mô hình dự đoán dùng cho DL Prediction Agent:

| Khóa      | Mô hình                 | Ghi chú                                                                        |
|-----------|-------------------------|--------------------------------------------------------------------------------|
| xgboost   | XGBoost                 | gradient boosting trên cây, scale_pos_weight bù mất cân bằng                   |
| gnb       | Gaussian Naive Bayes    | giả định các đặc trưng độc lập có điều kiện, phân phối chuẩn                   |
| tree      | Decision Tree           | cây quyết định, class_weight bù mất cân bằng                                   |
| numpy_mlp | MLP đa tầng thuần NumPy | input → hidden (ReLU) → 1 (sigmoid), viết tay forward/backprop như Assignment 03 |

Mọi mô hình nhận ma trận đã qua bộ tiền xử lý (StandardScaler + OneHot) và có predict_proba(X) → (n, 2).
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

MODEL_LABELS = {"xgboost": "XGBoost", "gnb": "Gaussian Naive Bayes", "tree": "Decision Tree",
                "numpy_mlp": "MLP đa tầng thuần NumPy"}
MODEL_KIND = {"xgboost": "gradient boosting", "gnb": "xác suất (Bayes)", "tree": "cây quyết định",
              "numpy_mlp": "mạng nơ-ron (Deep Learning)"}
# Độ phức tạp tương đối, dùng khi hai mô hình ngang nhau (chọn mô hình đơn giản hơn)
COMPLEXITY = {"gnb": 0, "tree": 1, "numpy_mlp": 2, "xgboost": 3}


def _best_f1(y, prob) -> float:
    precision, recall, _ = precision_recall_curve(y, prob)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(f1[:-1].max())


class NumpyMLPClassifier(ClassifierMixin, BaseEstimator):
    """MLP đa tầng viết bằng NumPy thuần (không TensorFlow/PyTorch/Keras/sklearn.neural_network).

    - Khởi tạo He cho lớp ẩn (ReLU), Xavier cho lớp ra (sigmoid);
    - mini-batch gradient descent, loss binary cross-entropy có trọng số lớp (bù mất cân bằng) + L2;
    - dừng sớm theo PR-AUC trên tập validation, giữ trọng số của epoch tốt nhất.
    Lấy từ Assignment 03 (diabetes_large_benchmark.ipynb); thêm `trial` để Optuna cắt sớm lượt thử kém và
    predict_proba trả về hai cột như scikit-learn.
    """

    def __init__(self, hidden_layers=(64, 32, 16), learning_rate=0.01, epochs=80, batch_size=1024, l2=1e-4,
                 patience=10, min_delta=1e-4, random_state=42, verbose=False):
        self.hidden_layers = hidden_layers
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.patience = patience
        self.min_delta = min_delta
        self.random_state = random_state
        self.verbose = verbose

    # ---- mạng ----------------------------------------------------------------------------------------------------------
    def _initialize_parameters(self, input_dim: int) -> None:
        rng = np.random.default_rng(self.random_state)
        sizes = [input_dim, *self.hidden_layers, 1]
        self.weights, self.biases = [], []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            if fan_out == 1:
                limit = np.sqrt(6.0 / (fan_in + fan_out))
                weight = rng.uniform(-limit, limit, size=(fan_in, fan_out))
            else:
                weight = rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))
            self.weights.append(weight.astype(np.float64))
            self.biases.append(np.zeros((1, fan_out)))

    @staticmethod
    def _relu(x):
        return np.maximum(0.0, x)

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    def _forward(self, X):
        activations, z_values, current = [X], [], X
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            z = current @ weight + bias
            current = self._relu(z)
            z_values.append(z)
            activations.append(current)
        output_z = current @ self.weights[-1] + self.biases[-1]
        output = self._sigmoid(output_z)
        z_values.append(output_z)
        activations.append(output)
        return output, {"activations": activations, "z_values": z_values}

    def _set_class_weights(self, y) -> None:
        positives, negatives, total = np.sum(y == 1), np.sum(y == 0), len(y)
        self.class_weight_ = ({0: 1.0, 1: 1.0} if positives == 0 or negatives == 0
                              else {0: total / (2.0 * negatives), 1: total / (2.0 * positives)})

    def _weighted_bce(self, y_true, y_prob) -> float:
        y_true = y_true.reshape(-1, 1)
        y_prob = np.clip(y_prob.reshape(-1, 1), 1e-8, 1 - 1e-8)
        w = np.where(y_true == 1, self.class_weight_[1], self.class_weight_[0])
        data_loss = -np.mean(w * (y_true * np.log(y_prob) + (1.0 - y_true) * np.log(1.0 - y_prob)))
        return float(data_loss + self.l2 / (2.0 * len(y_true)) * sum(np.sum(W ** 2) for W in self.weights))

    def _backward(self, y_batch, cache):
        y_batch = y_batch.reshape(-1, 1)
        n = len(y_batch)
        activations, z_values = cache["activations"], cache["z_values"]
        w = np.where(y_batch == 1, self.class_weight_[1], self.class_weight_[0])
        d_z = w * (activations[-1] - y_batch) / n          # đạo hàm BCE + sigmoid theo z của lớp ra
        grad_w, grad_b = [None] * len(self.weights), [None] * len(self.biases)
        for i in reversed(range(len(self.weights))):
            grad_w[i] = activations[i].T @ d_z + (self.l2 / n) * self.weights[i]
            grad_b[i] = np.sum(d_z, axis=0, keepdims=True)
            if i > 0:
                d_z = (d_z @ self.weights[i].T) * (z_values[i - 1] > 0)   # đạo hàm ReLU
        return grad_w, grad_b

    # ---- huấn luyện ----------------------------------------------------------------------------------------------------
    def fit(self, X, y, X_val=None, y_val=None, trial=None):
        X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
        if X_val is None:                                   # không có val riêng: tách 10% để dừng sớm
            idx = np.random.default_rng(self.random_state).permutation(len(X))
            cut = int(len(X) * 0.9)
            X, X_val, y, y_val = X[idx[:cut]], X[idx[cut:]], y[idx[:cut]], y[idx[cut:]]
        X_val, y_val = np.asarray(X_val, dtype=np.float64), np.asarray(y_val, dtype=np.float64)
        self.classes_ = np.array([0, 1])
        self._initialize_parameters(X.shape[1])
        self._set_class_weights(y)
        rng = np.random.default_rng(self.random_state)
        self.history_ = []
        best, best_params, best_epoch, waited = -np.inf, None, 0, 0
        for epoch in range(1, self.epochs + 1):
            order = rng.permutation(len(X))
            train_loss = 0.0
            for start in range(0, len(X), self.batch_size):
                batch = order[start:start + self.batch_size]
                prob, cache = self._forward(X[batch])
                train_loss += self._weighted_bce(y[batch], prob) * len(batch)
                grad_w, grad_b = self._backward(y[batch], cache)
                for i in range(len(self.weights)):
                    self.weights[i] -= self.learning_rate * grad_w[i]
                    self.biases[i] -= self.learning_rate * grad_b[i]
            val_prob = self._forward(X_val)[0].ravel()
            val_pr_auc = float(average_precision_score(y_val, val_prob))
            self.history_.append({"epoch": epoch, "train_loss": train_loss / len(X),
                                  "val_loss": self._weighted_bce(y_val, val_prob), "val_f1": _best_f1(y_val, val_prob),
                                  "val_pr_auc": val_pr_auc})
            if self.verbose and (epoch == 1 or epoch % 5 == 0):
                print(f"Epoch {epoch:03d} | val_pr_auc={val_pr_auc:.4f}")
            if val_pr_auc > best + self.min_delta:
                best, best_epoch, waited = val_pr_auc, epoch, 0
                best_params = ([W.copy() for W in self.weights], [b.copy() for b in self.biases])
            else:
                waited += 1
            if trial is not None:
                import optuna
                trial.report(val_pr_auc, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            if waited >= self.patience:
                break
        self.weights, self.biases = best_params
        self.best_epoch_, self.best_validation_pr_auc_ = best_epoch, best
        return self

    def predict_proba(self, X):
        p = self._forward(np.asarray(X, dtype=np.float64))[0].ravel()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def n_params(self) -> int:
        return int(sum(W.size for W in self.weights) + sum(b.size for b in self.biases))


MLP_EPOCHS, MLP_PATIENCE = 300, 15
HIDDEN_CHOICES = {"64-32-16": (64, 32, 16), "128-64": (128, 64), "64-32": (64, 32), "128-64-32": (128, 64, 32)}


def search_space(trial, name: str) -> dict:
    """Không gian siêu tham số của Optuna cho từng mô hình."""
    if name == "xgboost":
        return {"n_estimators": trial.suggest_int("n_estimators", 150, 700, step=50),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "pos_weight": trial.suggest_categorical("pos_weight", ["none", "sqrt", "balanced"])}
    if name == "gnb":
        return {"var_smoothing": trial.suggest_float("var_smoothing", 1e-12, 1e-2, log=True)}
    if name == "tree":
        return {"max_depth": trial.suggest_int("max_depth", 3, 16),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 300, log=True),
                "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
                "class_weight": trial.suggest_categorical("class_weight", ["none", "balanced"])}
    if name == "numpy_mlp":
        return {"hidden": trial.suggest_categorical("hidden", list(HIDDEN_CHOICES)),
                "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
                "l2": trial.suggest_float("l2", 1e-6, 1e-2, log=True),
                "batch_size": trial.suggest_categorical("batch_size", [512, 1024])}
    raise ValueError(name)


def build_model(name: str, params: dict, seed: int, y_train: np.ndarray):
    """Dựng mô hình từ siêu tham số (dạng Optuna lưu) và seed."""
    if name == "xgboost":
        ratio = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
        spw = {"none": 1.0, "sqrt": ratio ** 0.5, "balanced": ratio}[params["pos_weight"]]
        return XGBClassifier(n_estimators=params["n_estimators"], max_depth=params["max_depth"],
                             learning_rate=params["learning_rate"], subsample=params["subsample"],
                             colsample_bytree=params["colsample_bytree"], min_child_weight=params["min_child_weight"],
                             scale_pos_weight=spw, eval_metric="logloss", random_state=seed, n_jobs=4)
    if name == "gnb":
        return GaussianNB(var_smoothing=params["var_smoothing"])
    if name == "tree":
        return DecisionTreeClassifier(max_depth=params["max_depth"], min_samples_leaf=params["min_samples_leaf"],
                                      criterion=params["criterion"], random_state=seed,
                                      class_weight=None if params["class_weight"] == "none" else "balanced")
    if name == "numpy_mlp":
        return NumpyMLPClassifier(hidden_layers=HIDDEN_CHOICES[params["hidden"]], learning_rate=params["learning_rate"],
                                  l2=params["l2"], batch_size=params["batch_size"], epochs=MLP_EPOCHS, patience=MLP_PATIENCE,
                                  random_state=seed)
    raise ValueError(name)


def count_params(model) -> int:
    """Số tham số học được (xấp xỉ cho mô hình cây): dùng để báo cáo và phá hòa khi chọn mô hình."""
    if isinstance(model, NumpyMLPClassifier):
        return model.n_params
    if isinstance(model, XGBClassifier):
        return int(sum(tree.count("leaf=") for tree in model.get_booster().get_dump()))
    if isinstance(model, DecisionTreeClassifier):
        return int(model.tree_.node_count)
    if isinstance(model, GaussianNB):
        return int(model.theta_.size + model.var_.size + model.class_prior_.size)
    return 0
