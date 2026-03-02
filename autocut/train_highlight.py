from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np


def _train_lightgbm(X_train: np.ndarray, y_train: np.ndarray):
    import lightgbm as lgb  # type: ignore

    model = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def _train_sklearn(X_train: np.ndarray, y_train: np.ndarray):
    from sklearn.ensemble import HistGradientBoostingClassifier

    model = HistGradientBoostingClassifier(
        max_depth=8,
        learning_rate=0.05,
        max_iter=300,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


class _NumpyLogReg:
    def __init__(self, lr: float = 0.1, epochs: int = 500, l2: float = 1e-4):
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.l2 = float(l2)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z = np.clip(z, -50.0, 50.0)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_NumpyLogReg":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-8
        Xs = (X - self.mean_) / self.std_

        n, d = Xs.shape
        self.w_ = np.zeros(d, dtype=np.float64)
        self.b_ = 0.0

        pos = float(np.sum(y > 0.5))
        neg = float(n - pos)
        if pos > 0 and neg > 0:
            w_pos = n / (2.0 * pos)
            w_neg = n / (2.0 * neg)
            sample_w = np.where(y > 0.5, w_pos, w_neg)
        else:
            sample_w = np.ones(n, dtype=np.float64)

        for _ in range(self.epochs):
            z = Xs @ self.w_ + self.b_
            p = self._sigmoid(z)
            err = (p - y) * sample_w
            grad_w = (Xs.T @ err) / n + self.l2 * self.w_
            grad_b = float(np.mean(err))
            self.w_ -= self.lr * grad_w
            self.b_ -= self.lr * grad_b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.w_ is None or self.mean_ is None or self.std_ is None:
            raise RuntimeError("Model not fitted")
        X = np.asarray(X, dtype=np.float64)
        Xs = (X - self.mean_) / self.std_
        p = self._sigmoid(Xs @ self.w_ + self.b_)
        return np.vstack([1.0 - p, p]).T

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.w_ is None or self.mean_ is None or self.std_ is None:
            raise RuntimeError("Model not fitted")
        X = np.asarray(X, dtype=np.float64)
        Xs = (X - self.mean_) / self.std_
        return Xs @ self.w_ + self.b_


def _train_numpy(X_train: np.ndarray, y_train: np.ndarray) -> _NumpyLogReg:
    model = _NumpyLogReg(lr=0.08, epochs=600, l2=5e-4)
    model.fit(X_train, y_train)
    return model


def _train_valid_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    n = len(y)
    if n < 2:
        return X, X, y, y

    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]

    if len(pos_idx) > 0 and len(neg_idx) > 0:
        rng.shuffle(pos_idx)
        rng.shuffle(neg_idx)
        n_pos_val = max(1, int(round(len(pos_idx) * test_size)))
        n_neg_val = max(1, int(round(len(neg_idx) * test_size)))
        val_idx = np.concatenate([pos_idx[:n_pos_val], neg_idx[:n_neg_val]])
    else:
        idx = np.arange(n)
        rng.shuffle(idx)
        n_val = max(1, int(round(n * test_size)))
        val_idx = idx[:n_val]

    train_mask = np.ones(n, dtype=bool)
    train_mask[val_idx] = False

    train_idx = np.where(train_mask)[0]
    if len(train_idx) == 0:
        train_idx = val_idx[:1]
        val_idx = val_idx[1:] if len(val_idx) > 1 else val_idx

    return X[train_idx], X[val_idx], y[train_idx], y[val_idx]


def _roc_auc_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    pos = np.sum(y_true == 1)
    neg = np.sum(y_true == 0)
    if pos == 0 or neg == 0:
        return 0.0

    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    sum_pos_ranks = float(np.sum(ranks[y_true == 1]))
    auc = (sum_pos_ranks - pos * (pos + 1) / 2.0) / (pos * neg)
    return float(auc)


def _avg_precision_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    pos = np.sum(y_true == 1)
    if pos == 0:
        return 0.0

    order = np.argsort(-scores)
    yt = y_true[order]
    tp = np.cumsum(yt == 1)
    fp = np.cumsum(yt == 0)
    precision = tp / np.maximum(1, tp + fp)
    ap = float(np.sum(precision[yt == 1]) / pos)
    return ap


def train_highlight_model(X: np.ndarray, y: np.ndarray, out_path: str | Path) -> dict[str, Any]:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    X_train, X_valid, y_train, y_valid = _train_valid_split(
        X,
        y,
        test_size=0.2,
        seed=42,
    )

    model_kind = "numpy"
    try:
        model = _train_lightgbm(X_train, y_train)
        model_kind = "lightgbm"
    except Exception:
        try:
            model = _train_sklearn(X_train, y_train)
            model_kind = "sklearn"
        except Exception:
            model = _train_numpy(X_train, y_train)
            model_kind = "numpy"

    valid_pred = model.predict_proba(X_valid)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X_valid)
    metrics = {
        "roc_auc": _roc_auc_np(y_valid, valid_pred),
        "avg_precision": _avg_precision_np(y_valid, valid_pred),
        "n_train": int(len(X_train)),
        "n_valid": int(len(X_valid)),
    }

    artifact = {
        "model_kind": model_kind,
        "metrics": metrics,
    }

    if model_kind == "lightgbm" and str(out_path).endswith(".txt"):
        model.booster_.save_model(str(out_path))
        artifact["model_path"] = str(out_path)
    else:
        joblib.dump(model, str(out_path))
        artifact["model_path"] = str(out_path)

    meta_path = out_path.with_suffix(out_path.suffix + ".meta.json")
    meta_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    artifact["meta_path"] = str(meta_path)
    return artifact


def load_highlight_model(model_path: str | Path):
    model_path = Path(model_path)
    if model_path.suffix == ".txt":
        try:
            import lightgbm as lgb  # type: ignore

            booster = lgb.Booster(model_file=str(model_path))

            class _BoosterWrapper:
                def predict_proba(self, X):
                    p = booster.predict(X)
                    return np.vstack([1.0 - p, p]).T

            return _BoosterWrapper()
        except Exception:
            pass
    return joblib.load(str(model_path))
