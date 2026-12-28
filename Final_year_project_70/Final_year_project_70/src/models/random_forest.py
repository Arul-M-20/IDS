"""Random Forest baseline wrapper with consistent save/load/predict interface."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from config import DEFAULT_RF_CONFIG


class RandomForestIDS:
    """Wrapper around scikit-learn RandomForestClassifier."""

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        cfg = dict(DEFAULT_RF_CONFIG)
        if params:
            cfg.update(params)
        self.params = cfg
        self.model = RandomForestClassifier(**self.params)
        self.is_fitted = False

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "RandomForestIDS":
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probability of class 1 (ATTACK)."""
        if not self.is_fitted:
            raise RuntimeError("RandomForestIDS must be fitted before prediction.")
        probs = self.model.predict_proba(X)
        if probs.shape[1] == 1:
            cls = int(self.model.classes_[0])
            return np.full(len(X), float(cls), dtype=np.float32)
        return probs[:, 1].astype(np.float32)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)

    def feature_importances(self) -> Optional[np.ndarray]:
        if not self.is_fitted:
            return None
        return self.model.feature_importances_

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"params": self.params, "model": self.model}, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "RandomForestIDS":
        payload = joblib.load(path)
        wrapper = cls(params=payload["params"])
        wrapper.model = payload["model"]
        wrapper.is_fitted = True
        return wrapper
