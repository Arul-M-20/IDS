"""XGBoost baseline wrapper with class-imbalance weighting and persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np

from config import DEFAULT_XGB_CONFIG


class XGBoostIDS:
    """Wrapper around XGBClassifier for binary intrusion detection."""

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError(
                "xgboost is not installed. Run `pip install xgboost` to enable the XGBoost baseline."
            ) from exc

        cfg = dict(DEFAULT_XGB_CONFIG)
        if params:
            cfg.update(params)
        self.params = cfg
        self._xgb_cls = XGBClassifier
        self.model = XGBClassifier(**self.params)
        self.is_fitted = False

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "XGBoostIDS":
        n_pos = int((y_train == 1).sum())
        n_neg = int((y_train == 0).sum())
        if "scale_pos_weight" not in self.params and n_pos > 0 and n_neg > 0:
            self.model.set_params(scale_pos_weight=float(n_neg / n_pos))

        fit_kwargs: Dict[str, Any] = {}
        if X_val is not None and y_val is not None and len(X_val) > 0:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["verbose"] = False

        self.model.fit(X_train, y_train, **fit_kwargs)
        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("XGBoostIDS must be fitted before prediction.")
        probs = self.model.predict_proba(X)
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
    def load(cls, path: Path) -> "XGBoostIDS":
        payload = joblib.load(path)
        wrapper = cls(params=payload["params"])
        wrapper.model = payload["model"]
        wrapper.is_fitted = True
        return wrapper
