"""Unified inference engine for saved PyTorch and scikit-learn/XGBoost models."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import (
    DEEP_LEARNING_MODELS,
    MODEL_BASELINE_MLP,
    MODEL_CUSTOM_ATTENTION,
    MODEL_DISPLAY_NAMES,
    MODEL_RANDOM_FOREST,
    MODEL_TABULAR_CNN,
    MODEL_XGBOOST,
    MODELS_DIR,
    PREPROCESSORS_DIR,
)
from src.data.preprocessing import TabularPreprocessor
from src.models.random_forest import RandomForestIDS
from src.models.xgboost_model import XGBoostIDS
from src.utils.helpers import append_prediction_history, get_device_info, read_json, utc_now_iso


class IntrusionPredictor:
    """Loads a saved model checkpoint + preprocessor and runs timed predictions."""

    def __init__(
        self,
        model_key: str,
        model: Any,
        preprocessor: TabularPreprocessor,
        meta: Dict[str, Any],
        device: str = "cpu",
    ) -> None:
        self.model_key = model_key
        self.model = model
        self.preprocessor = preprocessor
        self.meta = meta
        self.device = device
        self.threshold = float(meta.get("threshold", 0.5))

    @classmethod
    def load(
        cls,
        model_key: str,
        preprocessor_path: Optional[Path] = None,
    ) -> "IntrusionPredictor":
        meta_path = MODELS_DIR / f"{model_key}_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"No trained model metadata found for '{model_key}' at {meta_path}. "
                "Train the model first on the Model Training page."
            )
        meta = read_json(meta_path)
        artifact_path = MODELS_DIR / meta["artifact_path"]
        if not artifact_path.exists():
            raise FileNotFoundError(f"Model artifact file missing: {artifact_path}")

        prep_path = preprocessor_path or (PREPROCESSORS_DIR / "latest_preprocessor.joblib")
        if not prep_path.exists():
            raise FileNotFoundError(
                f"Preprocessor artifact missing at {prep_path}. Preprocess a dataset first."
            )
        preprocessor = TabularPreprocessor.load(prep_path)

        device = "cpu"
        if model_key in DEEP_LEARNING_MODELS:
            import torch

            from src.models.baseline_mlp import StandardMLP
            from src.models.cnn_model import Tabular1DCNN
            from src.models.custom_attention_model import FeatureAttentionMLP

            device = get_device_info()["device"]
            if model_key == MODEL_CUSTOM_ATTENTION:
                model, _ = FeatureAttentionMLP.load_checkpoint(artifact_path, device=device)
            elif model_key == MODEL_BASELINE_MLP:
                model, _ = StandardMLP.load_checkpoint(artifact_path, device=device)
            elif model_key == MODEL_TABULAR_CNN:
                model, _ = Tabular1DCNN.load_checkpoint(artifact_path, device=device)
            else:
                raise ValueError(f"Unsupported deep learning model key: {model_key}")
            model.eval()
        elif model_key == MODEL_RANDOM_FOREST:
            model = RandomForestIDS.load(artifact_path)
        elif model_key == MODEL_XGBOOST:
            model = XGBoostIDS.load(artifact_path)
        else:
            raise ValueError(f"Unsupported model key: {model_key}")

        return cls(
            model_key=model_key,
            model=model,
            preprocessor=preprocessor,
            meta=meta,
            device=device,
        )

    def _predict_array(
        self, X_scaled: np.ndarray, return_attention: bool = False
    ) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
        attention_out: Optional[Dict[str, np.ndarray]] = None
        if self.model_key in DEEP_LEARNING_MODELS:
            import torch

            probs_list: List[np.ndarray] = []
            raw_attn_list: List[np.ndarray] = []
            bs = 1024
            with torch.no_grad():
                for i in range(0, len(X_scaled), bs):
                    xb = torch.from_numpy(X_scaled[i : i + bs].astype(np.float32)).to(self.device)
                    if return_attention and self.model_key == MODEL_CUSTOM_ATTENTION:
                        logits, attn = self.model(xb, return_attention=True)
                        raw_attn_list.append(attn["raw_attention"].cpu().numpy())
                    else:
                        logits = self.model(xb)
                    probs_list.append(torch.sigmoid(logits).cpu().numpy())
            probs = np.concatenate(probs_list) if probs_list else np.array([], dtype=np.float32)
            if raw_attn_list:
                attention_out = {"raw_attention": np.concatenate(raw_attn_list)}
        else:
            probs = self.model.predict_proba(X_scaled)
        return probs, attention_out

    def predict_dataframe(
        self,
        df: pd.DataFrame,
        log_history: bool = True,
        source: str = "batch_csv",
        return_attention: bool = False,
    ) -> Dict[str, Any]:
        """Preprocess and predict on a DataFrame of raw network flow features."""
        if df.empty:
            raise ValueError("Input DataFrame is empty.")

        t0 = time.perf_counter()
        X_scaled = self.preprocessor.transform(df)
        probs, attention = self._predict_array(X_scaled, return_attention=return_attention)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        preds = (probs >= self.threshold).astype(int)
        labels = ["ATTACK" if p == 1 else "BENIGN" for p in preds]
        confidence = np.where(preds == 1, probs, 1.0 - probs)

        results_df = pd.DataFrame(
            {
                "prediction": labels,
                "predicted_class": preds,
                "attack_probability": np.round(probs.astype(float), 6),
                "confidence": np.round(confidence.astype(float), 6),
            }
        )

        attack_count = int((preds == 1).sum())
        benign_count = int((preds == 0).sum())

        if log_history:
            append_prediction_history(
                {
                    "timestamp": utc_now_iso(),
                    "model_key": self.model_key,
                    "model_name": MODEL_DISPLAY_NAMES.get(self.model_key, self.model_key),
                    "source": source,
                    "n_records": int(len(df)),
                    "benign_count": benign_count,
                    "attack_count": attack_count,
                    "inference_ms": round(elapsed_ms, 3),
                }
            )

        return {
            "results": results_df,
            "n_records": int(len(df)),
            "benign_count": benign_count,
            "attack_count": attack_count,
            "inference_total_ms": round(elapsed_ms, 3),
            "inference_latency_ms": round(elapsed_ms / len(df), 5),
            "attention": attention,
        }

    def predict_single(
        self,
        feature_dict: Dict[str, Any],
        log_history: bool = True,
    ) -> Dict[str, Any]:
        """Run single-flow manual prediction and optionally return feature attention."""
        df = pd.DataFrame([feature_dict])
        out = self.predict_dataframe(
            df,
            log_history=log_history,
            source="manual_entry",
            return_attention=(self.model_key == MODEL_CUSTOM_ATTENTION),
        )
        row = out["results"].iloc[0]
        top_attn: List[Dict[str, Any]] = []
        if out["attention"] and "raw_attention" in out["attention"]:
            weights = out["attention"]["raw_attention"][0]
            names = self.preprocessor.selected_feature_names
            if len(weights) == len(names):
                order = np.argsort(weights)[::-1][:10]
                top_attn = [
                    {"feature": names[int(i)], "weight": round(float(weights[int(i)]), 4)}
                    for i in order
                ]
        return {
            "prediction": str(row["prediction"]),
            "predicted_class": int(row["predicted_class"]),
            "attack_probability": float(row["attack_probability"]),
            "confidence": float(row["confidence"]),
            "inference_ms": out["inference_total_ms"],
            "model_name": MODEL_DISPLAY_NAMES.get(self.model_key, self.model_key),
            "top_attention_features": top_attn,
        }
