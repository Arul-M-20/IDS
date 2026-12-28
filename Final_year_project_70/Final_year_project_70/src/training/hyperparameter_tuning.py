"""Optuna hyperparameter tuning strictly using Train/Validation splits (never Test)."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.metrics import f1_score

from config import MODEL_BASELINE_MLP, MODEL_CUSTOM_ATTENTION, MODEL_RANDOM_FOREST, MODEL_XGBOOST
from src.training.trainer import _build_torch_model


def tune_model_optuna(
    model_key: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_trials: int = 12,
    timeout_sec: int = 120,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run an Optuna study maximizing validation F1-score.

    IMPORTANT: Test data is intentionally NOT accepted by this function to
    guarantee zero hyperparameter-tuning leakage.
    """
    try:
        import optuna
    except ImportError as exc:
        raise ImportError("optuna is not installed. Run `pip install optuna`.") from exc

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial: "optuna.Trial") -> float:
        if model_key in {MODEL_CUSTOM_ATTENTION, MODEL_BASELINE_MLP}:
            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader, TensorDataset

            h1 = trial.suggest_categorical("h1", [128, 256])
            h2 = trial.suggest_categorical("h2", [64, 128])
            dropout = trial.suggest_float("dropout", 0.1, 0.5)
            lr = trial.suggest_float("learning_rate", 3e-4, 5e-3, log=True)
            cfg = {
                "hidden_dims": [h1, h2],
                "projection_dim": trial.suggest_categorical("projection_dim", [64, 128]),
                "attention_dim": trial.suggest_categorical("attention_dim", [32, 64]),
                "dropout": dropout,
                "activation": trial.suggest_categorical("activation", ["gelu", "relu", "silu"]),
                "use_batch_norm": True,
            }
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = _build_torch_model(model_key, X_train.shape[1], cfg).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            n_pos = float((y_train == 1).sum())
            n_neg = float((y_train == 0).sum())
            pw = torch.tensor([n_neg / max(n_pos, 1.0)], device=device)
            crit = nn.BCEWithLogitsLoss(pos_weight=pw)
            loader = DataLoader(
                TensorDataset(
                    torch.from_numpy(X_train.astype(np.float32)),
                    torch.from_numpy(y_train.astype(np.float32)),
                ),
                batch_size=256,
                shuffle=True,
            )
            for _ in range(8):
                model.train()
                for xb, yb in loader:
                    if xb.shape[0] == 1:
                        continue
                    xb, yb = xb.to(device), yb.to(device)
                    opt.zero_grad(set_to_none=True)
                    loss = crit(model(xb), yb)
                    loss.backward()
                    opt.step()
            model.eval()
            with torch.no_grad():
                logits = model(torch.from_numpy(X_val.astype(np.float32)).to(device))
                preds = (torch.sigmoid(logits).cpu().numpy() >= 0.5).astype(int)
            return float(f1_score(y_val, preds, zero_division=0))

        if model_key == MODEL_RANDOM_FOREST:
            from src.models.random_forest import RandomForestIDS

            params = {
                "n_estimators": trial.suggest_int("n_estimators", 50, 250, step=50),
                "max_depth": trial.suggest_int("max_depth", 6, 24),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
                "class_weight": "balanced",
                "random_state": seed,
                "n_jobs": -1,
            }
            m = RandomForestIDS(params=params).fit(X_train, y_train)
            preds = m.predict(X_val)
            return float(f1_score(y_val, preds, zero_division=0))

        if model_key == MODEL_XGBOOST:
            from src.models.xgboost_model import XGBoostIDS

            params = {
                "n_estimators": trial.suggest_int("n_estimators", 50, 250, step=50),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.25, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "random_state": seed,
                "n_jobs": -1,
            }
            m = XGBoostIDS(params=params).fit(X_train, y_train, X_val=X_val, y_val=y_val)
            preds = m.predict(X_val)
            return float(f1_score(y_val, preds, zero_division=0))

        raise ValueError(f"Optuna tuning not implemented for {model_key}")

    study.optimize(objective, n_trials=int(n_trials), timeout=int(timeout_sec))
    return {
        "best_params": study.best_params,
        "best_val_f1": float(study.best_value),
        "n_trials_completed": len(study.trials),
    }
