"""Unified model trainer for PyTorch neural networks and tree-based ML baselines."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from config import (
    DEEP_LEARNING_MODELS,
    DEFAULT_CNN_CONFIG,
    DEFAULT_NN_CONFIG,
    DEFAULT_RF_CONFIG,
    DEFAULT_XGB_CONFIG,
    MODEL_BASELINE_MLP,
    MODEL_CUSTOM_ATTENTION,
    MODEL_DISPLAY_NAMES,
    MODEL_RANDOM_FOREST,
    MODEL_TABULAR_CNN,
    MODEL_XGBOOST,
    MODELS_DIR,
    RANDOM_SEED,
)
from src.models.random_forest import RandomForestIDS
from src.models.xgboost_model import XGBoostIDS
from src.training.evaluation import evaluate_predictions
from src.utils.helpers import get_device_info, save_experiment, utc_now_iso, write_json
from src.utils.logging import get_logger

logger = get_logger(__name__)

ProgressCallback = Callable[[Dict[str, Any]], None]


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _build_torch_model(model_key: str, input_dim: int, config: Dict[str, Any]):
    from src.models.baseline_mlp import StandardMLP
    from src.models.cnn_model import Tabular1DCNN
    from src.models.custom_attention_model import FeatureAttentionMLP

    if model_key == MODEL_CUSTOM_ATTENTION:
        return FeatureAttentionMLP(
            input_dim=input_dim,
            hidden_dims=config.get("hidden_dims", DEFAULT_NN_CONFIG["hidden_dims"]),
            projection_dim=config.get("projection_dim", DEFAULT_NN_CONFIG["projection_dim"]),
            attention_dim=config.get("attention_dim", DEFAULT_NN_CONFIG["attention_dim"]),
            dropout=config.get("dropout", DEFAULT_NN_CONFIG["dropout"]),
            activation=config.get("activation", DEFAULT_NN_CONFIG["activation"]),
            use_batch_norm=config.get("use_batch_norm", DEFAULT_NN_CONFIG["use_batch_norm"]),
        )
    if model_key == MODEL_BASELINE_MLP:
        return StandardMLP(
            input_dim=input_dim,
            hidden_dims=config.get("hidden_dims", DEFAULT_NN_CONFIG["hidden_dims"]),
            dropout=config.get("dropout", DEFAULT_NN_CONFIG["dropout"]),
            activation=config.get("activation", DEFAULT_NN_CONFIG["activation"]),
            use_batch_norm=config.get("use_batch_norm", DEFAULT_NN_CONFIG["use_batch_norm"]),
        )
    if model_key == MODEL_TABULAR_CNN:
        return Tabular1DCNN(
            input_dim=input_dim,
            channels=config.get("channels", DEFAULT_CNN_CONFIG["channels"]),
            kernel_size=config.get("kernel_size", DEFAULT_CNN_CONFIG["kernel_size"]),
            fc_dim=config.get("fc_dim", DEFAULT_CNN_CONFIG["fc_dim"]),
            dropout=config.get("dropout", DEFAULT_CNN_CONFIG["dropout"]),
        )
    raise ValueError(f"Unknown PyTorch model key: {model_key}")


def _train_torch_model(
    model_key: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: Dict[str, Any],
    dataset_meta: Dict[str, Any],
    progress_cb: Optional[ProgressCallback] = None,
    save_artifact: bool = True,
    log_experiment: bool = True,
) -> Dict[str, Any]:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    _set_seed(int(config.get("random_seed", RANDOM_SEED)))
    dev_info = get_device_info()
    device = torch.device(dev_info["device"])

    input_dim = int(X_train.shape[1])
    model = _build_torch_model(model_key, input_dim, config).to(device)

    epochs = int(config.get("epochs", 25))
    batch_size = max(16, int(config.get("batch_size", 256)))
    lr = float(config.get("learning_rate", 1e-3))
    weight_decay = float(config.get("weight_decay", 1e-4))
    patience = int(config.get("early_stopping_patience", 6))
    threshold = float(config.get("decision_threshold", 0.5))

    # Class imbalance weighting
    n_pos = float((y_train == 1).sum())
    n_neg = float((y_train == 0).sum())
    if config.get("use_class_weight", True) and n_pos > 0 and n_neg > 0:
        pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(2, patience // 2)
    )

    train_ds = TensorDataset(
        torch.from_numpy(X_train.astype(np.float32)),
        torch.from_numpy(y_train.astype(np.float32)),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    X_val_t = torch.from_numpy(X_val.astype(np.float32)).to(device)
    y_val_t = torch.from_numpy(y_val.astype(np.float32)).to(device)

    history: Dict[str, List[float]] = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    best_epoch = 0

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            # Avoid BatchNorm failure on a trailing batch of size 1
            if xb.shape[0] == 1:
                continue

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += float(loss.item()) * xb.shape[0]
            preds = (torch.sigmoid(logits) >= threshold).float()
            correct += int((preds == yb).sum().item())
            total += int(xb.shape[0])

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())
            val_preds = (torch.sigmoid(val_logits) >= threshold).float()
            val_acc = float((val_preds == y_val_t).float().mean().item())

        scheduler.step(val_loss)

        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_loss, 6))
        history["val_loss"].append(round(val_loss, 6))
        history["train_acc"].append(round(train_acc, 6))
        history["val_acc"].append(round(val_acc, 6))

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1

        if progress_cb:
            progress_cb(
                {
                    "status": "running",
                    "epoch": epoch,
                    "total_epochs": epochs,
                    "progress": epoch / epochs,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "train_acc": train_acc,
                    "val_acc": val_acc,
                    "history": copy.deepcopy(history),
                    "message": f"Epoch {epoch}/{epochs} — val_loss={val_loss:.4f}, val_acc={val_acc:.4f}",
                }
            )

        if no_improve >= patience:
            logger.info("Early stopping triggered for %s at epoch %d (best=%d)", model_key, epoch, best_epoch)
            break

    training_time_sec = time.perf_counter() - t_start
    model.load_state_dict(best_state)
    model.eval()

    # Parameter count
    n_params = int(sum(p.numel() for p in model.parameters()))

    def _predict_batch(X_arr: np.ndarray) -> Dict[str, np.ndarray]:
        probs_list: List[np.ndarray] = []
        bs = 1024
        with torch.no_grad():
            for i in range(0, len(X_arr), bs):
                xb = torch.from_numpy(X_arr[i : i + bs].astype(np.float32)).to(device)
                pb = torch.sigmoid(model(xb)).cpu().numpy()
                probs_list.append(pb)
        scores = np.concatenate(probs_list) if probs_list else np.array([], dtype=np.float32)
        preds = (scores >= threshold).astype(np.int64)
        return {"y_pred": preds, "y_score": scores}

    record = evaluate_predictions(
        model_key=model_key,
        model_name=MODEL_DISPLAY_NAMES[model_key],
        y_true=y_test,
        predict_fn=_predict_batch,
        X_eval=X_test,
        training_time_sec=training_time_sec,
        dataset_name=dataset_meta.get("dataset_name", "unknown"),
        is_synthetic=bool(dataset_meta.get("is_synthetic", False)),
        split_strategy=dataset_meta.get("actual_split_strategy", "unknown"),
        extra_info={
            "device": dev_info["device"],
            "device_name": dev_info["device_name"],
            "n_parameters": n_params,
            "best_epoch": best_epoch,
            "epochs_completed": len(history["epoch"]),
            "hyperparameters": config,
            "history": history,
            "feature_count": input_dim,
            "selected_feature_names": dataset_meta.get("selected_feature_names", []),
        },
        compute_ci=True,
    )

    artifact_path: Optional[Path] = None
    if save_artifact:
        artifact_path = MODELS_DIR / f"{model_key}.pt"
        model.save_checkpoint(
            artifact_path,
            extra_metadata={
                "model_key": model_key,
                "model_name": MODEL_DISPLAY_NAMES[model_key],
                "trained_at": utc_now_iso(),
                "threshold": threshold,
                "feature_names": dataset_meta.get("selected_feature_names", []),
                "dataset_name": dataset_meta.get("dataset_name", "unknown"),
                "is_synthetic": bool(dataset_meta.get("is_synthetic", False)),
                "experiment_id": record["experiment_id"],
            },
        )
        write_json(
            MODELS_DIR / f"{model_key}_meta.json",
            {
                "model_key": model_key,
                "model_name": MODEL_DISPLAY_NAMES[model_key],
                "model_type": "pytorch",
                "artifact_path": str(artifact_path.name),
                "trained_at": utc_now_iso(),
                "threshold": threshold,
                "n_parameters": n_params,
                "feature_count": input_dim,
                "dataset_name": dataset_meta.get("dataset_name", "unknown"),
                "is_synthetic": bool(dataset_meta.get("is_synthetic", False)),
                "f1_score": record["metrics"]["f1_score"],
                "accuracy": record["metrics"]["accuracy"],
                "experiment_id": record["experiment_id"],
            },
        )

    if log_experiment:
        save_experiment(record)

    return {"record": record, "history": history, "artifact_path": str(artifact_path) if artifact_path else None}


def _train_sklearn_model(
    model_key: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: Dict[str, Any],
    dataset_meta: Dict[str, Any],
    progress_cb: Optional[ProgressCallback] = None,
    save_artifact: bool = True,
    log_experiment: bool = True,
) -> Dict[str, Any]:
    _set_seed(int(config.get("random_seed", RANDOM_SEED)))
    threshold = float(config.get("decision_threshold", 0.5))

    if progress_cb:
        progress_cb(
            {
                "status": "running",
                "progress": 0.15,
                "message": f"Training {MODEL_DISPLAY_NAMES[model_key]}...",
            }
        )

    t_start = time.perf_counter()
    if model_key == MODEL_RANDOM_FOREST:
        params = dict(DEFAULT_RF_CONFIG)
        params.update({k: v for k, v in config.items() if k in DEFAULT_RF_CONFIG})
        wrapper = RandomForestIDS(params=params)
        wrapper.fit(X_train, y_train)
        ext = "joblib"
    elif model_key == MODEL_XGBOOST:
        params = dict(DEFAULT_XGB_CONFIG)
        params.update({k: v for k, v in config.items() if k in DEFAULT_XGB_CONFIG})
        wrapper = XGBoostIDS(params=params)
        wrapper.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        ext = "joblib"
    else:
        raise ValueError(f"Unsupported classical model key: {model_key}")
    training_time_sec = time.perf_counter() - t_start

    if progress_cb:
        progress_cb(
            {
                "status": "running",
                "progress": 0.80,
                "message": f"Evaluating {MODEL_DISPLAY_NAMES[model_key]} on held-out test set...",
            }
        )

    def _predict_batch(X_arr: np.ndarray) -> Dict[str, np.ndarray]:
        scores = wrapper.predict_proba(X_arr)
        preds = (scores >= threshold).astype(np.int64)
        return {"y_pred": preds, "y_score": scores}

    feat_imp = wrapper.feature_importances()
    feature_names = dataset_meta.get("selected_feature_names", [])
    top_features: List[Dict[str, Any]] = []
    if feat_imp is not None and len(feat_imp) == len(feature_names):
        order = np.argsort(feat_imp)[::-1][:15]
        top_features = [
            {"feature": feature_names[int(i)], "importance": round(float(feat_imp[int(i)]), 6)}
            for i in order
        ]

    record = evaluate_predictions(
        model_key=model_key,
        model_name=MODEL_DISPLAY_NAMES[model_key],
        y_true=y_test,
        predict_fn=_predict_batch,
        X_eval=X_test,
        training_time_sec=training_time_sec,
        dataset_name=dataset_meta.get("dataset_name", "unknown"),
        is_synthetic=bool(dataset_meta.get("is_synthetic", False)),
        split_strategy=dataset_meta.get("actual_split_strategy", "unknown"),
        extra_info={
            "hyperparameters": wrapper.params,
            "feature_count": int(X_train.shape[1]),
            "top_features": top_features,
        },
        compute_ci=True,
    )

    artifact_path: Optional[Path] = None
    if save_artifact:
        artifact_path = MODELS_DIR / f"{model_key}.{ext}"
        wrapper.save(artifact_path)
        write_json(
            MODELS_DIR / f"{model_key}_meta.json",
            {
                "model_key": model_key,
                "model_name": MODEL_DISPLAY_NAMES[model_key],
                "model_type": "sklearn",
                "artifact_path": str(artifact_path.name),
                "trained_at": utc_now_iso(),
                "threshold": threshold,
                "feature_count": int(X_train.shape[1]),
                "dataset_name": dataset_meta.get("dataset_name", "unknown"),
                "is_synthetic": bool(dataset_meta.get("is_synthetic", False)),
                "f1_score": record["metrics"]["f1_score"],
                "accuracy": record["metrics"]["accuracy"],
                "experiment_id": record["experiment_id"],
            },
        )

    if log_experiment:
        save_experiment(record)

    return {"record": record, "history": None, "artifact_path": str(artifact_path) if artifact_path else None}


def train_and_evaluate(
    model_key: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: Optional[Dict[str, Any]] = None,
    dataset_meta: Optional[Dict[str, Any]] = None,
    progress_cb: Optional[ProgressCallback] = None,
    save_artifact: bool = True,
    log_experiment: bool = True,
) -> Dict[str, Any]:
    """Unified entrypoint to train, save, and evaluate any supported model."""
    cfg = dict(config or {})
    meta = dict(dataset_meta or {})

    if model_key in DEEP_LEARNING_MODELS:
        return _train_torch_model(
            model_key=model_key,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            config=cfg,
            dataset_meta=meta,
            progress_cb=progress_cb,
            save_artifact=save_artifact,
            log_experiment=log_experiment,
        )
    return _train_sklearn_model(
        model_key=model_key,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        config=cfg,
        dataset_meta=meta,
        progress_cb=progress_cb,
        save_artifact=save_artifact,
        log_experiment=log_experiment,
    )
