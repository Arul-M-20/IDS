"""Evaluation metrics for binary (and future multiclass) intrusion detection."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute comprehensive binary classification metrics.

    Positive class (1) represents ATTACK; negative class (0) represents BENIGN.
    Handles single-class edge cases gracefully without fabricating scores.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()

    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError(
            f"Length mismatch: y_true has {y_true.shape[0]} rows, y_pred has {y_pred.shape[0]}."
        )
    if y_true.shape[0] == 0:
        raise ValueError("Cannot compute metrics on an empty array.")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    accuracy = float(accuracy_score(y_true, y_pred))
    balanced_acc = float(balanced_accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    tnr = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    try:
        mcc = float(matthews_corrcoef(y_true, y_pred))
    except Exception:
        mcc = 0.0

    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None
    if y_score is not None:
        y_score_arr = np.asarray(y_score, dtype=float).ravel()
        valid_mask = np.isfinite(y_score_arr)
        if np.any(valid_mask) and len(np.unique(y_true[valid_mask])) == 2:
            try:
                roc_auc = float(roc_auc_score(y_true[valid_mask], y_score_arr[valid_mask]))
            except ValueError:
                roc_auc = None
            try:
                pr_auc = float(
                    average_precision_score(y_true[valid_mask], y_score_arr[valid_mask])
                )
            except ValueError:
                pr_auc = None

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["BENIGN", "ATTACK"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "n_samples": int(len(y_true)),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "mcc": mcc,
        "tpr": tpr,
        "fpr": fpr,
        "tnr": tnr,
        "fnr": fnr,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "classification_report": report_dict,
    }


def compute_curve_data(
    y_true: np.ndarray,
    y_score: np.ndarray,
    max_points: int = 300,
) -> Dict[str, List[float]]:
    """Compute ROC and Precision-Recall curves, downsampled for fast plotting/JSON storage."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_score = np.asarray(y_score, dtype=float).ravel()
    valid = np.isfinite(y_score)
    y_true = y_true[valid]
    y_score = y_score[valid]

    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return {"roc_fpr": [], "roc_tpr": [], "pr_precision": [], "pr_recall": []}

    fpr, tpr, _ = roc_curve(y_true, y_score)
    pr_prec, pr_rec, _ = precision_recall_curve(y_true, y_score)

    def _downsample(arr: np.ndarray) -> List[float]:
        if len(arr) <= max_points:
            return [round(float(x), 6) for x in arr]
        idx = np.linspace(0, len(arr) - 1, max_points, dtype=int)
        return [round(float(x), 6) for x in arr[idx]]

    return {
        "roc_fpr": _downsample(fpr),
        "roc_tpr": _downsample(tpr),
        "pr_precision": _downsample(pr_prec),
        "pr_recall": _downsample(pr_rec),
    }


def bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: str = "f1",
    n_bootstrap: int = 500,
    confidence: float = 0.95,
    random_seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute bootstrap point estimate and confidence interval (mean, low, high)."""
    rng = np.random.default_rng(random_seed)
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0, 0.0

    metric_fn = {
        "accuracy": lambda yt, yp: accuracy_score(yt, yp),
        "precision": lambda yt, yp: precision_score(yt, yp, zero_division=0),
        "recall": lambda yt, yp: recall_score(yt, yp, zero_division=0),
        "f1": lambda yt, yp: f1_score(yt, yp, zero_division=0),
    }.get(metric)
    if metric_fn is None:
        raise ValueError(f"Unsupported metric for CI: {metric}")

    scores = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        scores[i] = metric_fn(y_true[idx], y_pred[idx])

    alpha = 1.0 - confidence
    low = float(np.percentile(scores, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(scores, 100.0 * (1.0 - alpha / 2.0)))
    return float(np.mean(scores)), low, high
