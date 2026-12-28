"""Unified evaluation harness measuring detection quality and runtime efficiency."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional

import numpy as np

from src.utils.helpers import get_process_memory_mb, utc_now_iso
from src.utils.metrics import (
    bootstrap_confidence_interval,
    compute_binary_metrics,
    compute_curve_data,
)


def evaluate_predictions(
    model_key: str,
    model_name: str,
    y_true: np.ndarray,
    predict_fn: Callable[[np.ndarray], Dict[str, np.ndarray]],
    X_eval: np.ndarray,
    training_time_sec: Optional[float] = None,
    dataset_name: str = "unknown",
    is_synthetic: bool = False,
    split_strategy: str = "unknown",
    extra_info: Optional[Dict[str, Any]] = None,
    compute_ci: bool = False,
    repeat_timing: int = 1,
) -> Dict[str, Any]:
    """Run timed inference on X_eval and build a standardized experiment record.

    predict_fn(X) must return a dict with:
        - "y_pred": int array of shape (N,)
        - "y_score": float array of shape (N,) (probability of ATTACK, or NaN if unavailable)
    """
    mem_before = get_process_memory_mb()
    y_pred = None
    y_score = None

    total_time = 0.0
    runs = max(1, int(repeat_timing))
    for _ in range(runs):
        t0 = time.perf_counter()
        out = predict_fn(X_eval)
        total_time += time.perf_counter() - t0
        y_pred = np.asarray(out["y_pred"]).astype(int).ravel()
        y_score = out.get("y_score")
        if y_score is not None:
            y_score = np.asarray(y_score, dtype=float).ravel()

    avg_inference_sec = total_time / runs
    mem_after = get_process_memory_mb()
    n_samples = int(len(X_eval))
    latency_ms_per_sample = (avg_inference_sec * 1000.0 / n_samples) if n_samples > 0 else 0.0
    throughput_samples_sec = (n_samples / avg_inference_sec) if avg_inference_sec > 0 else 0.0

    metrics = compute_binary_metrics(y_true, y_pred, y_score)
    curves = (
        compute_curve_data(y_true, y_score)
        if y_score is not None and np.any(np.isfinite(y_score))
        else {"roc_fpr": [], "roc_tpr": [], "pr_precision": [], "pr_recall": []}
    )

    ci_info: Dict[str, Any] = {}
    if compute_ci and n_samples >= 20:
        mean_f1, low_f1, high_f1 = bootstrap_confidence_interval(
            y_true, y_pred, metric="f1", n_bootstrap=300
        )
        ci_info["f1_95_ci"] = [round(low_f1, 4), round(high_f1, 4)]
        ci_info["f1_bootstrap_mean"] = round(mean_f1, 4)

    record: Dict[str, Any] = {
        "experiment_id": f"{model_key}_{int(time.time() * 1000)}",
        "timestamp": utc_now_iso(),
        "model_key": model_key,
        "model_name": model_name,
        "dataset_name": dataset_name,
        "is_synthetic": bool(is_synthetic),
        "split_strategy": split_strategy,
        "input_representation": "tabular_numeric" if model_key not in {"gemma", "llama3"} else "structured_text_prompt",
        "metrics": metrics,
        "confidence_intervals": ci_info,
        "curves": curves,
        "efficiency": {
            "training_time_sec": round(float(training_time_sec), 4) if training_time_sec is not None else None,
            "inference_total_sec": round(float(avg_inference_sec), 6),
            "inference_latency_ms": round(float(latency_ms_per_sample), 6),
            "throughput_samples_sec": round(float(throughput_samples_sec), 2),
            "memory_rss_mb": mem_after,
            "memory_delta_mb": round(max(0.0, mem_after - mem_before), 2),
        },
        "extra": extra_info or {},
    }
    return record
