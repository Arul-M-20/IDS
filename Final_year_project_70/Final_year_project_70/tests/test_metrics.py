"""Tests for evaluation metrics and confidence intervals."""

from __future__ import annotations

import numpy as np

from src.utils.metrics import (
    bootstrap_confidence_interval,
    compute_binary_metrics,
    compute_curve_data,
)


def test_binary_metrics_exact_values():
    # TN=3, FP=1, FN=1, TP=3
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    y_score = np.array([0.1, 0.2, 0.3, 0.7, 0.4, 0.8, 0.9, 0.95])
    m = compute_binary_metrics(y_true, y_pred, y_score)
    assert m["confusion_matrix"] == {"tn": 3, "fp": 1, "fn": 1, "tp": 3}
    assert np.isclose(m["accuracy"], 0.75)
    assert np.isclose(m["precision"], 0.75)
    assert np.isclose(m["recall"], 0.75)
    assert np.isclose(m["f1_score"], 0.75)
    assert np.isclose(m["fpr"], 0.25)
    assert np.isclose(m["tpr"], 0.75)
    assert m["roc_auc"] is not None and m["roc_auc"] > 0.8
    assert m["pr_auc"] is not None and m["pr_auc"] > 0.8


def test_binary_metrics_single_class_edge_case():
    y_true = np.array([0, 0, 0, 0])
    y_pred = np.array([0, 0, 0, 0])
    y_score = np.array([0.1, 0.2, 0.1, 0.05])
    m = compute_binary_metrics(y_true, y_pred, y_score)
    assert m["accuracy"] == 1.0
    assert m["roc_auc"] is None
    assert m["pr_auc"] is None


def test_curve_data_and_bootstrap_ci():
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1] * 3)
    y_pred = y_true.copy()
    y_pred[0] = 1
    y_score = np.where(y_true == 1, 0.85, 0.15)
    curves = compute_curve_data(y_true, y_score)
    assert len(curves["roc_fpr"]) > 0
    assert len(curves["pr_precision"]) > 0
    mean_f1, low, high = bootstrap_confidence_interval(y_true, y_pred, metric="f1", n_bootstrap=100)
    assert 0.0 <= low <= mean_f1 <= high <= 1.0
