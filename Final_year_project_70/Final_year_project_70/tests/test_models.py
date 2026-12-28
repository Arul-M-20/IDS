"""Tests for custom PyTorch models and classical ML baselines."""

from __future__ import annotations

import numpy as np
import torch

from src.models.baseline_mlp import StandardMLP
from src.models.cnn_model import Tabular1DCNN
from src.models.custom_attention_model import FeatureAttentionMLP
from src.models.random_forest import RandomForestIDS
from src.utils.helpers import is_xgboost_available


def test_feature_attention_mlp_forward_and_checkpoint(tmp_path):
    torch.manual_seed(0)
    model = FeatureAttentionMLP(
        input_dim=16,
        hidden_dims=[64, 32],
        projection_dim=48,
        attention_dim=24,
        dropout=0.2,
        activation="gelu",
    )
    x = torch.randn(10, 16)
    logits, attn = model(x, return_attention=True)
    assert logits.shape == (10,)
    assert attn["raw_attention"].shape == (10, 16)
    assert attn["projection_attention"].shape == (10, 48)
    probs = model.predict_proba(x)
    assert probs.shape == (10,)
    assert torch.all((probs >= 0.0) & (probs <= 1.0))

    ckpt = tmp_path / "attn.pt"
    model.save_checkpoint(ckpt, extra_metadata={"test": True})
    loaded, meta = FeatureAttentionMLP.load_checkpoint(ckpt)
    assert meta["test"] is True
    assert torch.allclose(model.predict_proba(x), loaded.predict_proba(x), atol=1e-5)


def test_baseline_mlp_forward_and_checkpoint(tmp_path):
    model = StandardMLP(input_dim=16, hidden_dims=[64, 32], dropout=0.2)
    x = torch.randn(8, 16)
    probs = model.predict_proba(x)
    assert probs.shape == (8,)
    ckpt = tmp_path / "mlp.pt"
    model.save_checkpoint(ckpt)
    loaded, _ = StandardMLP.load_checkpoint(ckpt)
    assert torch.allclose(probs, loaded.predict_proba(x), atol=1e-5)


def test_tabular_cnn_forward_and_checkpoint(tmp_path):
    model = Tabular1DCNN(input_dim=16, channels=[16, 32], kernel_size=3, fc_dim=24)
    x = torch.randn(8, 16)
    probs = model.predict_proba(x)
    assert probs.shape == (8,)
    ckpt = tmp_path / "cnn.pt"
    model.save_checkpoint(ckpt)
    loaded, _ = Tabular1DCNN.load_checkpoint(ckpt)
    assert torch.allclose(probs, loaded.predict_proba(x), atol=1e-5)


def test_random_forest_fit_save_load(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 10)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)
    rf = RandomForestIDS(params={"n_estimators": 20, "max_depth": 5, "random_state": 42})
    rf.fit(X, y)
    probs = rf.predict_proba(X[:10])
    assert probs.shape == (10,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    path = tmp_path / "rf.joblib"
    rf.save(path)
    loaded = RandomForestIDS.load(path)
    assert np.allclose(probs, loaded.predict_proba(X[:10]))


def test_xgboost_fit_save_load(tmp_path):
    if not is_xgboost_available():
        return
    from src.models.xgboost_model import XGBoostIDS

    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 10)).astype(np.float32)
    y = (X[:, 0] - X[:, 1] > 0).astype(np.int64)
    xgb = XGBoostIDS(params={"n_estimators": 20, "max_depth": 3, "learning_rate": 0.1})
    xgb.fit(X[:90], y[:90], X_val=X[90:], y_val=y[90:])
    probs = xgb.predict_proba(X[:10])
    assert probs.shape == (10,)
    path = tmp_path / "xgb.joblib"
    xgb.save(path)
    loaded = XGBoostIDS.load(path)
    assert np.allclose(probs, loaded.predict_proba(X[:10]))
