"""Tests for dataset loading, normalization, and leakage-free preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import SYNTHETIC_DATASET_NAME
from src.data.dataset_analysis import analyze_dataset
from src.data.loader import (
    detect_label_column,
    generate_synthetic_cicids_sample,
    normalize_column_name,
)
from src.data.preprocessing import (
    PreprocessingConfig,
    TabularPreprocessor,
    convert_to_binary_labels,
    run_preprocessing_pipeline,
)


def test_normalize_column_name():
    assert normalize_column_name("  Flow Bytes/s  ") == "flow_bytes_s"
    assert normalize_column_name("\ufeffDst Port") == "dst_port"


def test_detect_label_column():
    df = pd.DataFrame({"dst_port": [80], "flow_duration": [100], "label": ["Benign"]})
    assert detect_label_column(df) == "label"


def test_convert_to_binary_labels_preserves_unknown_attacks():
    s = pd.Series(["Benign", "BENIGN", "DoS-Hulk", "MysteryZeroDayAttack", "normal"])
    y, raw_counts = convert_to_binary_labels(s)
    assert y.tolist() == [0, 0, 1, 1, 0]
    assert "MysteryZeroDayAttack" in raw_counts
    assert raw_counts["MysteryZeroDayAttack"] == 1


def test_analyze_dataset_counts():
    df = generate_synthetic_cicids_sample(n_samples=300, attack_ratio=0.4, random_seed=7)
    stats = analyze_dataset(df, label_column="label")
    assert stats["total_records"] >= 300
    assert stats["benign_count"] > 0
    assert stats["attack_count"] > 0
    assert stats["total_missing"] >= 1
    assert stats["total_infinite"] >= 1


def test_preprocessing_no_leakage_and_save_load(tmp_path):
    df = generate_synthetic_cicids_sample(n_samples=400, attack_ratio=0.35, random_seed=11)
    cfg = PreprocessingConfig(
        label_column="label",
        split_strategy="group",
        group_column="source_file",
        test_size=0.2,
        val_size=0.2,
        scaler_type="standard",
        feature_selection="f_classif",
        top_k_features=12,
        dataset_name=SYNTHETIC_DATASET_NAME,
    )
    out = run_preprocessing_pipeline(df, cfg, save_artifacts=False)
    assert out["X_train"].shape[1] == 12
    assert out["X_val"].shape[1] == 12
    assert out["X_test"].shape[1] == 12
    assert np.isfinite(out["X_train"]).all()
    assert np.isfinite(out["X_val"]).all()
    assert np.isfinite(out["X_test"]).all()
    assert out["metadata"]["is_synthetic"] is True
    assert out["metadata"]["splits"]["train"]["size"] + out["metadata"]["splits"]["val"]["size"] + out["metadata"]["splits"]["test"]["size"] == out["metadata"]["clean_rows"]

    # Save & reload preprocessor round-trip
    prep_file = tmp_path / "prep.joblib"
    prep: TabularPreprocessor = out["preprocessor"]
    prep.save(prep_file)
    reloaded = TabularPreprocessor.load(prep_file)
    sample_X = df.drop(columns=["label"]).head(5)
    transformed = reloaded.transform(sample_X)
    assert transformed.shape == (5, 12)
    assert np.isfinite(transformed).all()


def test_preprocessing_scaler_fit_only_on_train():
    # Construct dataset where test rows have extreme outlier value;
    # train mean must remain unaffected.
    rng = np.random.default_rng(0)
    n = 120
    df = pd.DataFrame(
        {
            "f1": rng.normal(loc=10.0, scale=1.0, size=n),
            "f2": rng.normal(loc=0.0, scale=2.0, size=n),
            "timestamp": pd.date_range("2020-01-01", periods=n, freq="min"),
            "label": ["Benign"] * 60 + ["Attack"] * 60,
        }
    )
    # Sort so tail (test split) gets massive outlier
    df.loc[n - 10 :, "f1"] = 1_000_000.0
    cfg = PreprocessingConfig(
        label_column="label",
        split_strategy="time",
        time_column="timestamp",
        test_size=0.2,
        val_size=0.15,
        scaler_type="standard",
        feature_selection="none",
    )
    out = run_preprocessing_pipeline(df, cfg, save_artifacts=False)
    prep: TabularPreprocessor = out["preprocessor"]
    train_mean_f1 = float(prep.scaler.mean_[0])
    assert abs(train_mean_f1 - 10.0) < 2.0
