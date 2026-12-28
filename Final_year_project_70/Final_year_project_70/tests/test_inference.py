"""End-to-end training -> saving -> loading -> inference pipeline test."""

from __future__ import annotations

import pandas as pd

from config import MODEL_CUSTOM_ATTENTION, MODEL_RANDOM_FOREST, SYNTHETIC_DATASET_NAME
from src.data.loader import generate_synthetic_cicids_sample
from src.data.preprocessing import PreprocessingConfig, run_preprocessing_pipeline
from src.inference.predictor import IntrusionPredictor
from src.training.trainer import train_and_evaluate


def test_end_to_end_train_and_inference(tmp_path, monkeypatch):
    import src.data.preprocessing as prep_mod
    import src.inference.predictor as pred_mod
    import src.training.trainer as trainer_mod

    models_dir = tmp_path / "models"
    prep_dir = tmp_path / "preprocessors"
    proc_dir = tmp_path / "processed"
    models_dir.mkdir()
    prep_dir.mkdir()
    proc_dir.mkdir()

    monkeypatch.setattr(prep_mod, "PREPROCESSORS_DIR", prep_dir)
    monkeypatch.setattr(prep_mod, "PROCESSED_DATA_DIR", proc_dir)
    monkeypatch.setattr(prep_mod, "LATEST_DATASET_META_FILE", proc_dir / "dataset_metadata.json")
    monkeypatch.setattr(trainer_mod, "MODELS_DIR", models_dir)
    monkeypatch.setattr(pred_mod, "MODELS_DIR", models_dir)
    monkeypatch.setattr(pred_mod, "PREPROCESSORS_DIR", prep_dir)

    df = generate_synthetic_cicids_sample(n_samples=350, attack_ratio=0.4, random_seed=99)
    cfg = PreprocessingConfig(
        label_column="label",
        split_strategy="stratified",
        test_size=0.2,
        val_size=0.2,
        scaler_type="standard",
        feature_selection="f_classif",
        top_k_features=12,
        dataset_name=SYNTHETIC_DATASET_NAME,
    )
    proc = run_preprocessing_pipeline(df, cfg, save_artifacts=True)

    # Train custom Feature-Attention MLP (3 quick epochs)
    out_nn = train_and_evaluate(
        model_key=MODEL_CUSTOM_ATTENTION,
        X_train=proc["X_train"],
        y_train=proc["y_train"],
        X_val=proc["X_val"],
        y_val=proc["y_val"],
        X_test=proc["X_test"],
        y_test=proc["y_test"],
        config={"epochs": 3, "batch_size": 64, "hidden_dims": [32, 16], "projection_dim": 24, "attention_dim": 12},
        dataset_meta=proc["metadata"],
        save_artifact=True,
        log_experiment=False,
    )
    assert out_nn["record"]["metrics"]["n_samples"] == len(proc["y_test"])

    # Load and run single + batch inference with attention weights
    predictor = IntrusionPredictor.load(MODEL_CUSTOM_ATTENTION)
    sample_row = df.drop(columns=["label"]).iloc[0].to_dict()
    single = predictor.predict_single(sample_row, log_history=False)
    assert single["prediction"] in {"BENIGN", "ATTACK"}
    assert 0.0 <= single["confidence"] <= 1.0
    assert len(single["top_attention_features"]) > 0

    batch = predictor.predict_dataframe(df.drop(columns=["label"]).head(15), log_history=False)
    assert batch["n_records"] == 15
    assert batch["benign_count"] + batch["attack_count"] == 15

    # Train Random Forest and run batch inference
    train_and_evaluate(
        model_key=MODEL_RANDOM_FOREST,
        X_train=proc["X_train"],
        y_train=proc["y_train"],
        X_val=proc["X_val"],
        y_val=proc["y_val"],
        X_test=proc["X_test"],
        y_test=proc["y_test"],
        config={"n_estimators": 20, "max_depth": 6},
        dataset_meta=proc["metadata"],
        save_artifact=True,
        log_experiment=False,
    )
    rf_pred = IntrusionPredictor.load(MODEL_RANDOM_FOREST)
    rf_batch = rf_pred.predict_dataframe(pd.DataFrame(df.drop(columns=["label"]).head(10)), log_history=False)
    assert rf_batch["n_records"] == 10
