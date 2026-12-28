"""Centralized configuration for the Network Intrusion Detection project."""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (relative to project root — no hardcoded absolute paths)
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent

DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

ARTIFACTS_DIR: Path = BASE_DIR / "artifacts"
MODELS_DIR: Path = ARTIFACTS_DIR / "models"
PREPROCESSORS_DIR: Path = ARTIFACTS_DIR / "preprocessors"
RESULTS_DIR: Path = ARTIFACTS_DIR / "results"
LOGS_DIR: Path = ARTIFACTS_DIR / "logs"

EXPERIMENT_LOG_FILE: Path = RESULTS_DIR / "experiments.json"
PREDICTION_LOG_FILE: Path = RESULTS_DIR / "prediction_history.json"
LATEST_DATASET_META_FILE: Path = PROCESSED_DATA_DIR / "dataset_metadata.json"

for _dir in (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    PREPROCESSORS_DIR,
    RESULTS_DIR,
    LOGS_DIR,
):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Project Metadata
# ---------------------------------------------------------------------------
PROJECT_TITLE = "JARVIS – Intelligent Network Intrusion Detection System"
PROJECT_SUBTITLE = (
    "JARVIS (Custom Feature-Attention Neural Network): "
    "A Comparative Evaluation Against Baseline ML Models, Gemma, and Llama 3"
)
APP_VERSION = "0.7.0"

# ---------------------------------------------------------------------------
# Dataset & Preprocessing Defaults (CICIDS2018-oriented)
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

CANDIDATE_LABEL_COLUMNS = [
    "label",
    "attack",
    "attack_cat",
    "class",
    "target",
    "category",
    "traffic_type",
]

BENIGN_LABEL_VALUES = {
    "benign",
    "normal",
    "0",
    "legitimate",
    "clean",
}

CANDIDATE_GROUP_COLUMNS = [
    "timestamp",
    "date",
    "day",
    "session_id",
    "source_file",
    "flow_id",
    "src_ip",
    "dst_ip",
]

CANDIDATE_TIMESTAMP_COLUMNS = [
    "timestamp",
    "time",
    "date",
    "start_time",
    "flow_start",
]

# Columns often dropped as identifiers or leakage sources if present
DEFAULT_DROP_IDENTIFIER_COLUMNS = [
    "flow_id",
    "src_ip",
    "dst_ip",
    "source_ip",
    "destination_ip",
    "timestamp",
    "source_file",
]

DEFAULT_TEST_SIZE = 0.20
DEFAULT_VAL_SIZE = 0.15  # fraction of total dataset
DEFAULT_SCALER = "standard"  # "standard" or "robust" or "minmax"
DEFAULT_FEATURE_SELECTION = "none"  # "none", "variance", "mutual_info", "f_classif"
DEFAULT_TOP_K_FEATURES = 40

# ---------------------------------------------------------------------------
# Model Keys & Display Names
# ---------------------------------------------------------------------------
MODEL_CUSTOM_ATTENTION = "custom_attention_mlp"
MODEL_BASELINE_MLP = "baseline_mlp"
MODEL_TABULAR_CNN = "tabular_cnn"
MODEL_RANDOM_FOREST = "random_forest"
MODEL_XGBOOST = "xgboost"
MODEL_GEMMA = "gemma"
MODEL_LLAMA3 = "llama3"

MODEL_DISPLAY_NAMES = {
    MODEL_CUSTOM_ATTENTION: "JARVIS",
    MODEL_BASELINE_MLP: "Baseline Standard MLP",
    MODEL_TABULAR_CNN: "Experimental 1D-CNN",
    MODEL_RANDOM_FOREST: "Random Forest",
    MODEL_XGBOOST: "XGBoost",
    MODEL_GEMMA: "Gemma (Ollama)",
    MODEL_LLAMA3: "Llama 3 (Ollama)",
}

TRAINABLE_MODELS = [
    MODEL_CUSTOM_ATTENTION,
    MODEL_BASELINE_MLP,
    MODEL_TABULAR_CNN,
    MODEL_RANDOM_FOREST,
    MODEL_XGBOOST,
]

DEEP_LEARNING_MODELS = {
    MODEL_CUSTOM_ATTENTION,
    MODEL_BASELINE_MLP,
    MODEL_TABULAR_CNN,
}

# Default Hyperparameters
DEFAULT_NN_CONFIG = {
    "hidden_dims": [256, 128, 64],
    "projection_dim": 128,
    "attention_dim": 64,
    "dropout": 0.3,
    "activation": "gelu",
    "use_batch_norm": True,
    "epochs": 25,
    "batch_size": 256,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "early_stopping_patience": 6,
    "use_class_weight": True,
    "decision_threshold": 0.5,
}

DEFAULT_CNN_CONFIG = {
    "channels": [32, 64],
    "kernel_size": 3,
    "fc_dim": 64,
    "dropout": 0.3,
    "epochs": 25,
    "batch_size": 256,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "early_stopping_patience": 6,
    "use_class_weight": True,
    "decision_threshold": 0.5,
}

DEFAULT_RF_CONFIG = {
    "n_estimators": 200,
    "max_depth": 20,
    "min_samples_split": 4,
    "min_samples_leaf": 2,
    "class_weight": "balanced",
    "n_jobs": -1,
    "random_state": RANDOM_SEED,
}

DEFAULT_XGB_CONFIG = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.08,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "eval_metric": "logloss",
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

# ---------------------------------------------------------------------------
# Ollama / LLM Integration Defaults
# ---------------------------------------------------------------------------
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_REQUEST_TIMEOUT = 120  # seconds

DEFAULT_GEMMA_MODELS = ["gemma3:4b", "gemma2:2b", "gemma2:9b", "gemma:2b", "gemma:7b"]
DEFAULT_LLAMA_MODELS = ["llama3.2:3b", "llama3.1:8b", "llama3:8b", "llama3:latest"]

FEW_SHOT_OPTIONS = [0, 1, 3, 5]
DEFAULT_MAX_TEXT_FEATURES = 20

# Synthetic CICIDS2018-like schema (STRICTLY for software testing, never research claims)
SYNTHETIC_DATASET_NAME = "SYNTHETIC_TEST_ONLY"
