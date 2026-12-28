"""Streamlit caching layer for fast page navigation without stale results.

Rules followed:
- Dataset reads, metadata reads, and experiment reads use @st.cache_data keyed by file mtime.
- Loaded model/preprocessor objects use @st.cache_resource keyed by artifact & preprocessor mtime.
- Training and user-specific predictions are NEVER cached.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from config import (
    EXPERIMENT_LOG_FILE,
    LATEST_DATASET_META_FILE,
    MODELS_DIR,
    PREDICTION_LOG_FILE,
    PREPROCESSORS_DIR,
    PROCESSED_DATA_DIR,
)
from src.data.loader import load_csv_files
from src.data.preprocessing import TabularPreprocessor, load_llm_pools
from src.inference.predictor import IntrusionPredictor
from src.llm.ollama_client import OllamaClient
from src.utils.helpers import (
    get_device_info,
    is_xgboost_available,
    list_saved_models,
    read_json,
)


def _file_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime if path.exists() else -1.0
    except OSError:
        return -1.0


@st.cache_data(show_spinner=False)
def cached_read_json(path_str: str, mtime: float) -> Any:
    return read_json(Path(path_str))


def get_dataset_metadata() -> Optional[Dict[str, Any]]:
    mtime = _file_mtime(LATEST_DATASET_META_FILE)
    if mtime < 0:
        return None
    return cached_read_json(str(LATEST_DATASET_META_FILE), mtime)


def get_experiments_cached() -> List[Dict[str, Any]]:
    mtime = _file_mtime(EXPERIMENT_LOG_FILE)
    if mtime < 0:
        return []
    data = cached_read_json(str(EXPERIMENT_LOG_FILE), mtime)
    return data if isinstance(data, list) else []


def get_prediction_history_cached() -> List[Dict[str, Any]]:
    mtime = _file_mtime(PREDICTION_LOG_FILE)
    if mtime < 0:
        return []
    data = cached_read_json(str(PREDICTION_LOG_FILE), mtime)
    return data if isinstance(data, list) else []


@st.cache_data(show_spinner=False)
def cached_saved_models_signature(sig: Tuple[Tuple[str, float], ...]) -> List[Dict[str, Any]]:
    return list_saved_models()


def get_saved_models_cached() -> List[Dict[str, Any]]:
    sig = tuple(
        sorted((p.name, _file_mtime(p)) for p in MODELS_DIR.glob("*_meta.json"))
    ) if MODELS_DIR.exists() else ()
    return cached_saved_models_signature(sig)


@st.cache_data(show_spinner=False)
def cached_load_csv_bytes(file_tuples: Tuple[Tuple[str, bytes], ...], max_rows: Optional[int]) -> Tuple[pd.DataFrame, List[str]]:
    """Cache parsing of identical uploaded CSV files across UI reruns."""
    import io

    sources = [io.BytesIO(raw) for _, raw in file_tuples]
    names = [name for name, _ in file_tuples]
    return load_csv_files(sources, names=names, max_rows_per_file=max_rows)


@st.cache_data(show_spinner=False)
def cached_load_local_csvs(path_mtime_sig: Tuple[Tuple[str, float], ...], max_rows: Optional[int]) -> Tuple[pd.DataFrame, List[str]]:
    paths = [Path(p) for p, _ in path_mtime_sig]
    return load_csv_files(paths, max_rows_per_file=max_rows)


@st.cache_data(show_spinner=False)
def cached_load_processed_arrays(arrays_path_str: str, mtime: float) -> Dict[str, Any]:
    import numpy as np

    with np.load(arrays_path_str) as data:
        return {
            "X_train": data["X_train"],
            "y_train": data["y_train"],
            "X_val": data["X_val"],
            "y_val": data["y_val"],
            "X_test": data["X_test"],
            "y_test": data["y_test"],
        }


def get_processed_dataset_cached() -> Optional[Dict[str, Any]]:
    arrays_path = PROCESSED_DATA_DIR / "latest_splits.npz"
    arr_mtime = _file_mtime(arrays_path)
    meta = get_dataset_metadata()
    if arr_mtime < 0 or not meta:
        return None
    arrays = cached_load_processed_arrays(str(arrays_path), arr_mtime)
    return {**arrays, "metadata": meta}


@st.cache_data(show_spinner=False)
def cached_llm_pools(tr_mtime: float, te_mtime: float) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    return load_llm_pools()


def get_llm_pools_cached() -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    tr_mtime = _file_mtime(PROCESSED_DATA_DIR / "llm_train_pool.csv")
    te_mtime = _file_mtime(PROCESSED_DATA_DIR / "llm_test_pool.csv")
    if tr_mtime < 0 or te_mtime < 0:
        return None, None
    return cached_llm_pools(tr_mtime, te_mtime)


@st.cache_resource(show_spinner=False)
def _load_predictor_resource(
    model_key: str,
    model_meta_mtime: float,
    prep_mtime: float,
) -> IntrusionPredictor:
    prep_path = PREPROCESSORS_DIR / "latest_preprocessor.joblib"
    return IntrusionPredictor.load(model_key, preprocessor_path=prep_path)


def get_predictor_cached(model_key: str) -> IntrusionPredictor:
    """Return a cached IntrusionPredictor invalidated whenever artifacts change."""
    meta_mtime = _file_mtime(MODELS_DIR / f"{model_key}_meta.json")
    prep_mtime = _file_mtime(PREPROCESSORS_DIR / "latest_preprocessor.joblib")
    return _load_predictor_resource(model_key, meta_mtime, prep_mtime)


@st.cache_data(ttl=15, show_spinner=False)
def get_ollama_status_cached(base_url: str) -> Dict[str, Any]:
    """Short-TTL Ollama probe so page navigation stays snappy."""
    return OllamaClient(base_url=base_url).check_connection()


@st.cache_resource(show_spinner=False)
def get_runtime_capabilities() -> Dict[str, Any]:
    """Detect PyTorch/CUDA/XGBoost once per server session."""
    return {
        "device": get_device_info(),
        "xgboost": is_xgboost_available(),
    }


def get_preprocessor_cached() -> Optional[TabularPreprocessor]:
    prep_path = PREPROCESSORS_DIR / "latest_preprocessor.joblib"
    mtime = _file_mtime(prep_path)
    if mtime < 0:
        return None
    return _load_prep_resource(str(prep_path), mtime)


@st.cache_resource(show_spinner=False)
def _load_prep_resource(path_str: str, mtime: float) -> TabularPreprocessor:
    return TabularPreprocessor.load(Path(path_str))
