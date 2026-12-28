"""General helper utilities for persistence, memory tracking, and formatting."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil

from config import (
    EXPERIMENT_LOG_FILE,
    MODELS_DIR,
    PREDICTION_LOG_FILE,
    PREPROCESSORS_DIR,
)


def utc_now_iso() -> str:
    """Return current UTC timestamp as ISO-8601 string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_process_memory_mb() -> float:
    """Return current process RSS memory usage in megabytes."""
    try:
        process = psutil.Process(os.getpid())
        return round(process.memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        return 0.0


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def read_json(path: Path, default: Any = None) -> Any:
    """Read JSON file safely, returning default when missing or invalid."""
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return default


def write_json(path: Path, data: Any) -> None:
    """Write JSON atomically to avoid corrupt files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_json_default)
    tmp_path.replace(path)


def load_experiments() -> List[Dict[str, Any]]:
    """Load persisted experiment records."""
    data = read_json(EXPERIMENT_LOG_FILE, default=[])
    return data if isinstance(data, list) else []


def save_experiment(record: Dict[str, Any]) -> None:
    """Append an experiment evaluation record to the persistent JSON log."""
    records = load_experiments()
    records.append(record)
    write_json(EXPERIMENT_LOG_FILE, records)


def clear_experiments() -> None:
    """Clear experiment history JSON."""
    write_json(EXPERIMENT_LOG_FILE, [])


def get_latest_by_model(experiments: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Dict[str, Any]]:
    """Return the most recent experiment record per model_key."""
    if experiments is None:
        experiments = load_experiments()
    latest: Dict[str, Dict[str, Any]] = {}
    for rec in experiments:
        key = rec.get("model_key")
        if key:
            latest[key] = rec
    return latest


def load_prediction_history() -> List[Dict[str, Any]]:
    """Load persisted manual/batch prediction history."""
    data = read_json(PREDICTION_LOG_FILE, default=[])
    return data if isinstance(data, list) else []


def append_prediction_history(entry: Dict[str, Any], max_entries: int = 500) -> None:
    """Append a prediction log entry while bounding file size."""
    history = load_prediction_history()
    history.append(entry)
    if len(history) > max_entries:
        history = history[-max_entries:]
    write_json(PREDICTION_LOG_FILE, history)


def list_saved_models() -> List[Dict[str, Any]]:
    """List saved model metadata files in artifacts/models/."""
    models: List[Dict[str, Any]] = []
    if not MODELS_DIR.exists():
        return models
    for meta_path in sorted(MODELS_DIR.glob("*_meta.json"), reverse=True):
        meta = read_json(meta_path, default={})
        if not meta:
            continue
        artifact_path = Path(meta.get("artifact_path", ""))
        if not artifact_path.is_absolute():
            artifact_path = MODELS_DIR / artifact_path.name
        meta["meta_path"] = str(meta_path)
        meta["exists"] = artifact_path.exists()
        models.append(meta)
    return models


def list_saved_preprocessors() -> List[Path]:
    """List saved preprocessor artifact paths."""
    if not PREPROCESSORS_DIR.exists():
        return []
    return sorted(PREPROCESSORS_DIR.glob("*.joblib"), reverse=True)


def get_device_info() -> Dict[str, Any]:
    """Detect PyTorch & CUDA availability without crashing if torch is absent."""
    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        device_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
        return {
            "torch_available": True,
            "torch_version": torch.__version__,
            "cuda_available": cuda_ok,
            "device": "cuda" if cuda_ok else "cpu",
            "device_name": device_name,
        }
    except ImportError:
        return {
            "torch_available": False,
            "torch_version": None,
            "cuda_available": False,
            "device": "cpu",
            "device_name": "PyTorch not installed",
        }


def is_xgboost_available() -> bool:
    """Return True if xgboost can be imported."""
    try:
        import xgboost  # noqa: F401

        return True
    except ImportError:
        return False


def format_bytes(num_bytes: float) -> str:
    """Format bytes into human-readable string."""
    for unit in ("B", "KB", "MB", "GB"):
        if abs(num_bytes) < 1024.0:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} TB"


def format_duration(seconds: Optional[float]) -> str:
    """Format duration in seconds cleanly."""
    if seconds is None:
        return "N/A"
    if seconds < 1.0:
        return f"{seconds * 1000:.1f} ms"
    if seconds < 60.0:
        return f"{seconds:.2f} s"
    mins, secs = divmod(seconds, 60.0)
    return f"{int(mins)}m {secs:.1f}s"
