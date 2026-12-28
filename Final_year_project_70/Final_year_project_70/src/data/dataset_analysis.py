"""Dataset inspection and statistical analysis helpers."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config import BENIGN_LABEL_VALUES


def is_benign_value(val: Any) -> bool:
    """Return True if a raw label value corresponds to BENIGN traffic."""
    return str(val).strip().lower() in BENIGN_LABEL_VALUES


def analyze_dataset(
    df: pd.DataFrame,
    label_column: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute summary statistics for an uploaded/loaded dataset."""
    n_rows, n_cols = df.shape
    missing_per_col = df.isna().sum()
    total_missing = int(missing_per_col.sum())

    numeric_df = df.select_dtypes(include=[np.number])
    inf_count = 0
    if not numeric_df.empty:
        inf_count = int(np.isinf(numeric_df.to_numpy(dtype=float, na_value=0.0)).sum())

    duplicate_rows = int(df.duplicated().sum())
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    benign_count = 0
    attack_count = 0
    unknown_count = 0
    raw_class_counts: Dict[str, int] = {}

    if label_column and label_column in df.columns:
        series = df[label_column]
        unknown_count = int(series.isna().sum())
        cleaned = series.dropna().astype(str).str.strip()
        vc = cleaned.value_counts()
        raw_class_counts = {str(k): int(v) for k, v in vc.items()}
        for k, v in raw_class_counts.items():
            if is_benign_value(k):
                benign_count += v
            else:
                attack_count += v

    n_features = n_cols - (1 if label_column and label_column in df.columns else 0)
    if "source_file" in df.columns:
        n_features -= 1

    memory_mb = float(df.memory_usage(deep=True).sum() / (1024.0 * 1024.0))

    return {
        "total_records": int(n_rows),
        "total_columns": int(n_cols),
        "n_features": max(0, int(n_features)),
        "numeric_columns": numeric_df.columns.tolist(),
        "categorical_columns": categorical_cols,
        "total_missing": total_missing,
        "missing_by_column": {
            str(k): int(v) for k, v in missing_per_col[missing_per_col > 0].sort_values(ascending=False).items()
        },
        "total_infinite": inf_count,
        "duplicate_records": duplicate_rows,
        "label_column": label_column,
        "benign_count": int(benign_count),
        "attack_count": int(attack_count),
        "missing_label_count": int(unknown_count),
        "raw_class_counts": raw_class_counts,
        "memory_mb": round(memory_mb, 2),
        "source_files": sorted(df["source_file"].dropna().unique().tolist())
        if "source_file" in df.columns
        else [],
    }


def build_feature_summary_table(
    df: pd.DataFrame,
    exclude_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Build a per-column diagnostic summary DataFrame for UI display."""
    exclude = set(exclude_columns or [])
    rows = []
    for col in df.columns:
        if col in exclude:
            continue
        s = df[col]
        is_num = pd.api.types.is_numeric_dtype(s)
        n_inf = 0
        if is_num:
            arr = s.to_numpy(dtype=float, na_value=0.0)
            n_inf = int(np.isinf(arr).sum())
        rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "missing": int(s.isna().sum()),
                "missing_pct": round(float(s.isna().mean() * 100.0), 2),
                "infinite": n_inf,
                "unique": int(s.nunique(dropna=True)),
                "mean": round(float(s.replace([np.inf, -np.inf], np.nan).mean()), 4) if is_num else None,
                "std": round(float(s.replace([np.inf, -np.inf], np.nan).std()), 4) if is_num else None,
            }
        )
    return pd.DataFrame(rows)
