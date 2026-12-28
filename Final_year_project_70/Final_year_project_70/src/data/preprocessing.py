"""Leakage-free preprocessing pipeline for CICIDS2018-style network traffic data.

Key guarantees:
1. All stateful transformers (imputers, encoders, scalers, feature selectors)
   are fitted EXCLUSIVELY on the training split.
2. Supports group-based splits (e.g., by source_file/day), chronological/time-based
   splits, and stratified random splits as fallback.
3. Unknown/non-benign attack strings are NEVER silently discarded — they are
   explicitly mapped to class 1 (ATTACK) and tracked in raw_label_counts.
4. Saves fitted preprocessor (joblib) and processed split arrays (npz + json meta).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder, RobustScaler, StandardScaler

from config import (
    BENIGN_LABEL_VALUES,
    DEFAULT_DROP_IDENTIFIER_COLUMNS,
    DEFAULT_FEATURE_SELECTION,
    DEFAULT_SCALER,
    DEFAULT_TEST_SIZE,
    DEFAULT_TOP_K_FEATURES,
    DEFAULT_VAL_SIZE,
    LATEST_DATASET_META_FILE,
    PREPROCESSORS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    SYNTHETIC_DATASET_NAME,
)
from src.utils.helpers import utc_now_iso, write_json
from src.utils.logging import get_logger

logger = get_logger(__name__)


def convert_to_binary_labels(series: pd.Series) -> Tuple[np.ndarray, Dict[str, int]]:
    """Convert raw traffic labels to binary (0=BENIGN, 1=ATTACK).

    Preserves every non-missing non-benign label as ATTACK (1) and returns
    the raw value distribution so unknown attack categories are visible.
    """
    cleaned = series.astype(str).str.strip()
    raw_counts = {str(k): int(v) for k, v in cleaned.value_counts().items()}
    y = np.array(
        [0 if val.lower() in BENIGN_LABEL_VALUES else 1 for val in cleaned],
        dtype=np.int64,
    )
    return y, raw_counts


@dataclass
class PreprocessingConfig:
    """Configuration options for the preprocessing pipeline."""

    label_column: str
    split_strategy: str = "stratified"  # "stratified", "group", "time"
    group_column: Optional[str] = None
    time_column: Optional[str] = None
    test_size: float = DEFAULT_TEST_SIZE
    val_size: float = DEFAULT_VAL_SIZE
    drop_duplicates: bool = True
    drop_identifier_columns: bool = True
    custom_drop_columns: List[str] = field(default_factory=list)
    scaler_type: str = DEFAULT_SCALER  # "standard", "robust", "minmax"
    feature_selection: str = DEFAULT_FEATURE_SELECTION  # "none", "variance", "mutual_info", "f_classif"
    top_k_features: int = DEFAULT_TOP_K_FEATURES
    random_seed: int = RANDOM_SEED
    dataset_name: str = "CICIDS2018"


class TabularPreprocessor:
    """Fitted preprocessing pipeline safe for train/val/test and single-row inference."""

    def __init__(self, config: PreprocessingConfig) -> None:
        self.config = config
        self.numeric_cols: List[str] = []
        self.categorical_cols: List[str] = []
        self.raw_feature_cols: List[str] = []
        self.selected_feature_names: List[str] = []
        self.feature_medians: Dict[str, float] = {}
        self.categorical_defaults: Dict[str, str] = {}

        self.num_imputer: Optional[SimpleImputer] = None
        self.cat_imputer: Optional[SimpleImputer] = None
        self.cat_encoder: Optional[OrdinalEncoder] = None
        self.scaler: Any = None
        self.variance_selector: Optional[VarianceThreshold] = None
        self.kbest_selector: Optional[SelectKBest] = None
        self.is_fitted: bool = False

    def _make_scaler(self) -> Any:
        if self.config.scaler_type == "robust":
            return RobustScaler()
        if self.config.scaler_type == "minmax":
            return MinMaxScaler()
        return StandardScaler()

    def _clean_numeric_infs(self, X_df: pd.DataFrame) -> pd.DataFrame:
        out = X_df.copy()
        for col in self.numeric_cols:
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        return out

    def _coerce_dtypes(self, X_train: pd.DataFrame) -> None:
        self.numeric_cols = []
        self.categorical_cols = []
        for col in X_train.columns:
            if pd.api.types.is_numeric_dtype(X_train[col]):
                self.numeric_cols.append(col)
            else:
                # Attempt numeric conversion (CICIDS2018 sometimes parses numeric cols as object due to 'Infinity')
                converted = pd.to_numeric(
                    X_train[col].replace(["Infinity", "-Infinity", "inf", "-inf", "NaN", ""], np.nan),
                    errors="coerce",
                )
                non_null_orig = int(X_train[col].notna().sum())
                non_null_conv = int(converted.notna().sum())
                if non_null_orig > 0 and (non_null_conv / non_null_orig) >= 0.90:
                    self.numeric_cols.append(col)
                else:
                    self.categorical_cols.append(col)
        self.raw_feature_cols = self.numeric_cols + self.categorical_cols

    def fit_transform(self, X_train: pd.DataFrame, y_train: np.ndarray) -> np.ndarray:
        """Fit all preprocessors strictly on training data and transform X_train."""
        self._coerce_dtypes(X_train)
        X_clean = self._clean_numeric_infs(X_train)

        parts: List[np.ndarray] = []
        feature_names: List[str] = []

        if self.numeric_cols:
            num_df = X_clean[self.numeric_cols]
            self.num_imputer = SimpleImputer(strategy="median")
            num_arr = self.num_imputer.fit_transform(num_df).astype(np.float64)
            # Track medians for UI manual-prediction defaults
            for i, col in enumerate(self.numeric_cols):
                val = float(self.num_imputer.statistics_[i]) if np.isfinite(self.num_imputer.statistics_[i]) else 0.0
                self.feature_medians[col] = val
            parts.append(num_arr)
            feature_names.extend(self.numeric_cols)

        if self.categorical_cols:
            cat_df = X_clean[self.categorical_cols].astype(str)
            self.cat_imputer = SimpleImputer(strategy="most_frequent")
            cat_imputed = self.cat_imputer.fit_transform(cat_df)
            for i, col in enumerate(self.categorical_cols):
                self.categorical_defaults[col] = str(self.cat_imputer.statistics_[i])
            self.cat_encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )
            cat_arr = self.cat_encoder.fit_transform(cat_imputed).astype(np.float64)
            parts.append(cat_arr)
            feature_names.extend(self.categorical_cols)

        if not parts:
            raise ValueError("No usable feature columns remain after dropping identifiers/label.")

        X_mat = np.hstack(parts)
        # Replace any residual non-finite values defensively
        X_mat = np.nan_to_num(X_mat, nan=0.0, posinf=0.0, neginf=0.0)

        # Always remove strictly constant columns if feature selection enabled or before f_classif
        current_names = list(feature_names)
        if self.config.feature_selection in {"variance", "f_classif", "mutual_info"}:
            self.variance_selector = VarianceThreshold(threshold=0.0)
            X_mat = self.variance_selector.fit_transform(X_mat)
            mask = self.variance_selector.get_support()
            current_names = [n for n, keep in zip(current_names, mask) if keep]

        # Scale strictly on training set
        self.scaler = self._make_scaler()
        X_mat = self.scaler.fit_transform(X_mat)
        X_mat = np.nan_to_num(X_mat, nan=0.0, posinf=0.0, neginf=0.0)

        if self.config.feature_selection in {"f_classif", "mutual_info"} and X_mat.shape[1] > 1:
            k = min(int(self.config.top_k_features), X_mat.shape[1])
            score_func = f_classif if self.config.feature_selection == "f_classif" else mutual_info_classif
            self.kbest_selector = SelectKBest(score_func=score_func, k=k)
            X_mat = self.kbest_selector.fit_transform(X_mat, y_train)
            mask_k = self.kbest_selector.get_support()
            current_names = [n for n, keep in zip(current_names, mask_k) if keep]

        self.selected_feature_names = current_names
        self.is_fitted = True
        return X_mat.astype(np.float32)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform validation, test, or inference rows using fitted train statistics."""
        if not self.is_fitted:
            raise RuntimeError("TabularPreprocessor must be fitted before calling transform().")

        df = X.copy()
        # Ensure all expected raw columns exist (fill missing ones with NaN -> imputed)
        for col in self.raw_feature_cols:
            if col not in df.columns:
                df[col] = np.nan

        parts: List[np.ndarray] = []
        if self.numeric_cols and self.num_imputer is not None:
            num_df = df[self.numeric_cols].copy()
            for col in self.numeric_cols:
                num_df[col] = pd.to_numeric(
                    num_df[col].replace(["Infinity", "-Infinity", "inf", "-inf", "NaN", ""], np.nan),
                    errors="coerce",
                ).replace([np.inf, -np.inf], np.nan)
            parts.append(self.num_imputer.transform(num_df).astype(np.float64))

        if self.categorical_cols and self.cat_imputer is not None and self.cat_encoder is not None:
            cat_df = df[self.categorical_cols].astype(str)
            cat_imputed = self.cat_imputer.transform(cat_df)
            parts.append(self.cat_encoder.transform(cat_imputed).astype(np.float64))

        X_mat = np.hstack(parts)
        X_mat = np.nan_to_num(X_mat, nan=0.0, posinf=0.0, neginf=0.0)

        if self.variance_selector is not None:
            X_mat = self.variance_selector.transform(X_mat)

        X_mat = self.scaler.transform(X_mat)
        X_mat = np.nan_to_num(X_mat, nan=0.0, posinf=0.0, neginf=0.0)

        if self.kbest_selector is not None:
            X_mat = self.kbest_selector.transform(X_mat)

        return X_mat.astype(np.float32)

    def inverse_transform_row(self, x_scaled: np.ndarray) -> Dict[str, float]:
        """Convert a selected scaled feature vector back to approximate human-readable values for LLM prompts."""
        row = np.asarray(x_scaled, dtype=float).ravel()
        return {name: round(float(val), 4) for name, val in zip(self.selected_feature_names, row)}

    def save(self, path: Optional[Path] = None) -> Path:
        if path is None:
            path = PREPROCESSORS_DIR / "latest_preprocessor.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info("Saved preprocessor to %s", path)
        return path

    @classmethod
    def load(cls, path: Path) -> "TabularPreprocessor":
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected TabularPreprocessor at {path}, got {type(obj)}")
        return obj


def _split_indices(
    df: pd.DataFrame,
    y: np.ndarray,
    config: PreprocessingConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Produce disjoint train, val, and test index arrays.

    Falls back cleanly to stratified split when the requested group/time column
    is missing or has too few unique groups, returning the actual strategy used.
    """
    n = len(df)
    all_idx = np.arange(n)

    # 1. Group-based split (prevents same day / file / IP session leaking across splits)
    if config.split_strategy == "group" and config.group_column and config.group_column in df.columns:
        groups = df[config.group_column].fillna("UNKNOWN").astype(str).to_numpy()
        unique_groups = np.unique(groups)
        if len(unique_groups) >= 3:
            gss_test = GroupShuffleSplit(
                n_splits=1,
                test_size=config.test_size,
                random_state=config.random_seed,
            )
            train_val_pos, test_pos = next(gss_test.split(all_idx, y, groups))
            val_rel = config.val_size / max(1.0 - config.test_size, 1e-6)
            val_rel = min(max(val_rel, 0.1), 0.4)
            tv_groups = groups[train_val_pos]
            if len(np.unique(tv_groups)) >= 2:
                gss_val = GroupShuffleSplit(
                    n_splits=1,
                    test_size=val_rel,
                    random_state=config.random_seed + 1,
                )
                tr_sub, val_sub = next(gss_val.split(train_val_pos, y[train_val_pos], tv_groups))
                return train_val_pos[tr_sub], train_val_pos[val_sub], test_pos, f"group ({config.group_column})"
        logger.warning(
            "Group column '%s' has fewer than 3 unique groups; falling back to stratified split.",
            config.group_column,
        )

    # 2. Chronological / time-based split
    if config.split_strategy == "time" and config.time_column and config.time_column in df.columns:
        ts = pd.to_datetime(df[config.time_column], errors="coerce")
        if ts.notna().mean() >= 0.8:
            order = np.argsort(ts.fillna(pd.Timestamp.min).to_numpy())
            n_test = max(1, int(round(n * config.test_size)))
            n_val = max(1, int(round(n * config.val_size)))
            n_train = n - n_val - n_test
            if n_train >= 10:
                return order[:n_train], order[n_train : n_train + n_val], order[n_train + n_val :], f"time ({config.time_column})"
        logger.warning(
            "Time column '%s' could not be parsed cleanly; falling back to stratified split.",
            config.time_column,
        )

    # 3. Stratified random split (default)
    stratify_y = y if len(np.unique(y)) > 1 and np.min(np.bincount(y)) >= 3 else None
    train_val_idx, test_idx = train_test_split(
        all_idx,
        test_size=config.test_size,
        random_state=config.random_seed,
        stratify=stratify_y,
    )
    val_rel = config.val_size / max(1.0 - config.test_size, 1e-6)
    val_rel = min(max(val_rel, 0.05), 0.5)
    stratify_tv = (
        y[train_val_idx]
        if len(np.unique(y[train_val_idx])) > 1 and np.min(np.bincount(y[train_val_idx])) >= 2
        else None
    )
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_rel,
        random_state=config.random_seed + 1,
        stratify=stratify_tv,
    )
    return train_idx, val_idx, test_idx, "stratified"


def run_preprocessing_pipeline(
    df: pd.DataFrame,
    config: PreprocessingConfig,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Execute the full anti-leakage preprocessing pipeline and optionally persist artifacts."""
    if config.label_column not in df.columns:
        raise ValueError(f"Label column '{config.label_column}' not found in dataset.")

    initial_rows = len(df)
    work_df = df.copy()

    # Drop rows where label itself is missing (cannot train/eval without ground truth)
    missing_label_rows = int(work_df[config.label_column].isna().sum())
    if missing_label_rows > 0:
        work_df = work_df.dropna(subset=[config.label_column])

    duplicates_removed = 0
    if config.drop_duplicates:
        before = len(work_df)
        work_df = work_df.drop_duplicates().reset_index(drop=True)
        duplicates_removed = before - len(work_df)
    else:
        work_df = work_df.reset_index(drop=True)

    y, raw_label_counts = convert_to_binary_labels(work_df[config.label_column])
    raw_label_strings = work_df[config.label_column].astype(str).str.strip().to_numpy()

    # Compute split indices BEFORE dropping group/time columns
    train_idx, val_idx, test_idx, actual_split_strategy = _split_indices(work_df, y, config)

    # Determine feature columns to drop
    drop_cols = {config.label_column}
    if config.drop_identifier_columns:
        for col in DEFAULT_DROP_IDENTIFIER_COLUMNS:
            if col in work_df.columns:
                drop_cols.add(col)
    for col in config.custom_drop_columns:
        if col in work_df.columns:
            drop_cols.add(col)

    feature_cols = [c for c in work_df.columns if c not in drop_cols]
    X_df = work_df[feature_cols]

    # Split raw DataFrames (for readable LLM feature serialization)
    X_train_raw = X_df.iloc[train_idx].reset_index(drop=True)
    X_val_raw = X_df.iloc[val_idx].reset_index(drop=True)
    X_test_raw = X_df.iloc[test_idx].reset_index(drop=True)

    y_train = y[train_idx]
    y_val = y[val_idx]
    y_test = y[test_idx]

    # Fit preprocessor ONLY on training split
    preprocessor = TabularPreprocessor(config)
    X_train = preprocessor.fit_transform(X_train_raw, y_train)
    X_val = preprocessor.transform(X_val_raw)
    X_test = preprocessor.transform(X_test_raw)

    # Save small raw sample slices strictly for LLM prompt formatting
    train_raw_llm = X_train_raw.iloc[: min(200, len(X_train_raw))].copy()
    train_raw_llm["__label__"] = y_train[: len(train_raw_llm)]
    train_raw_llm["__raw_label__"] = raw_label_strings[train_idx][: len(train_raw_llm)]

    test_raw_llm = X_test_raw.iloc[: min(500, len(X_test_raw))].copy()
    test_raw_llm["__label__"] = y_test[: len(test_raw_llm)]
    test_raw_llm["__raw_label__"] = raw_label_strings[test_idx][: len(test_raw_llm)]

    is_synthetic = (
        config.dataset_name == SYNTHETIC_DATASET_NAME
        or (
            "source_file" in work_df.columns
            and work_df["source_file"].astype(str).str.contains(SYNTHETIC_DATASET_NAME).any()
        )
    )

    metadata: Dict[str, Any] = {
        "created_at": utc_now_iso(),
        "dataset_name": SYNTHETIC_DATASET_NAME if is_synthetic else config.dataset_name,
        "is_synthetic": bool(is_synthetic),
        "initial_rows": int(initial_rows),
        "missing_label_rows_dropped": int(missing_label_rows),
        "duplicates_removed": int(duplicates_removed),
        "clean_rows": int(len(work_df)),
        "label_column": config.label_column,
        "dropped_columns": sorted(drop_cols),
        "raw_feature_count": int(len(feature_cols)),
        "selected_feature_count": int(X_train.shape[1]),
        "selected_feature_names": preprocessor.selected_feature_names,
        "scaler_type": config.scaler_type,
        "feature_selection": config.feature_selection,
        "requested_split_strategy": config.split_strategy,
        "actual_split_strategy": actual_split_strategy,
        "random_seed": int(config.random_seed),
        "raw_label_counts": raw_label_counts,
        "splits": {
            "train": {
                "size": int(len(y_train)),
                "benign": int((y_train == 0).sum()),
                "attack": int((y_train == 1).sum()),
            },
            "val": {
                "size": int(len(y_val)),
                "benign": int((y_val == 0).sum()),
                "attack": int((y_val == 1).sum()),
            },
            "test": {
                "size": int(len(y_test)),
                "benign": int((y_test == 0).sum()),
                "attack": int((y_test == 1).sum()),
            },
        },
        "preprocessor_path": str(PREPROCESSORS_DIR / "latest_preprocessor.joblib"),
        "arrays_path": str(PROCESSED_DATA_DIR / "latest_splits.npz"),
    }

    if save_artifacts:
        preprocessor.save(PREPROCESSORS_DIR / "latest_preprocessor.joblib")
        np.savez_compressed(
            PROCESSED_DATA_DIR / "latest_splits.npz",
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
        )
        train_raw_llm.to_csv(PROCESSED_DATA_DIR / "llm_train_pool.csv", index=False)
        test_raw_llm.to_csv(PROCESSED_DATA_DIR / "llm_test_pool.csv", index=False)
        write_json(LATEST_DATASET_META_FILE, metadata)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "metadata": metadata,
    }


def load_processed_dataset() -> Optional[Dict[str, Any]]:
    """Load the latest persisted train/val/test arrays and metadata."""
    arrays_path = PROCESSED_DATA_DIR / "latest_splits.npz"
    if not arrays_path.exists() or not LATEST_DATASET_META_FILE.exists():
        return None
    from src.utils.helpers import read_json

    meta = read_json(LATEST_DATASET_META_FILE)
    if not meta:
        return None
    with np.load(arrays_path) as data:
        return {
            "X_train": data["X_train"],
            "y_train": data["y_train"],
            "X_val": data["X_val"],
            "y_val": data["y_val"],
            "X_test": data["X_test"],
            "y_test": data["y_test"],
            "metadata": meta,
        }


def load_llm_pools() -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Load raw unscaled train/test pools reserved for LLM prompting."""
    tr_path = PROCESSED_DATA_DIR / "llm_train_pool.csv"
    te_path = PROCESSED_DATA_DIR / "llm_test_pool.csv"
    train_df = pd.read_csv(tr_path) if tr_path.exists() else None
    test_df = pd.read_csv(te_path) if te_path.exists() else None
    return train_df, test_df
