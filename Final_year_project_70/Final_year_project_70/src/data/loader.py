"""Multi-CSV dataset loader tailored for CICIDS2018 and tabular network flow CSVs."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from config import CANDIDATE_LABEL_COLUMNS, RAW_DATA_DIR, SYNTHETIC_DATASET_NAME
from src.utils.logging import get_logger

logger = get_logger(__name__)


def normalize_column_name(col: str) -> str:
    """Normalize a column name to lowercase snake_case without stray whitespace."""
    name = str(col).strip().lstrip("\ufeff").lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name or "unnamed_col"


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with normalized, deduplicated column names."""
    seen: dict[str, int] = {}
    new_cols: List[str] = []
    for raw_col in df.columns:
        base = normalize_column_name(raw_col)
        if base in seen:
            seen[base] += 1
            new_cols.append(f"{base}_{seen[base]}")
        else:
            seen[base] = 0
            new_cols.append(base)
    out = df.copy()
    out.columns = new_cols
    return out


def _read_single_csv(
    source: Union[str, Path, io.BytesIO, Any],
    source_name: str,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    """Read a single CSV with encoding fallback and low_memory disabled."""
    encodings = ("utf-8", "utf-8-sig", "latin-1", "cp1252")
    last_err: Optional[Exception] = None
    for enc in encodings:
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            df = pd.read_csv(
                source,
                encoding=enc,
                low_memory=False,
                nrows=nrows,
                on_bad_lines="warn",
            )
            df = normalize_columns(df)
            # CICIDS2018 occasionally embeds repeated header rows inside CSVs.
            label_col = detect_label_column(df)
            if label_col is not None:
                df = df[df[label_col].astype(str).str.strip().str.lower() != label_col]
            df["source_file"] = source_name
            return df
        except UnicodeDecodeError as exc:
            last_err = exc
            continue
    raise ValueError(f"Failed to decode CSV '{source_name}': {last_err}")


def load_csv_files(
    sources: List[Union[str, Path, Any]],
    names: Optional[List[str]] = None,
    max_rows_per_file: Optional[int] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Load and merge multiple CSV files (paths or Streamlit UploadedFile objects).

    Returns:
        merged_df: Concatenated DataFrame with normalized column names and `source_file`.
        warnings: Non-fatal issues encountered during merge (e.g. schema mismatch).
    """
    if not sources:
        raise ValueError("No CSV sources provided.")

    frames: List[pd.DataFrame] = []
    warnings: List[str] = []
    col_sets: List[set[str]] = []

    for idx, src in enumerate(sources):
        if names and idx < len(names):
            src_name = names[idx]
        elif isinstance(src, (str, Path)):
            src_name = Path(src).name
        elif hasattr(src, "name"):
            src_name = str(src.name)
        else:
            src_name = f"uploaded_{idx + 1}.csv"

        logger.info("Loading CSV source: %s (max_rows=%s)", src_name, max_rows_per_file)
        df = _read_single_csv(src, source_name=src_name, nrows=max_rows_per_file)
        if df.empty:
            warnings.append(f"Skipped empty CSV file: {src_name}")
            continue
        frames.append(df)
        col_sets.append(set(df.columns) - {"source_file"})

    if not frames:
        raise ValueError("All supplied CSV files were empty.")

    if len(col_sets) > 1:
        common = set.intersection(*col_sets)
        union = set.union(*col_sets)
        diff = union - common
        if diff:
            warnings.append(
                f"Schema mismatch across {len(frames)} files: {len(diff)} non-shared column(s) "
                "were aligned with NaN values during merge."
            )

    merged = pd.concat(frames, ignore_index=True, sort=False)
    logger.info("Merged %d file(s) -> %d rows, %d columns", len(frames), len(merged), merged.shape[1])
    return merged, warnings


def list_raw_csv_files() -> List[Path]:
    """List CSV files placed in data/raw/."""
    if not RAW_DATA_DIR.exists():
        return []
    return sorted(RAW_DATA_DIR.glob("*.csv"))


def detect_label_column(df: pd.DataFrame) -> Optional[str]:
    """Heuristically identify the target label column from normalized names."""
    norm_cols = list(df.columns)
    for candidate in CANDIDATE_LABEL_COLUMNS:
        if candidate in norm_cols:
            return candidate
    for col in norm_cols:
        if "label" in col or "attack" in col:
            return col
    return None


def generate_synthetic_cicids_sample(
    n_samples: int = 4000,
    attack_ratio: float = 0.35,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Generate a clearly-labeled SYNTHETIC dataset matching CICIDS2018 feature names.

    STRICTLY FOR SOFTWARE TESTING AND PIPELINE VERIFICATION.
    Never present metrics obtained on this data as CICIDS2018 research findings.
    """
    rng = np.random.default_rng(random_seed)
    n_attack = int(round(n_samples * attack_ratio))
    n_benign = n_samples - n_attack

    attack_types = ["DoS attacks-Hulk", "DDoS attacks-LOIC-HTTP", "FTP-BruteForce", "Bot"]
    labels = ["Benign"] * n_benign + list(rng.choice(attack_types, size=n_attack))
    is_attack = np.array([0] * n_benign + [1] * n_attack, dtype=int)

    # Simulate realistic correlated network flow features with overlapping distributions
    # (so models are tested realistically rather than getting trivial 100% separation)
    dst_port = np.where(
        is_attack == 1,
        rng.choice([80, 443, 21, 22, 8080, 3389], size=n_samples, p=[0.35, 0.2, 0.15, 0.15, 0.1, 0.05]),
        rng.choice([80, 443, 53, 22, 123, 8080, 50000], size=n_samples, p=[0.28, 0.32, 0.18, 0.05, 0.05, 0.04, 0.08]),
    )
    protocol = rng.choice([6, 17, 1], size=n_samples, p=[0.75, 0.22, 0.03])
    flow_duration = np.where(
        is_attack == 1,
        rng.lognormal(mean=10.5, sigma=2.2, size=n_samples),
        rng.lognormal(mean=9.4, sigma=2.0, size=n_samples),
    )
    tot_fwd_pkts = np.where(
        is_attack == 1,
        rng.negative_binomial(n=2, p=0.12, size=n_samples) + 1,
        rng.negative_binomial(n=3, p=0.30, size=n_samples) + 1,
    )
    tot_bwd_pkts = np.where(
        is_attack == 1,
        rng.negative_binomial(n=1, p=0.25, size=n_samples),
        rng.negative_binomial(n=3, p=0.28, size=n_samples),
    )
    fwd_pkt_len_mean = np.clip(
        rng.normal(loc=np.where(is_attack == 1, 260, 180), scale=140, size=n_samples),
        0,
        1500,
    )
    bwd_pkt_len_mean = np.clip(
        rng.normal(loc=np.where(is_attack == 1, 190, 340), scale=210, size=n_samples),
        0,
        1500,
    )
    totlen_fwd_pkts = tot_fwd_pkts * fwd_pkt_len_mean * rng.uniform(0.85, 1.15, size=n_samples)
    totlen_bwd_pkts = tot_bwd_pkts * bwd_pkt_len_mean * rng.uniform(0.85, 1.15, size=n_samples)
    flow_byts_s = (totlen_fwd_pkts + totlen_bwd_pkts) / np.maximum(flow_duration / 1e6, 1e-3)
    flow_pkts_s = (tot_fwd_pkts + tot_bwd_pkts) / np.maximum(flow_duration / 1e6, 1e-3)

    fwd_iat_mean = np.maximum(flow_duration / np.maximum(tot_fwd_pkts, 1), 0.0) * rng.uniform(0.6, 1.4, size=n_samples)
    bwd_iat_mean = np.maximum(flow_duration / np.maximum(tot_bwd_pkts, 1), 0.0) * rng.uniform(0.6, 1.4, size=n_samples)
    pkt_len_mean = (totlen_fwd_pkts + totlen_bwd_pkts) / np.maximum(tot_fwd_pkts + tot_bwd_pkts, 1)
    pkt_len_std = pkt_len_mean * rng.uniform(0.15, 0.95, size=n_samples)

    syn_flag_cnt = np.where(is_attack == 1, rng.binomial(3, 0.45, size=n_samples), rng.binomial(1, 0.35, size=n_samples))
    rst_flag_cnt = np.where(is_attack == 1, rng.binomial(2, 0.30, size=n_samples), rng.binomial(1, 0.08, size=n_samples))
    psh_flag_cnt = rng.binomial(2, 0.35, size=n_samples)
    ack_flag_cnt = np.where(is_attack == 1, rng.binomial(2, 0.55, size=n_samples), rng.binomial(1, 0.70, size=n_samples))
    init_fwd_win_byts = np.where(
        is_attack == 1,
        rng.choice([256, 512, 8192, 29200, 65535], size=n_samples),
        rng.choice([8192, 14600, 29200, 64240, 65535], size=n_samples),
    )
    init_bwd_win_byts = rng.choice([0, 237, 8192, 29200, 65535], size=n_samples)
    fwd_header_len = tot_fwd_pkts * rng.choice([20, 32], size=n_samples)
    bwd_header_len = tot_bwd_pkts * rng.choice([20, 32], size=n_samples)
    down_up_ratio = tot_bwd_pkts / np.maximum(tot_fwd_pkts, 1)
    active_mean = np.maximum(rng.normal(loc=np.where(is_attack == 1, 90000, 45000), scale=40000, size=n_samples), 0)
    idle_mean = np.maximum(rng.normal(loc=np.where(is_attack == 1, 500000, 300000), scale=250000, size=n_samples), 0)

    # Synthetic day groups to exercise group-based splitting
    days = rng.choice(["day_1", "day_2", "day_3", "day_4", "day_5"], size=n_samples)
    base_ts = pd.Timestamp("2018-02-14 08:00:00")
    timestamps = [
        (base_ts + pd.Timedelta(seconds=int(i * 15 + rng.integers(0, 10)))).strftime("%Y-%m-%d %H:%M:%S")
        for i in range(n_samples)
    ]

    df = pd.DataFrame(
        {
            "dst_port": dst_port,
            "protocol": protocol,
            "timestamp": timestamps,
            "flow_duration": np.round(flow_duration, 2),
            "tot_fwd_pkts": tot_fwd_pkts,
            "tot_bwd_pkts": tot_bwd_pkts,
            "totlen_fwd_pkts": np.round(totlen_fwd_pkts, 2),
            "totlen_bwd_pkts": np.round(totlen_bwd_pkts, 2),
            "fwd_pkt_len_mean": np.round(fwd_pkt_len_mean, 2),
            "bwd_pkt_len_mean": np.round(bwd_pkt_len_mean, 2),
            "flow_byts_s": np.round(flow_byts_s, 4),
            "flow_pkts_s": np.round(flow_pkts_s, 4),
            "fwd_iat_mean": np.round(fwd_iat_mean, 2),
            "bwd_iat_mean": np.round(bwd_iat_mean, 2),
            "pkt_len_mean": np.round(pkt_len_mean, 2),
            "pkt_len_std": np.round(pkt_len_std, 2),
            "fwd_header_len": fwd_header_len,
            "bwd_header_len": bwd_header_len,
            "syn_flag_cnt": syn_flag_cnt,
            "rst_flag_cnt": rst_flag_cnt,
            "psh_flag_cnt": psh_flag_cnt,
            "ack_flag_cnt": ack_flag_cnt,
            "down_up_ratio": np.round(down_up_ratio, 3),
            "init_fwd_win_byts": init_fwd_win_byts,
            "init_bwd_win_byts": init_bwd_win_byts,
            "active_mean": np.round(active_mean, 2),
            "idle_mean": np.round(idle_mean, 2),
            "label": labels,
            "source_file": [f"{SYNTHETIC_DATASET_NAME}_{d}.csv" for d in days],
        }
    )

    # Inject a tiny amount of NaN / inf / duplicates to test preprocessing robustness
    if n_samples >= 100:
        miss_idx = rng.choice(n_samples, size=max(3, n_samples // 200), replace=False)
        df.loc[miss_idx, "flow_byts_s"] = np.nan
        inf_idx = rng.choice(n_samples, size=max(2, n_samples // 400), replace=False)
        df.loc[inf_idx, "flow_pkts_s"] = np.inf
        dup_rows = df.sample(n=max(2, n_samples // 100), random_state=random_seed)
        df = pd.concat([df, dup_rows], ignore_index=True)

    return df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
