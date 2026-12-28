"""Consistent prompt templates for zero-shot and few-shot LLM intrusion detection."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import pandas as pd

from config import DEFAULT_MAX_TEXT_FEATURES

# Preferred CICIDS2018 features prioritized when serializing flows into concise text
PRIORITY_FEATURES = [
    "dst_port",
    "protocol",
    "flow_duration",
    "tot_fwd_pkts",
    "tot_bwd_pkts",
    "totlen_fwd_pkts",
    "totlen_bwd_pkts",
    "fwd_pkt_len_mean",
    "bwd_pkt_len_mean",
    "flow_byts_s",
    "flow_pkts_s",
    "fwd_iat_mean",
    "bwd_iat_mean",
    "pkt_len_mean",
    "pkt_len_std",
    "syn_flag_cnt",
    "rst_flag_cnt",
    "psh_flag_cnt",
    "ack_flag_cnt",
    "down_up_ratio",
    "init_fwd_win_byts",
    "init_bwd_win_byts",
]

SYSTEM_INSTRUCTION = (
    "You are a senior network security analyst performing binary network intrusion detection.\n"
    "Analyze the provided network flow record and classify it strictly as either BENIGN or ATTACK.\n"
    "Respond ONLY with a valid JSON object matching this exact schema:\n"
    '{"classification": "BENIGN" or "ATTACK", "confidence": <float 0.0 to 1.0>, "explanation": "<1-2 short sentences>"}\n'
    "Do not include markdown code fences or any extra commentary outside the JSON object."
)


def select_text_features(
    available_columns: Sequence[str],
    max_features: int = DEFAULT_MAX_TEXT_FEATURES,
) -> List[str]:
    """Select an informative, bounded set of feature names for compact LLM prompts."""
    excluded = {"__label__", "__raw_label__", "label", "source_file", "timestamp"}
    clean_cols = [c for c in available_columns if c not in excluded]
    ordered = [c for c in PRIORITY_FEATURES if c in clean_cols]
    for c in clean_cols:
        if c not in ordered:
            ordered.append(c)
    return ordered[: max(1, int(max_features))]


def format_flow_record(row: Dict[str, object], feature_cols: Sequence[str]) -> str:
    """Serialize a single flow feature dictionary into structured readable text."""
    lines = []
    for col in feature_cols:
        if col not in row:
            continue
        val = row[col]
        if isinstance(val, float):
            if pd.isna(val):
                val_str = "missing"
            else:
                val_str = f"{val:.4g}"
        else:
            val_str = str(val)
        lines.append(f"- {col}: {val_str}")
    return "\n".join(lines)


def sample_few_shot_examples(
    train_pool_df: pd.DataFrame,
    n_shots: int,
    random_seed: int = 42,
) -> List[Dict[str, object]]:
    """Sample balanced few-shot demonstrations STRICTLY from the training pool.

    NEVER pass test data into this function.
    """
    n_shots = int(n_shots)
    if n_shots <= 0 or train_pool_df is None or train_pool_df.empty:
        return []
    if "__label__" not in train_pool_df.columns:
        raise ValueError("train_pool_df must contain '__label__' from training split.")

    benign_df = train_pool_df[train_pool_df["__label__"] == 0]
    attack_df = train_pool_df[train_pool_df["__label__"] == 1]

    selected_parts = []
    if n_shots == 1:
        if not attack_df.empty:
            selected_parts.append(attack_df.sample(n=1, random_state=random_seed))
        else:
            selected_parts.append(train_pool_df.sample(n=1, random_state=random_seed))
    else:
        n_attack = (n_shots + 1) // 2
        n_benign = n_shots - n_attack
        if not attack_df.empty:
            selected_parts.append(
                attack_df.sample(n=min(n_attack, len(attack_df)), random_state=random_seed)
            )
        if not benign_df.empty:
            selected_parts.append(
                benign_df.sample(n=min(n_benign, len(benign_df)), random_state=random_seed + 1)
            )

    if not selected_parts:
        return []
    combined = pd.concat(selected_parts).sample(frac=1.0, random_state=random_seed + 2)
    return combined.to_dict(orient="records")


def build_classification_prompt(
    target_row: Dict[str, object],
    feature_cols: Sequence[str],
    few_shot_examples: Optional[List[Dict[str, object]]] = None,
) -> str:
    """Build a consistent prompt shared identically between Gemma and Llama 3."""
    sections = [SYSTEM_INSTRUCTION]

    if few_shot_examples:
        sections.append("\n### Labeled Reference Examples (from Training Set Only)")
        for idx, ex in enumerate(few_shot_examples, start=1):
            raw_y = int(ex.get("__label__", 0))
            label_str = "ATTACK" if raw_y == 1 else "BENIGN"
            raw_sub = ex.get("__raw_label__", label_str)
            flow_text = format_flow_record(ex, feature_cols)
            sections.append(
                f"\nExample {idx}:\n{flow_text}\n"
                f'Expected JSON: {{"classification": "{label_str}", "confidence": 0.90, '
                f'"explanation": "Training example labeled {raw_sub}."}}'
            )

    target_text = format_flow_record(target_row, feature_cols)
    sections.append(f"\n### Target Network Flow to Classify\n{target_text}\n\nJSON Response:")
    return "\n".join(sections)
