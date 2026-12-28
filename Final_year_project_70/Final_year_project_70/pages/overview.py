"""Page 1: Overview — minimal SOC dashboard with 4 floating 3D cards & 3D network globe."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.network_globe import render_network_globe
from config import MODEL_DISPLAY_NAMES, TRAINABLE_MODELS
from src.ui_cache import (
    get_dataset_metadata,
    get_experiments_cached,
    get_ollama_status_cached,
    get_prediction_history_cached,
    get_runtime_capabilities,
    get_saved_models_cached,
)
from src.ui_theme import (
    COLORS,
    apply_plotly_theme,
    render_empty_state,
    render_kpi_3d,
    render_page_header,
    render_section_header,
    render_status_row,
)
from src.utils.helpers import get_latest_by_model
from config import OLLAMA_BASE_URL


def render() -> None:
    meta = get_dataset_metadata()
    experiments = get_experiments_cached()
    latest_by_model = get_latest_by_model(experiments)
    saved_models = {m["model_key"]: m for m in get_saved_models_cached() if m.get("exists")}
    pred_history = get_prediction_history_cached()

    latest_exp = experiments[-1] if experiments else None
    if latest_exp and latest_exp.get("is_synthetic"):
        status_text, status_kind = "Model Ready (Synthetic Test Data)", "warn"
    elif saved_models and latest_exp:
        status_text, status_kind = "Model Ready", "ok"
    elif meta:
        status_text, status_kind = "Dataset Ready — Train Model", "info"
    else:
        status_text, status_kind = "Awaiting Dataset", "warn"

    render_page_header(
        title="JARVIS – Intelligent Network Intrusion Detection System",
        description="Independently trained JARVIS neural network vs. ML baselines, Gemma, and Llama 3.",
        status_text=status_text,
        status_kind=status_kind,
    )

    if meta and meta.get("is_synthetic"):
        st.warning(
            "Active dataset is **SYNTHETIC_TEST_ONLY** (for software verification). "
            "Load real CICIDS2018 CSV files before reporting research metrics."
        )

    # Real statistics only (never fabricated)
    total_records = int(meta["clean_rows"]) if meta else 0
    if meta and "splits" in meta:
        benign_count = sum(int(s.get("benign", 0)) for s in meta["splits"].values())
        attack_count = sum(int(s.get("attack", 0)) for s in meta["splits"].values())
    else:
        benign_count = 0
        attack_count = 0

    if latest_exp:
        acc_value = f"{latest_exp['metrics']['accuracy'] * 100:.2f}%"
        acc_sub = latest_exp["model_name"]
    else:
        acc_value = "—"
        acc_sub = "No evaluated model yet"

    # Exactly 4 floating 3D metric cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_3d(
            label="Total Records Analyzed",
            value=f"{total_records:,}",
            subtext=meta.get("dataset_name", "No dataset loaded") if meta else "Upload CSV to begin",
            accent=COLORS["cyan"],
            icon="database",
            delay_sec=0.0,
        )
    with c2:
        b_sub = f"{benign_count / total_records * 100:.1f}% of dataset" if total_records > 0 else "No traffic data"
        render_kpi_3d(
            label="Benign Traffic",
            value=f"{benign_count:,}",
            subtext=b_sub,
            accent=COLORS["success"],
            icon="shield",
            delay_sec=0.6,
        )
    with c3:
        a_sub = f"{attack_count / total_records * 100:.1f}% of dataset" if total_records > 0 else "No traffic data"
        render_kpi_3d(
            label="Attacks Detected",
            value=f"{attack_count:,}",
            subtext=a_sub,
            accent=COLORS["danger"],
            icon="alert",
            delay_sec=1.2,
        )
    with c4:
        render_kpi_3d(
            label="Current Model Accuracy",
            value=acc_value,
            subtext=acc_sub,
            accent=COLORS["blue"],
            icon="activity",
            delay_sec=1.8,
        )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    # Row 2: 3D Digital Network Globe (left) + One Traffic Distribution Chart (right)
    col_globe, col_chart = st.columns([1.2, 1.0])
    with col_globe:
        render_network_globe(benign_count=benign_count, attack_count=attack_count, height=340)
    with col_chart:
        if total_records > 0:
            fig = go.Figure(
                data=[
                    go.Pie(
                        labels=["Benign", "Attack"],
                        values=[benign_count, attack_count],
                        hole=0.62,
                        marker=dict(
                            colors=[COLORS["success"], COLORS["danger"]],
                            line=dict(color=COLORS["bg"], width=2),
                        ),
                        textinfo="label+percent",
                        textfont=dict(color=COLORS["text"], size=12),
                        hovertemplate="<b>%{label}</b><br>Records: %{value:,}<br>Share: %{percent}<extra></extra>",
                    )
                ]
            )
            apply_plotly_theme(fig, title="Traffic Distribution", height=340)
            fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center"))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.markdown(
                f"""
                <div class="ng-empty" style="min-height:336px; display:flex; flex-direction:column;
                     justify-content:center; align-items:center; margin:0;">
                    <div style="font-size:0.78rem; text-transform:uppercase; letter-spacing:0.08em;
                                color:{COLORS['cyan']}; font-weight:600; margin-bottom:0.55rem;">
                        Traffic Distribution
                    </div>
                    <strong>No Dataset Loaded</strong>
                    <span>Go to Dataset &amp; Training to upload a CICIDS2018 CSV and preprocess records.</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)

    # Row 3: Recent Detection Activity table (left) + Compact Model Status (right)
    col_act, col_stat = st.columns([1.35, 0.95])
    with col_act:
        render_section_header("Recent Detection Activity", badge="Inference Log")
        if pred_history:
            df_act = pd.DataFrame(reversed(pred_history[-10:]))
            rename_map = {
                "timestamp": "Timestamp",
                "model_name": "Model",
                "source": "Source",
                "n_records": "Records",
                "benign_count": "Benign",
                "attack_count": "Attack",
                "inference_ms": "Time (ms)",
            }
            cols = [c for c in rename_map if c in df_act.columns]
            st.dataframe(
                df_act[cols].rename(columns=rename_map),
                use_container_width=True,
                hide_index=True,
            )
        else:
            render_empty_state(
                "No Detections Logged Yet",
                "Run manual or CSV batch predictions on Traffic Detection to record activity here.",
            )

    with col_stat:
        render_section_header("Model Status", badge="Live Check")
        caps = get_runtime_capabilities()
        ollama = get_ollama_status_cached(OLLAMA_BASE_URL)

        for mk in TRAINABLE_MODELS:
            is_saved = mk in saved_models
            is_eval = mk in latest_by_model
            if mk == "xgboost" and not caps["xgboost"]:
                render_status_row(MODEL_DISPLAY_NAMES[mk], "Package not installed", "UNAVAILABLE", "warn")
            elif is_eval:
                f1 = latest_by_model[mk]["metrics"]["f1_score"]
                render_status_row(MODEL_DISPLAY_NAMES[mk], f"Evaluated — F1 {f1:.3f}", "READY", "ok")
            elif is_saved:
                render_status_row(MODEL_DISPLAY_NAMES[mk], "Checkpoint saved", "SAVED", "info")
            else:
                render_status_row(MODEL_DISPLAY_NAMES[mk], "Not trained yet", "IDLE", "warn")

        if ollama["connected"]:
            render_status_row(
                "Ollama (Gemma / Llama 3)",
                f"{len(ollama['models'])} local model(s) available",
                "ONLINE",
                "ok",
            )
        else:
            render_status_row(
                "Ollama (Gemma / Llama 3)",
                "Local server not detected",
                "OFFLINE",
                "warn",
            )
