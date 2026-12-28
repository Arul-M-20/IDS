"""Page 3: Traffic Detection — clean 2-tab interface (Manual & CSV Batch)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import MODEL_DISPLAY_NAMES
from src.data.loader import normalize_columns
from src.ui_cache import get_predictor_cached, get_saved_models_cached
from src.ui_theme import (
    COLORS,
    render_empty_state,
    render_page_header,
    render_section_header,
)


def render() -> None:
    render_page_header(
        title="JARVIS Threat Detection",
        description="Model-based binary flow classification powered by JARVIS and saved baselines (not live packet capture).",
        status_text="Model-Based Analysis",
        status_kind="info",
    )

    saved = [m for m in get_saved_models_cached() if m.get("exists")]
    if not saved:
        render_empty_state(
            "No Trained Model Available",
            "Upload a dataset, preprocess it, and train a model on Dataset & Training first.",
        )
        return

    model_keys = [m["model_key"] for m in saved]
    tab_manual, tab_batch = st.tabs(["Manual Detection", "CSV Batch Detection"])

    # -------------------------------------------------------------------------
    # TAB 1: Manual Detection
    # -------------------------------------------------------------------------
    with tab_manual:
        selected_key = st.selectbox(
            "Select Trained Model",
            options=model_keys,
            format_func=lambda k: MODEL_DISPLAY_NAMES.get(k, k),
            key="manual_model_sel",
        )
        try:
            predictor = get_predictor_cached(selected_key)
        except Exception as exc:
            st.error(f"Failed to load model checkpoint: {exc}")
            return

        if predictor.meta.get("is_synthetic"):
            st.warning("Selected model was trained on **SYNTHETIC_TEST_ONLY** data.")

        prep = predictor.preprocessor
        raw_cols = prep.raw_feature_cols

        st.caption("Default values use training-set medians. Edit features below and click **Analyze Traffic**.")
        feature_inputs = {}
        with st.form("manual_detection_form"):
            cols = st.columns(3)
            for i, feat in enumerate(raw_cols):
                target = cols[i % 3]
                if feat in prep.numeric_cols:
                    default_v = float(prep.feature_medians.get(feat, 0.0))
                    feature_inputs[feat] = target.number_input(
                        feat, value=default_v, format="%.4f", key=f"td_m_{feat}"
                    )
                else:
                    default_s = str(prep.categorical_defaults.get(feat, ""))
                    feature_inputs[feat] = target.text_input(
                        feat, value=default_s, key=f"td_m_{feat}"
                    )
            st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button("Analyze Traffic", type="primary", use_container_width=True)

        if submitted:
            with st.spinner("Analyzing network flow..."):
                try:
                    res = predictor.predict_single(feature_inputs, log_history=True)
                    is_attack = res["prediction"] == "ATTACK"
                    panel_cls = "attack" if is_attack else "benign"
                    accent = COLORS["danger"] if is_attack else COLORS["success"]
                    conf_text = f"{res['confidence'] * 100:.2f}%" if res.get("confidence") is not None else "Unavailable"

                    st.markdown(
                        f"""
                        <div class="ng-result-panel {panel_cls}">
                            <div class="ng-result-label">Prediction Result</div>
                            <div class="ng-result-class" style="color:{accent};">{res['prediction']}</div>
                            <div class="ng-result-meta">
                                <div><span>Confidence</span><strong>{conf_text}</strong></div>
                                <div><span>Inference Time</span><strong>{res['inference_ms']:.2f} ms</strong></div>
                                <div><span>Selected Model</span><strong>{res['model_name']}</strong></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    if res.get("top_attention_features"):
                        with st.expander("View Top Feature Attention Weights (Explainability)"):
                            df_attn = pd.DataFrame(res["top_attention_features"])
                            st.dataframe(df_attn, use_container_width=True, hide_index=True)
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

    # -------------------------------------------------------------------------
    # TAB 2: CSV Batch Detection
    # -------------------------------------------------------------------------
    with tab_batch:
        batch_model_key = st.selectbox(
            "Select Trained Model",
            options=model_keys,
            format_func=lambda k: MODEL_DISPLAY_NAMES.get(k, k),
            key="batch_model_sel",
        )
        batch_file = st.file_uploader(
            "Upload CSV File for Batch Detection",
            type=["csv"],
            key="td_batch_csv",
        )
        run_batch = st.button(
            "Run Detection",
            type="primary",
            disabled=(batch_file is None),
            use_container_width=True,
        )

        if run_batch and batch_file is not None:
            try:
                predictor = get_predictor_cached(batch_model_key)
                raw_batch = normalize_columns(pd.read_csv(batch_file, low_memory=False))
                with st.spinner(f"Running detection on {len(raw_batch):,} records..."):
                    out = predictor.predict_dataframe(raw_batch, log_history=True, source="batch_csv")
                merged = pd.concat([raw_batch.reset_index(drop=True), out["results"]], axis=1)
                st.session_state["last_batch_result"] = {
                    "df": merged,
                    "n_records": out["n_records"],
                    "benign": out["benign_count"],
                    "attack": out["attack_count"],
                    "ms": out["inference_total_ms"],
                    "model_key": batch_model_key,
                }
            except Exception as exc:
                st.error(f"Batch detection failed: {exc}")

        batch_out = st.session_state.get("last_batch_result")
        if batch_out:
            render_section_header("Batch Detection Summary", badge=f"{batch_out['ms']:.1f} ms total")
            b1, b2, b3 = st.columns(3)
            b1.metric("Total Records", f"{batch_out['n_records']:,}")
            b2.metric("Benign Records", f"{batch_out['benign']:,}")
            b3.metric("Attack Records", f"{batch_out['attack']:,}")

            st.dataframe(batch_out["df"].head(100), use_container_width=True, hide_index=True)
            st.download_button(
                "Download Predictions as CSV",
                data=batch_out["df"].to_csv(index=False).encode("utf-8"),
                file_name=f"predictions_{batch_out['model_key']}.csv",
                mime="text/csv",
                use_container_width=True,
            )
