"""Page 5: Research Results — academic reporting with 4 clean tabs & CSV export."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui_cache import get_experiments_cached
from src.ui_theme import (
    CHART_PALETTE,
    COLORS,
    apply_plotly_theme,
    render_empty_state,
    render_page_header,
)
from src.utils.helpers import clear_experiments, get_latest_by_model


def render() -> None:
    experiments = get_experiments_cached()

    render_page_header(
        title="Research Results",
        description="Academic evaluation artifacts for JARVIS vs. ML baselines, Gemma, and Llama 3.",
        status_text=f"{len(experiments)} Logged Run(s)" if experiments else "No Results",
        status_kind="ok" if experiments else "warn",
    )

    if not experiments:
        render_empty_state(
            "No Experiment Results Available",
            "Train and evaluate at least one model on Dataset & Training to generate academic results.",
        )
        return

    options = list(range(len(experiments) - 1, -1, -1))
    sel_idx = st.selectbox(
        "Select Experiment Run",
        options=options,
        format_func=lambda i: (
            f"{experiments[i]['model_name']} — {experiments[i]['timestamp'][:19]} "
            f"(F1: {experiments[i]['metrics']['f1_score']:.4f})"
        ),
    )
    rec = experiments[sel_idx]
    m = rec["metrics"]

    if rec.get("is_synthetic"):
        st.warning(
            "**SYNTHETIC_TEST_ONLY Run:** This evaluation used synthetic data for testing, "
            "not real CICIDS2018 traffic."
        )

    t_cm, t_rep, t_roc, t_hist = st.tabs(
        ["Confusion Matrix", "Classification Report", "ROC Curve", "Experiment History"]
    )

    with t_cm:
        cm = m["confusion_matrix"]
        z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=z,
                x=["Predicted BENIGN", "Predicted ATTACK"],
                y=["Actual BENIGN", "Actual ATTACK"],
                text=[[f"{cm['tn']:,}", f"{cm['fp']:,}"], [f"{cm['fn']:,}", f"{cm['tp']:,}"]],
                texttemplate="%{text}",
                textfont=dict(size=20, color=COLORS["text"]),
                colorscale=[[0.0, COLORS["surface"]], [0.5, COLORS["blue"]], [1.0, COLORS["cyan"]]],
                showscale=False,
            )
        )
        apply_plotly_theme(fig_cm, title=f"Confusion Matrix — {rec['model_name']}", height=360)
        fig_cm.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_cm, use_container_width=True, config={"displayModeBar": False})

    with t_rep:
        rep = m.get("classification_report", {})
        if rep:
            rows = []
            for label_key, vals in rep.items():
                if isinstance(vals, dict):
                    rows.append(
                        {
                            "Class / Average": label_key,
                            "Precision": round(float(vals.get("precision", 0.0)), 4),
                            "Recall": round(float(vals.get("recall", 0.0)), 4),
                            "F1-Score": round(float(vals.get("f1-score", 0.0)), 4),
                            "Support": int(vals.get("support", 0)),
                        }
                    )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        ci = rec.get("confidence_intervals", {})
        if ci.get("f1_95_ci"):
            auc_str = f"{m['roc_auc']:.4f}" if m.get("roc_auc") is not None else "—"
            st.caption(
                f"Bootstrap 95% F1 CI: **[{ci['f1_95_ci'][0]:.4f}, {ci['f1_95_ci'][1]:.4f}]** | "
                f"FPR: **{m['fpr']:.4f}** | "
                f"ROC-AUC: **{auc_str}**"
            )

    with t_roc:
        latest_map = get_latest_by_model(experiments)
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line=dict(dash="dash", color=COLORS["muted"], width=1.2),
                name="Random Baseline",
            )
        )
        has_curve = False
        for i, r in enumerate(latest_map.values()):
            cv = r.get("curves", {})
            if cv.get("roc_fpr") and cv.get("roc_tpr"):
                has_curve = True
                auc_v = r["metrics"].get("roc_auc")
                lbl = f"{r['model_name']} (AUC {auc_v:.3f})" if auc_v is not None else r["model_name"]
                fig_roc.add_trace(
                    go.Scatter(
                        x=cv["roc_fpr"],
                        y=cv["roc_tpr"],
                        mode="lines",
                        name=lbl,
                        line=dict(color=CHART_PALETTE[i % len(CHART_PALETTE)], width=2.2),
                    )
                )
        if has_curve:
            fig_roc.update_xaxes(title_text="False Positive Rate")
            fig_roc.update_yaxes(title_text="True Positive Rate", range=[0, 1.03])
            apply_plotly_theme(fig_roc, title="ROC Curves (Latest Run per Model)", height=370)
            st.plotly_chart(fig_roc, use_container_width=True, config={"displayModeBar": False})
        else:
            render_empty_state("No ROC Curve Data", "Evaluate a probability-based model to view ROC curves.")

    with t_hist:
        hist_rows = []
        for r in reversed(experiments):
            rm = r["metrics"]
            re = r["efficiency"]
            hist_rows.append(
                {
                    "Timestamp": r["timestamp"],
                    "Model": r["model_name"],
                    "Dataset": r.get("dataset_name", "unknown"),
                    "Synthetic": r.get("is_synthetic", False),
                    "Accuracy": round(rm["accuracy"], 4),
                    "Precision": round(rm["precision"], 4),
                    "Recall": round(rm["recall"], 4),
                    "F1-Score": round(rm["f1_score"], 4),
                    "FPR": round(rm["fpr"], 4),
                    "Latency (ms)": re.get("inference_latency_ms"),
                }
            )
        df_hist = pd.DataFrame(hist_rows)
        st.dataframe(df_hist, use_container_width=True, hide_index=True)

        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        with b1:
            st.download_button(
                "Export Experiment History (CSV)",
                data=df_hist.to_csv(index=False).encode("utf-8"),
                file_name="jarvis_experiment_results.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True,
            )
        with b2:
            if st.button("Clear Experiment History", use_container_width=True):
                clear_experiments()
                st.rerun()
