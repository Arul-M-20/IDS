"""Page 4: Model Comparison — focused table, 2 charts, and preserved Ollama LLM panel."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from config import (
    DEFAULT_GEMMA_MODELS,
    DEFAULT_LLAMA_MODELS,
    FEW_SHOT_OPTIONS,
    MODEL_GEMMA,
    MODEL_LLAMA3,
    OLLAMA_BASE_URL,
)
from src.llm.ollama_client import OllamaClient
from src.llm.prompt_templates import (
    build_classification_prompt,
    sample_few_shot_examples,
    select_text_features,
)
from src.llm.response_parser import parse_llm_response
from src.training.evaluation import evaluate_predictions
from src.ui_cache import (
    get_dataset_metadata,
    get_experiments_cached,
    get_llm_pools_cached,
    get_ollama_status_cached,
)
from src.ui_theme import (
    CHART_PALETTE,
    COLORS,
    apply_plotly_theme,
    render_empty_state,
    render_page_header,
    render_section_header,
)
from src.utils.helpers import get_latest_by_model, save_experiment


def _fmt_metric(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    return f"{float(val):.4f}"


def _fmt_latency(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    return f"{float(val):.4f} ms"


def _render_llm_evaluator() -> None:
    """Preserved local Gemma & Llama 3 evaluation via Ollama."""
    ollama_url = st.text_input("Ollama Server URL", value=OLLAMA_BASE_URL, key="mc_ollama_url")
    conn = get_ollama_status_cached(ollama_url)
    client = OllamaClient(base_url=ollama_url)

    if conn["connected"]:
        st.success(f"Ollama is online at `{conn['base_url']}` — {len(conn['models'])} model(s) ready.")
    else:
        st.warning("Ollama is offline or not installed. Gemma and Llama 3 have not been evaluated yet.")
        st.markdown(OllamaClient.get_install_instructions())

    train_pool, test_pool = get_llm_pools_cached()
    dataset_meta = get_dataset_metadata() or {}
    if train_pool is None or test_pool is None:
        st.info("Preprocess a dataset on **Dataset & Training** first to generate LLM test/example pools.")
        return

    lc1, lc2, lc3 = st.columns(3)
    with lc1:
        family = st.selectbox(
            "LLM Family",
            options=[MODEL_GEMMA, MODEL_LLAMA3],
            format_func=lambda k: "Google Gemma" if k == MODEL_GEMMA else "Meta Llama 3",
            key="mc_llm_family",
        )
    with lc2:
        matching = [m for m in conn["models"] if ("gemma" if family == MODEL_GEMMA else "llama") in m.lower()]
        default_tags = DEFAULT_GEMMA_MODELS if family == MODEL_GEMMA else DEFAULT_LLAMA_MODELS
        selected_model = st.selectbox("Model Tag", options=matching if matching else default_tags, key="mc_llm_tag")
    with lc3:
        n_shots = st.selectbox(
            "Prompt Strategy",
            options=FEW_SHOT_OPTIONS,
            format_func=lambda n: f"{n}-shot" if n > 0 else "Zero-shot",
            key="mc_llm_shots",
        )

    eval_count = st.slider(
        "Test Flows to Evaluate", min_value=1, max_value=min(50, len(test_pool)), value=min(10, len(test_pool))
    )
    feature_cols = select_text_features(list(test_pool.columns), max_features=16)
    few_shot = sample_few_shot_examples(train_pool, n_shots=n_shots, random_seed=42)
    preview_prompt = build_classification_prompt(test_pool.iloc[0].to_dict(), feature_cols, few_shot)

    with st.expander("Preview Prompt Template"):
        st.code(preview_prompt, language="text")

    if st.button(
        f"Evaluate {selected_model} on {eval_count} Test Rows",
        type="primary",
        disabled=not conn["connected"],
        use_container_width=True,
    ):
        subset = test_pool.iloc[:eval_count].copy()
        y_true = subset["__label__"].to_numpy(dtype=int)
        preds: List[int] = []
        scores: List[float] = []
        invalid_count = 0
        total_latency = 0.0
        rows_log: List[Dict[str, Any]] = []

        prog = st.progress(0.0, text=f"Querying {selected_model}...")
        for i in range(eval_count):
            prompt = build_classification_prompt(subset.iloc[i].to_dict(), feature_cols, few_shot)
            resp = client.generate(model=selected_model, prompt=prompt)
            total_latency += float(resp["latency_sec"])
            parsed = (
                parse_llm_response(resp["response"])
                if resp["ok"]
                else {"valid": False, "classification": "INVALID", "y_pred": None, "confidence": None, "explanation": resp["error"] or "Request failed"}
            )
            if parsed["valid"] and parsed["y_pred"] is not None:
                y_hat = int(parsed["y_pred"])
                conf = parsed["confidence"] if parsed["confidence"] is not None else 0.5
                p_atk = conf if y_hat == 1 else (1.0 - conf)
            else:
                invalid_count += 1
                y_hat = 1 - int(y_true[i])
                p_atk = float("nan")

            preds.append(y_hat)
            scores.append(p_atk)
            rows_log.append(
                {
                    "Row": i,
                    "Ground Truth": "ATTACK" if y_true[i] == 1 else "BENIGN",
                    "Predicted": parsed["classification"],
                    "Confidence": parsed["confidence"],
                    "Latency (s)": round(resp["latency_sec"], 3),
                }
            )
            prog.progress((i + 1) / eval_count, text=f"Evaluated {i + 1}/{eval_count} flows...")

        rec = evaluate_predictions(
            model_key=family,
            model_name=f"{selected_model} ({n_shots}-shot)",
            y_true=y_true,
            predict_fn=lambda _X: {"y_pred": np.array(preds, dtype=int), "y_score": np.array(scores, dtype=float)},
            X_eval=np.zeros((eval_count, 1)),
            training_time_sec=None,
            dataset_name=dataset_meta.get("dataset_name", "unknown"),
            is_synthetic=bool(dataset_meta.get("is_synthetic", False)),
            split_strategy=dataset_meta.get("actual_split_strategy", "unknown"),
            extra_info={"ollama_model": selected_model, "n_shots": n_shots, "invalid_responses": invalid_count},
        )
        rec["efficiency"]["inference_total_sec"] = round(total_latency, 4)
        rec["efficiency"]["inference_latency_ms"] = round(total_latency * 1000.0 / eval_count, 2)
        rec["efficiency"]["throughput_samples_sec"] = round(eval_count / max(total_latency, 1e-6), 4)
        save_experiment(rec)
        st.success(
            f"Evaluation logged for **{selected_model}** — F1: **{rec['metrics']['f1_score']:.4f}**, "
            f"invalid outputs: **{invalid_count}**."
        )
        st.dataframe(pd.DataFrame(rows_log), use_container_width=True, hide_index=True)


def render() -> None:
    experiments = get_experiments_cached()
    latest_map = get_latest_by_model(experiments)
    records = list(latest_map.values())

    render_page_header(
        title="JARVIS vs Gemma vs Llama 3",
        description="Comparative evaluation of JARVIS (our custom-trained model) against ML baselines and external pretrained LLMs. Missing values show '—'.",
        status_text=f"{len(records)} Evaluated Model(s)" if records else "No Evaluations",
        status_kind="ok" if records else "warn",
    )

    if records:
        if any(r.get("is_synthetic") for r in records):
            st.warning("One or more evaluations used **SYNTHETIC_TEST_ONLY** data. Re-run on real CICIDS2018 for final reporting.")

        # Clean research comparison table
        table_rows = []
        chart_rows = []
        for r in records:
            m = r["metrics"]
            e = r["efficiency"]
            lat = e.get("inference_latency_ms")
            table_rows.append(
                {
                    "Model Name": r["model_name"],
                    "Accuracy": _fmt_metric(m.get("accuracy")),
                    "Precision": _fmt_metric(m.get("precision")),
                    "Recall": _fmt_metric(m.get("recall")),
                    "F1-Score": _fmt_metric(m.get("f1_score")),
                    "Inference Time": _fmt_latency(lat),
                }
            )
            chart_rows.append(
                {
                    "Model": r["model_name"],
                    "F1-Score": m.get("f1_score"),
                    "Inference (ms)": lat,
                }
            )

        render_section_header("Evaluation Summary", badge="JARVIS vs Baselines & LLMs")
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)
        st.caption(
            "Model provenance & fairness: **JARVIS** is our team's independently implemented and trained PyTorch Feature-Attention MLP. "
            "**Gemma** and **Llama 3** are external pretrained LLMs evaluated via Ollama using structured text prompts."
        )

        # Exactly 2 focused comparison charts
        df_ch = pd.DataFrame(chart_rows)
        c1, c2 = st.columns(2)
        with c1:
            df_f1 = df_ch.dropna(subset=["F1-Score"]).sort_values("F1-Score", ascending=True)
            if not df_f1.empty:
                fig_f1 = px.bar(
                    df_f1,
                    x="F1-Score",
                    y="Model",
                    orientation="h",
                    color="Model",
                    color_discrete_sequence=CHART_PALETTE,
                    text_auto=".3f",
                )
                fig_f1.update_xaxes(range=[0, 1.08])
                fig_f1.update_layout(showlegend=False)
                apply_plotly_theme(fig_f1, title="F1-Score Comparison", height=330)
                st.plotly_chart(fig_f1, use_container_width=True, config={"displayModeBar": False})
        with c2:
            df_lat = df_ch.dropna(subset=["Inference (ms)"]).sort_values("Inference (ms)", ascending=True)
            if not df_lat.empty:
                fig_lat = px.bar(
                    df_lat,
                    x="Inference (ms)",
                    y="Model",
                    orientation="h",
                    color="Model",
                    color_discrete_sequence=CHART_PALETTE,
                    text_auto=".3f",
                )
                fig_lat.update_layout(showlegend=False)
                apply_plotly_theme(fig_lat, title="Inference Time per Sample (Lower is Better)", height=330)
                st.plotly_chart(fig_lat, use_container_width=True, config={"displayModeBar": False})
    else:
        render_empty_state(
            "No Evaluated Models Yet",
            "Train models on Dataset & Training or evaluate local LLMs below to populate comparisons.",
        )

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    # Preserved Ollama / Gemma / Llama 3 evaluation panel
    with st.expander("Evaluate Pretrained LLMs (Gemma & Llama 3 via Ollama)"):
        _render_llm_evaluator()
