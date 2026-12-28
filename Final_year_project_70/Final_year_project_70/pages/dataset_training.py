"""Page 2: Dataset & Training — consolidated clean two-section workspace."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Tuple

import plotly.graph_objects as go
import streamlit as st

from config import (
    CANDIDATE_GROUP_COLUMNS,
    CANDIDATE_TIMESTAMP_COLUMNS,
    DEEP_LEARNING_MODELS,
    DEFAULT_CNN_CONFIG,
    DEFAULT_NN_CONFIG,
    DEFAULT_RF_CONFIG,
    DEFAULT_XGB_CONFIG,
    MODEL_BASELINE_MLP,
    MODEL_CUSTOM_ATTENTION,
    MODEL_DISPLAY_NAMES,
    MODEL_RANDOM_FOREST,
    MODEL_TABULAR_CNN,
    MODEL_XGBOOST,
    RAW_DATA_DIR,
    SYNTHETIC_DATASET_NAME,
    TRAINABLE_MODELS,
)
from src.data.dataset_analysis import analyze_dataset
from src.data.loader import detect_label_column, generate_synthetic_cicids_sample, list_raw_csv_files
from src.data.preprocessing import PreprocessingConfig, run_preprocessing_pipeline
from src.training.hyperparameter_tuning import tune_model_optuna
from src.training.trainer import train_and_evaluate
from src.ui_cache import (
    cached_load_csv_bytes,
    cached_load_local_csvs,
    get_dataset_metadata,
    get_processed_dataset_cached,
    get_runtime_capabilities,
)
from src.ui_theme import (
    COLORS,
    apply_plotly_theme,
    render_empty_state,
    render_page_header,
    render_section_header,
)
from src.utils.helpers import format_duration

# Thread-safe background training state (prevents UI freezing & duplicate clicks)
_LOCK = threading.Lock()
_JOB: Dict[str, Any] = {
    "status": "idle",  # idle | running | completed | failed
    "model_key": None,
    "model_name": None,
    "progress": 0.0,
    "epoch": 0,
    "total_epochs": 0,
    "train_loss": None,
    "val_loss": None,
    "val_acc": None,
    "message": "",
    "history": None,
    "result": None,
    "error": None,
}


def _set_job(**kwargs: Any) -> None:
    with _LOCK:
        _JOB.update(kwargs)


def _get_job() -> Dict[str, Any]:
    with _LOCK:
        return dict(_JOB)


def _train_worker(model_key: str, data: Dict[str, Any], cfg: Dict[str, Any]) -> None:
    def _on_progress(update: Dict[str, Any]) -> None:
        _set_job(
            progress=float(update.get("progress", 0.0)),
            epoch=int(update.get("epoch", 0)),
            total_epochs=int(update.get("total_epochs", 0)),
            train_loss=update.get("train_loss"),
            val_loss=update.get("val_loss"),
            val_acc=update.get("val_acc"),
            message=str(update.get("message", "")),
            history=update.get("history"),
        )

    try:
        out = train_and_evaluate(
            model_key=model_key,
            X_train=data["X_train"],
            y_train=data["y_train"],
            X_val=data["X_val"],
            y_val=data["y_val"],
            X_test=data["X_test"],
            y_test=data["y_test"],
            config=cfg,
            dataset_meta=data["metadata"],
            progress_cb=_on_progress,
            save_artifact=True,
            log_experiment=True,
        )
        _set_job(
            status="completed",
            progress=1.0,
            history=out.get("history"),
            result=out,
            message=f"Completed training {MODEL_DISPLAY_NAMES[model_key]}.",
        )
    except Exception as exc:
        _set_job(
            status="failed",
            error=str(exc),
            message=f"Training failed: {exc}",
        )


def _render_training_chart(history: Dict[str, Any]) -> None:
    if not history or not history.get("epoch"):
        return
    c1, c2 = st.columns(2)
    with c1:
        fig_l = go.Figure()
        fig_l.add_trace(
            go.Scatter(x=history["epoch"], y=history["train_loss"], name="Train Loss", line=dict(color=COLORS["cyan"], width=2))
        )
        fig_l.add_trace(
            go.Scatter(x=history["epoch"], y=history["val_loss"], name="Val Loss", line=dict(color=COLORS["warning"], width=2))
        )
        fig_l.update_xaxes(title_text="Epoch")
        fig_l.update_yaxes(title_text="Loss")
        apply_plotly_theme(fig_l, title="Loss Curve", height=270)
        st.plotly_chart(fig_l, use_container_width=True, config={"displayModeBar": False})
    with c2:
        fig_a = go.Figure()
        fig_a.add_trace(
            go.Scatter(x=history["epoch"], y=history["train_acc"], name="Train Acc", line=dict(color=COLORS["success"], width=2))
        )
        fig_a.add_trace(
            go.Scatter(x=history["epoch"], y=history["val_acc"], name="Val Acc", line=dict(color=COLORS["blue"], width=2))
        )
        fig_a.update_xaxes(title_text="Epoch")
        fig_a.update_yaxes(title_text="Accuracy", range=[0, 1.03])
        apply_plotly_theme(fig_a, title="Accuracy Curve", height=270)
        st.plotly_chart(fig_a, use_container_width=True, config={"displayModeBar": False})


def render() -> None:
    meta = get_dataset_metadata()
    caps = get_runtime_capabilities()
    job = _get_job()
    is_training = job["status"] == "running"

    render_page_header(
        title="Dataset & Training",
        description="Upload and preprocess CICIDS2018 network flow CSV files, then train detection models.",
        status_text="Training In Progress" if is_training else ("Preprocessed" if meta else "No Dataset"),
        status_kind="info" if is_training else ("ok" if meta else "warn"),
    )

    # =========================================================================
    # SECTION A: DATASET
    # =========================================================================
    render_section_header("Section A — Dataset", badge="Anti-Leakage Pipeline")

    uploaded_files = st.file_uploader(
        "Upload CSV file(s) (CICIDS2018 compatible)",
        type=["csv"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        file_tuples: Tuple[Tuple[str, bytes], ...] = tuple(
            (f.name, f.getvalue()) for f in uploaded_files
        )
        sig = tuple((name, len(raw)) for name, raw in file_tuples)
        if st.session_state.get("_last_upload_sig") != sig:
            with st.spinner("Loading and normalizing CSV file(s)..."):
                try:
                    df_up, warnings = cached_load_csv_bytes(file_tuples, max_rows=None)
                    st.session_state["raw_df"] = df_up
                    st.session_state["raw_filename"] = ", ".join(f.name for f in uploaded_files)
                    st.session_state["raw_dataset_name"] = "CICIDS2018"
                    st.session_state["raw_is_synthetic"] = False
                    st.session_state["_last_upload_sig"] = sig
                    for w in warnings:
                        st.warning(w)
                except Exception as exc:
                    st.error(f"Could not read uploaded CSV file(s): {exc}")

    # Secondary loading options kept collapsed for minimal visual noise
    with st.expander("Other Data Sources (Local data/raw/ or Synthetic Test Dataset)"):
        src_tab1, src_tab2 = st.tabs(["Load from data/raw/", "Synthetic Test Data (Dev Only)"])
        with src_tab1:
            raw_files = list_raw_csv_files()
            if raw_files:
                selected = st.multiselect(
                    "Select CSV files",
                    options=[f.name for f in raw_files],
                    default=[f.name for f in raw_files],
                )
                row_lim = st.number_input(
                    "Max rows per file (0 = all)", min_value=0, max_value=5_000_000, value=50_000, step=10_000
                )
                if st.button("Load Local CSV Files", disabled=not selected, use_container_width=True):
                    sig_local = tuple(
                        (str(RAW_DATA_DIR / n), (RAW_DATA_DIR / n).stat().st_mtime) for n in selected
                    )
                    with st.spinner("Loading local CSV files..."):
                        try:
                            df_loc, warnings = cached_load_local_csvs(
                                sig_local, max_rows=int(row_lim) if row_lim > 0 else None
                            )
                            st.session_state["raw_df"] = df_loc
                            st.session_state["raw_filename"] = ", ".join(selected)
                            st.session_state["raw_dataset_name"] = "CICIDS2018"
                            st.session_state["raw_is_synthetic"] = False
                            st.success(f"Loaded {len(df_loc):,} records.")
                            for w in warnings:
                                st.warning(w)
                        except Exception as exc:
                            st.error(f"Failed to load local files: {exc}")
            else:
                st.caption(f"Place CICIDS2018 CSV files inside `{RAW_DATA_DIR}` to load directly.")
        with src_tab2:
            st.warning("Strictly for software testing. Never report synthetic metrics as CICIDS2018 research findings.")
            n_synth = st.slider("Sample rows", 500, 8000, 3000, 500)
            if st.button("Generate Synthetic Test Dataset", use_container_width=True):
                df_s = generate_synthetic_cicids_sample(n_samples=n_synth, attack_ratio=0.35)
                st.session_state["raw_df"] = df_s
                st.session_state["raw_filename"] = f"{SYNTHETIC_DATASET_NAME}.csv"
                st.session_state["raw_dataset_name"] = SYNTHETIC_DATASET_NAME
                st.session_state["raw_is_synthetic"] = True
                st.success(f"Generated {len(df_s):,} synthetic test rows.")

    raw_df = st.session_state.get("raw_df")
    filename_display = st.session_state.get("raw_filename") or (meta.get("dataset_name") if meta else "None")
    rec_count = len(raw_df) if raw_df is not None else (int(meta["clean_rows"]) if meta else 0)
    feat_count = (
        max(0, raw_df.shape[1] - 1)
        if raw_df is not None
        else (int(meta["selected_feature_count"]) if meta else 0)
    )
    prep_status = "Complete" if meta else "Pending"

    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Uploaded / Active File", filename_display if len(str(filename_display)) <= 24 else str(filename_display)[:21] + "...")
    d2.metric("Records", f"{rec_count:,}")
    d3.metric("Features", f"{feat_count}")
    d4.metric("Preprocessing", prep_status)

    # Preprocessing controls & Preview button (cleanly spaced, never overlapping)
    if raw_df is not None:
        if st.session_state.get("raw_is_synthetic"):
            st.warning("Loaded data is **SYNTHETIC_TEST_ONLY** — not real CICIDS2018 traffic.")

        all_cols = list(raw_df.columns)
        detected = detect_label_column(raw_df)
        lbl_idx = all_cols.index(detected) if detected in all_cols else len(all_cols) - 1

        pc1, pc2, pc3 = st.columns(3)
        with pc1:
            label_col = st.selectbox("Target Label Column", options=all_cols, index=lbl_idx)
        with pc2:
            split_default = 0 if "source_file" in raw_df.columns and raw_df["source_file"].nunique() >= 3 else 2
            split_strategy = st.selectbox(
                "Split Strategy",
                options=["group", "time", "stratified"],
                index=split_default,
                help="Group/time splits prevent leakage across correlated sessions.",
            )
        with pc3:
            scaler_type = st.selectbox("Scaler (fit on train only)", options=["standard", "robust", "minmax"], index=0)

        btn_prev, btn_prep = st.columns(2)
        with btn_prev:
            if st.button("Preview Dataset", use_container_width=True):
                st.session_state["show_ds_preview"] = not st.session_state.get("show_ds_preview", False)
        with btn_prep:
            run_prep = st.button("Preprocess Dataset", type="primary", use_container_width=True)

        if st.session_state.get("show_ds_preview"):
            stats = analyze_dataset(raw_df, label_column=label_col)
            st.caption(
                f"Missing values: **{stats['total_missing']:,}** | "
                f"Infinite values: **{stats['total_infinite']:,}** | "
                f"Duplicates: **{stats['duplicate_records']:,}** | "
                f"Benign: **{stats['benign_count']:,}** | Attack: **{stats['attack_count']:,}**"
            )
            st.dataframe(raw_df.head(15), use_container_width=True, hide_index=True)

        if run_prep:
            grp_col = (
                "source_file"
                if "source_file" in raw_df.columns
                else next((c for c in CANDIDATE_GROUP_COLUMNS if c in raw_df.columns), None)
            )
            tm_col = next((c for c in CANDIDATE_TIMESTAMP_COLUMNS if c in raw_df.columns), None)
            cfg = PreprocessingConfig(
                label_column=label_col,
                split_strategy=split_strategy,
                group_column=grp_col if split_strategy == "group" else None,
                time_column=tm_col if split_strategy == "time" else None,
                scaler_type=scaler_type,
                feature_selection="variance",
                dataset_name=st.session_state.get("raw_dataset_name", "CICIDS2018"),
            )
            with st.spinner("Running leakage-free preprocessing pipeline..."):
                try:
                    res = run_preprocessing_pipeline(raw_df, cfg, save_artifacts=True)
                    m = res["metadata"]
                    st.success(
                        f"Preprocessing complete — **{m['clean_rows']:,}** clean rows, "
                        f"**{m['selected_feature_count']}** features, split: `{m['actual_split_strategy']}`."
                    )
                    meta = m
                except Exception as exc:
                    st.error(f"Preprocessing failed: {exc}")
    elif meta:
        if st.button("View Active Dataset Summary", use_container_width=False):
            st.session_state["show_meta_preview"] = not st.session_state.get("show_meta_preview", False)
        if st.session_state.get("show_meta_preview"):
            sp = meta["splits"]
            st.caption(
                f"Train: **{sp['train']['size']:,}** | Val: **{sp['val']['size']:,}** | "
                f"Test: **{sp['test']['size']:,}** | Split: `{meta.get('actual_split_strategy')}`"
            )
    else:
        render_empty_state(
            "No Dataset Uploaded",
            "Upload one or more CICIDS2018 CSV files above (or expand Other Data Sources).",
        )

    st.markdown("<div style='height:1.4rem'></div>", unsafe_allow_html=True)

    # =========================================================================
    # SECTION B: TRAIN JARVIS
    # =========================================================================
    render_section_header(
        "Section B — Train JARVIS",
        badge=f"Compute: {caps['device']['device'].upper()}",
    )

    processed_data = get_processed_dataset_cached()
    can_train = processed_data is not None and not is_training

    model_key = st.selectbox(
        "Select Model",
        options=TRAINABLE_MODELS,
        format_func=lambda k: MODEL_DISPLAY_NAMES[k],
    )

    xgb_missing = model_key == MODEL_XGBOOST and not caps["xgboost"]
    torch_missing = model_key in DEEP_LEARNING_MODELS and not caps["device"]["torch_available"]
    if xgb_missing:
        st.error("`xgboost` is not installed. Run `pip install xgboost` to enable this model.")
    if torch_missing:
        st.error("`torch` is not installed. Run `pip install torch` to train neural networks.")

    train_cfg: Dict[str, Any] = {}
    t1, t2, t3 = st.columns(3)
    if model_key in DEEP_LEARNING_MODELS:
        with t1:
            epochs = st.number_input("Epochs", min_value=1, max_value=150, value=int(DEFAULT_NN_CONFIG["epochs"]), step=1)
        with t2:
            batch_size = st.selectbox("Batch Size", options=[64, 128, 256, 512, 1024], index=2)
        with t3:
            lr = st.number_input("Learning Rate", min_value=0.00001, max_value=0.1, value=float(DEFAULT_NN_CONFIG["learning_rate"]), format="%.5f")
        train_cfg = {
            **({} if model_key != MODEL_TABULAR_CNN else DEFAULT_CNN_CONFIG),
            **(DEFAULT_NN_CONFIG if model_key != MODEL_TABULAR_CNN else {}),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "learning_rate": float(lr),
        }
        if model_key == MODEL_BASELINE_MLP:
            train_cfg = {
                "hidden_dims": DEFAULT_NN_CONFIG["hidden_dims"],
                "dropout": DEFAULT_NN_CONFIG["dropout"],
                "activation": DEFAULT_NN_CONFIG["activation"],
                "use_batch_norm": DEFAULT_NN_CONFIG["use_batch_norm"],
                "epochs": int(epochs),
                "batch_size": int(batch_size),
                "learning_rate": float(lr),
                "weight_decay": DEFAULT_NN_CONFIG["weight_decay"],
                "early_stopping_patience": DEFAULT_NN_CONFIG["early_stopping_patience"],
                "use_class_weight": True,
                "decision_threshold": 0.5,
            }
    elif model_key == MODEL_RANDOM_FOREST:
        with t1:
            n_est = st.number_input("Trees (n_estimators)", min_value=10, max_value=600, value=int(DEFAULT_RF_CONFIG["n_estimators"]), step=25)
        with t2:
            max_d = st.number_input("Max Depth", min_value=2, max_value=50, value=int(DEFAULT_RF_CONFIG["max_depth"]), step=2)
        with t3:
            min_s = st.number_input("Min Samples Split", min_value=2, max_value=20, value=int(DEFAULT_RF_CONFIG["min_samples_split"]), step=1)
        train_cfg = {
            "n_estimators": int(n_est),
            "max_depth": int(max_d),
            "min_samples_split": int(min_s),
            "class_weight": "balanced",
        }
    elif model_key == MODEL_XGBOOST:
        with t1:
            n_est = st.number_input("Estimators", min_value=10, max_value=600, value=int(DEFAULT_XGB_CONFIG["n_estimators"]), step=25)
        with t2:
            max_d = st.number_input("Max Depth", min_value=2, max_value=15, value=int(DEFAULT_XGB_CONFIG["max_depth"]), step=1)
        with t3:
            lr = st.number_input("Learning Rate", min_value=0.005, max_value=0.5, value=float(DEFAULT_XGB_CONFIG["learning_rate"]), format="%.4f")
        train_cfg = {
            "n_estimators": int(n_est),
            "max_depth": int(max_d),
            "learning_rate": float(lr),
            "subsample": DEFAULT_XGB_CONFIG["subsample"],
            "colsample_bytree": DEFAULT_XGB_CONFIG["colsample_bytree"],
        }

    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)

    disable_reason = None
    if processed_data is None:
        disable_reason = "Upload and preprocess a dataset in Section A before starting training."
    elif is_training:
        disable_reason = "A training job is currently running. Please wait for it to complete."

    btn_label = "Train JARVIS" if model_key == MODEL_CUSTOM_ATTENTION else f"Train {MODEL_DISPLAY_NAMES[model_key]}"
    start_btn = st.button(
        btn_label if not is_training else "Training Running...",
        type="primary",
        disabled=(not can_train or xgb_missing or torch_missing),
        use_container_width=True,
    )
    if disable_reason:
        st.caption(disable_reason)

    if start_btn and processed_data is not None:
        _set_job(
            status="running",
            model_key=model_key,
            model_name=MODEL_DISPLAY_NAMES[model_key],
            progress=0.04,
            epoch=0,
            total_epochs=int(train_cfg.get("epochs", 1)),
            train_loss=None,
            val_loss=None,
            val_acc=None,
            message=f"Initializing {MODEL_DISPLAY_NAMES[model_key]}...",
            history=None,
            result=None,
            error=None,
        )
        threading.Thread(
            target=_train_worker, args=(model_key, processed_data, train_cfg), daemon=True
        ).start()
        st.rerun()

    # Live Animated Training Experience (strictly real backend values)
    job = _get_job()
    if job["status"] == "running":
        st.markdown(
            f"""
            <div class="ng-training-banner">
                <div class="ng-spinner"></div>
                <div>
                    <strong style="color:{COLORS['cyan']};">Training {job['model_name']}</strong><br/>
                    <span style="color:{COLORS['muted']};">{job['message']}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(float(job["progress"]), 0.0), 1.0))

        if job.get("epoch", 0) > 0:
            m1, m2, m3 = st.columns(3)
            m1.metric("Epoch", f"{job['epoch']} / {job['total_epochs']}")
            m2.metric("Current Loss", f"{job['val_loss']:.4f}" if job.get("val_loss") is not None else "—")
            m3.metric("Val Accuracy", f"{job['val_acc'] * 100:.2f}%" if job.get("val_acc") is not None else "—")
            _render_training_chart(job.get("history"))

        time.sleep(0.8)
        st.rerun()

    elif job["status"] == "failed":
        st.error(f"**Training Error ({job['model_name']}):** {job.get('error')}")

    elif job["status"] == "completed" and job.get("result"):
        rec = job["result"]["record"]
        rm = rec["metrics"]
        re = rec["efficiency"]
        st.success(
            f"**{rec['model_name']}** trained and saved successfully "
            f"({format_duration(re.get('training_time_sec'))})."
        )
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Accuracy", f"{rm['accuracy'] * 100:.2f}%")
        s2.metric("Precision", f"{rm['precision']:.4f}")
        s3.metric("Recall", f"{rm['recall']:.4f}")
        s4.metric("F1-Score", f"{rm['f1_score']:.4f}")
        if job.get("history"):
            _render_training_chart(job.get("history"))

    # Advanced Optuna Tuning preserved inside a subtle collapsed expander
    if processed_data is not None and not is_training:
        with st.expander("Advanced: Hyperparameter Optimization (Optuna — Validation Split Only)"):
            st.caption("Tunes hyperparameters using Train/Val splits only; test set is never accessed.")
            opt_model = st.selectbox(
                "Model to Tune",
                options=[MODEL_CUSTOM_ATTENTION, MODEL_BASELINE_MLP, MODEL_RANDOM_FOREST, MODEL_XGBOOST],
                format_func=lambda k: MODEL_DISPLAY_NAMES[k],
                key="optuna_model_sel",
            )
            n_trials = st.slider("Number of Trials", min_value=3, max_value=20, value=6)
            if st.button("Run Optuna Search", use_container_width=True):
                with st.spinner(f"Running {n_trials} Optuna validation trials..."):
                    try:
                        opt_res = tune_model_optuna(
                            model_key=opt_model,
                            X_train=processed_data["X_train"],
                            y_train=processed_data["y_train"],
                            X_val=processed_data["X_val"],
                            y_val=processed_data["y_val"],
                            n_trials=n_trials,
                        )
                        st.success(
                            f"Best validation F1: **{opt_res['best_val_f1']:.4f}** "
                            f"across {opt_res['n_trials_completed']} trials."
                        )
                        st.json(opt_res["best_params"])
                    except Exception as exc:
                        st.error(f"Optuna tuning failed: {exc}")
