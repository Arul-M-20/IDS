"""Network Intrusion Detection System — Minimal 5-Page SOC Streamlit Entrypoint."""

from __future__ import annotations

import streamlit as st

from config import APP_VERSION
from pages import (
    dataset_training,
    model_comparison,
    overview,
    research_results,
    traffic_detection,
)
from src.ui_cache import get_experiments_cached, get_runtime_capabilities, get_saved_models_cached
from src.ui_theme import inject_custom_css

st.set_page_config(
    page_title="JARVIS – Intelligent Network Intrusion Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

PAGES = {
    "Overview": overview.render,
    "Dataset & Training": dataset_training.render,
    "Traffic Detection": traffic_detection.render,
    "Model Comparison": model_comparison.render,
    "Research Results": research_results.render,
}

with st.sidebar:
    st.markdown(
        f"""
        <div class="ng-brand-wrap">
            <div class="ng-brand-row">
                <div class="ng-brand-mark">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none"
                         stroke="#22D3EE" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M12 2l8 4v6c0 5-3.5 8.5-8 10-4.5-1.5-8-5-8-10V6l8-4z"/>
                        <path d="M9 12l2 2 4-4"/>
                    </svg>
                </div>
                <div>
                    <div class="ng-brand-title">JARVIS</div>
                    <div class="ng-brand-sub">Intelligent NIDS • v{APP_VERSION}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_page = st.radio(
        "Navigation",
        options=list(PAGES.keys()),
        label_visibility="collapsed",
    )

    caps = get_runtime_capabilities()
    saved_count = sum(1 for m in get_saved_models_cached() if m.get("exists"))
    exp_count = len(get_experiments_cached())

    st.markdown(
        f"""
        <div class="ng-sidebar-meta">
            <div>Compute: <strong>{caps['device']['device'].upper()}</strong></div>
            <div>Saved Models: <strong>{saved_count}</strong></div>
            <div>Evaluated Runs: <strong>{exp_count}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Render active section
PAGES[selected_page]()
