"""Premium minimal SOC design system, 3D floating cards, and Plotly styling.

Strict colour palette:
    Primary background:   #0B1220
    Secondary background: #111C2E
    Card background:      #172438
    Primary accent:       #22D3EE  (cyan — interactive controls)
    Secondary accent:     #3B82F6  (blue)
    Primary text:         #F8FAFC
    Secondary text:       #94A3B8
    Success:              #22C55E  (exclusively benign & success)
    Danger:               #EF4444  (exclusively attacks & errors)
    Warning:              #F59E0B  (warnings)
    Border:               #26364D
"""

from __future__ import annotations

import html
from typing import Optional

import plotly.graph_objects as go
import streamlit as st

COLORS = {
    "bg": "#0B1220",
    "surface": "#111C2E",
    "card": "#172438",
    "cyan": "#22D3EE",
    "blue": "#3B82F6",
    "text": "#F8FAFC",
    "muted": "#94A3B8",
    "success": "#22C55E",
    "danger": "#EF4444",
    "warning": "#F59E0B",
    "border": "#26364D",
}

# Controlled palette for multi-model charts (no rainbow colours)
CHART_PALETTE = ["#22D3EE", "#3B82F6", "#60A5FA", "#0EA5E9", "#94A3B8", "#38BDF8"]


def inject_custom_css() -> None:
    """Inject consistent, responsive SOC styling without breaking Streamlit widgets."""
    st.markdown(
        f"""
        <style>
        /* ---- Subtle animated SOC grid background ---- */
        @keyframes ng-grid-drift {{
            0%   {{ background-position: 0px 0px, 0px 0px; }}
            100% {{ background-position: 48px 48px, 48px 48px; }}
        }}
        @keyframes ng-pulse {{
            0%, 100% {{ opacity: 1; box-shadow: 0 0 0 0 rgba(34, 197, 94, 0.55); }}
            50%      {{ opacity: 0.78; box-shadow: 0 0 0 7px rgba(34, 197, 94, 0); }}
        }}
        @keyframes ng-pulse-amber {{
            0%, 100% {{ opacity: 1; box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.5); }}
            50%      {{ opacity: 0.78; box-shadow: 0 0 0 7px rgba(245, 158, 11, 0); }}
        }}
        @keyframes ng-pulse-cyan {{
            0%, 100% {{ opacity: 1; box-shadow: 0 0 0 0 rgba(34, 211, 238, 0.55); }}
            50%      {{ opacity: 0.8; box-shadow: 0 0 0 8px rgba(34, 211, 238, 0); }}
        }}
        @keyframes ng-float {{
            0%, 100% {{ transform: translateY(0px); }}
            50%      {{ transform: translateY(-4px); }}
        }}
        @keyframes ng-fade-in {{
            from {{ opacity: 0; transform: translateY(6px); }}
            to   {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes ng-spin-slow {{
            from {{ transform: rotate(0deg); }}
            to   {{ transform: rotate(360deg); }}
        }}

        /* Respect reduced-motion accessibility preference */
        @media (prefers-reduced-motion: reduce) {{
            .stApp, .ng-kpi-3d, .ng-dot, .ng-spinner, .ng-page-header {{
                animation: none !important;
                transition: none !important;
            }}
        }}

        .stApp {{
            background-color: {COLORS["bg"]};
            background-image:
                linear-gradient(rgba(38, 54, 77, 0.22) 1px, transparent 1px),
                linear-gradient(90deg, rgba(38, 54, 77, 0.22) 1px, transparent 1px),
                radial-gradient(ellipse at 78% 12%, rgba(34, 211, 238, 0.08), transparent 46%),
                radial-gradient(ellipse at 12% 88%, rgba(59, 130, 246, 0.08), transparent 48%);
            background-size: 48px 48px, 48px 48px, 100% 100%, 100% 100%;
            color: {COLORS["text"]};
            animation: ng-grid-drift 42s linear infinite;
        }}

        .block-container {{
            padding: 1.5rem 2.2rem 3rem 2.2rem;
            max-width: 1360px;
        }}

        /* ---- Sidebar ---- */
        section[data-testid="stSidebar"] {{
            background-color: {COLORS["surface"]};
            border-right: 1px solid {COLORS["border"]};
            min-width: 248px;
        }}
        section[data-testid="stSidebar"] > div:first-child {{
            padding-top: 1.5rem;
        }}
        .ng-brand-wrap {{
            padding: 0 0.25rem 1.15rem 0.25rem;
            border-bottom: 1px solid {COLORS["border"]};
            margin-bottom: 1.1rem;
        }}
        .ng-brand-row {{
            display: flex;
            align-items: center;
            gap: 0.65rem;
        }}
        .ng-brand-mark {{
            width: 34px;
            height: 34px;
            border-radius: 9px;
            background: rgba(34, 211, 238, 0.12);
            border: 1px solid rgba(34, 211, 238, 0.35);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .ng-brand-title {{
            font-size: 1.05rem;
            font-weight: 700;
            color: {COLORS["text"]};
            letter-spacing: 0.02em;
            line-height: 1.2;
        }}
        .ng-brand-sub {{
            font-size: 0.72rem;
            color: {COLORS["muted"]};
            margin-top: 0.15rem;
        }}

        /* Clean sidebar radio navigation items */
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 0.35rem;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            width: 100%;
            box-sizing: border-box;
            padding: 0.62rem 0.85rem;
            border-radius: 10px;
            border: 1px solid transparent;
            background: transparent;
            cursor: pointer;
            transition: background-color 0.18s ease, border-color 0.18s ease, transform 0.18s ease;
            margin: 0 !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background: rgba(34, 211, 238, 0.06);
            border-color: {COLORS["border"]};
            transform: translateX(2px);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
            background: rgba(34, 211, 238, 0.12);
            border-color: rgba(34, 211, 238, 0.48);
            box-shadow: 0 0 18px rgba(34, 211, 238, 0.10);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {{
            display: none;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label p {{
            font-size: 0.9rem !important;
            font-weight: 500 !important;
            color: {COLORS["muted"]} !important;
            margin: 0 !important;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {{
            color: {COLORS["cyan"]} !important;
            font-weight: 600 !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:focus {{
            outline: none !important;
            box-shadow: none !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:not(:has(input:checked)):focus-visible {{
            outline: 1.5px solid {COLORS["cyan"]} !important;
        }}

        .ng-sidebar-meta {{
            margin-top: 1.5rem;
            padding: 0.85rem 0.9rem;
            border-radius: 10px;
            background: {COLORS["card"]};
            border: 1px solid {COLORS["border"]};
            font-size: 0.78rem;
            color: {COLORS["muted"]};
            line-height: 1.7;
        }}
        .ng-sidebar-meta strong {{
            color: {COLORS["text"]};
            font-weight: 600;
        }}

        /* ---- Page Header ---- */
        .ng-page-header {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            padding: 1.1rem 1.4rem;
            margin-bottom: 1.4rem;
            background: rgba(23, 36, 56, 0.82);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border: 1px solid {COLORS["border"]};
            border-radius: 14px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
            animation: ng-fade-in 0.35s ease;
        }}
        .ng-page-title {{
            font-size: 1.48rem !important;
            font-weight: 700 !important;
            color: {COLORS["text"]} !important;
            margin: 0 !important;
            padding: 0 !important;
            line-height: 1.25 !important;
            letter-spacing: -0.015em !important;
        }}
        .ng-page-desc {{
            font-size: 0.88rem;
            color: {COLORS["muted"]};
            margin: 0.28rem 0 0 0;
            line-height: 1.4;
        }}

        /* ---- Animated Status Pill ---- */
        .ng-status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.38rem 0.82rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            white-space: nowrap;
            border: 1px solid {COLORS["border"]};
            background: {COLORS["surface"]};
            color: {COLORS["text"]};
        }}
        .ng-status-pill.ok {{
            border-color: rgba(34, 197, 94, 0.45);
            background: rgba(34, 197, 94, 0.10);
            color: {COLORS["success"]};
        }}
        .ng-status-pill.warn {{
            border-color: rgba(245, 158, 11, 0.45);
            background: rgba(245, 158, 11, 0.10);
            color: {COLORS["warning"]};
        }}
        .ng-status-pill.danger {{
            border-color: rgba(239, 68, 68, 0.45);
            background: rgba(239, 68, 68, 0.10);
            color: {COLORS["danger"]};
        }}
        .ng-status-pill.info {{
            border-color: rgba(34, 211, 238, 0.45);
            background: rgba(34, 211, 238, 0.10);
            color: {COLORS["cyan"]};
        }}
        .ng-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
            flex-shrink: 0;
        }}
        .ng-dot.ok {{ background: {COLORS["success"]}; animation: ng-pulse 2.2s infinite; }}
        .ng-dot.warn {{ background: {COLORS["warning"]}; animation: ng-pulse-amber 2.2s infinite; }}
        .ng-dot.info {{ background: {COLORS["cyan"]}; animation: ng-pulse-cyan 2.2s infinite; }}
        .ng-dot.danger {{ background: {COLORS["danger"]}; }}

        /* ---- Floating 3D Metric Cards ---- */
        .ng-kpi-stage {{
            perspective: 950px;
            height: 100%;
            margin-bottom: 0.9rem;
        }}
        .ng-kpi-3d {{
            position: relative;
            background: rgba(23, 36, 56, 0.86);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border: 1px solid {COLORS["border"]};
            border-radius: 14px;
            padding: 1.1rem 1.2rem;
            min-height: 144px;
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transform-style: preserve-3d;
            box-shadow: 0 12px 28px rgba(2, 6, 23, 0.42), inset 0 1px 0 rgba(248, 250, 252, 0.04);
            transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.28s ease, box-shadow 0.28s ease;
            animation: ng-float 6.5s ease-in-out infinite;
            overflow: hidden;
        }}
        .ng-kpi-3d::before {{
            content: "";
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 2px;
            background: var(--accent, {COLORS["cyan"]});
            opacity: 0.85;
        }}
        .ng-kpi-3d:hover {{
            transform: translateY(-5px) rotateX(4deg) rotateY(-3deg);
            border-color: var(--accent, {COLORS["cyan"]});
            box-shadow: 0 20px 38px rgba(2, 6, 23, 0.55), 0 0 22px var(--glow, rgba(34, 211, 238, 0.16));
            animation-play-state: paused;
        }}
        .ng-kpi-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
        }}
        .ng-kpi-label {{
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: {COLORS["muted"]};
            line-height: 1.3;
        }}
        .ng-kpi-icon {{
            width: 30px;
            height: 30px;
            border-radius: 8px;
            background: rgba(17, 28, 46, 0.9);
            border: 1px solid {COLORS["border"]};
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .ng-kpi-val {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {COLORS["text"]};
            line-height: 1.2;
            margin: 0.45rem 0 0.25rem 0;
            font-variant-numeric: tabular-nums;
            word-break: break-word;
        }}
        .ng-kpi-sub {{
            font-size: 0.78rem;
            color: {COLORS["muted"]};
            line-height: 1.3;
        }}

        /* ---- Glass Panels & Section Headings ---- */
        .ng-section-hdr {{
            font-size: 1rem;
            font-weight: 600;
            color: {COLORS["text"]};
            margin: 1.2rem 0 0.75rem 0;
            padding-bottom: 0.45rem;
            border-bottom: 1px solid {COLORS["border"]};
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
        }}
        .ng-panel {{
            background: rgba(23, 36, 56, 0.80);
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
            border: 1px solid {COLORS["border"]};
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 1rem;
            box-shadow: 0 8px 24px rgba(2, 6, 23, 0.30);
        }}
        .ng-status-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.75rem;
            padding: 0.68rem 0.9rem;
            border-radius: 10px;
            background: {COLORS["surface"]};
            border: 1px solid {COLORS["border"]};
            margin-bottom: 0.5rem;
        }}
        .ng-status-name {{
            font-size: 0.85rem;
            font-weight: 600;
            color: {COLORS["text"]};
        }}
        .ng-status-detail {{
            font-size: 0.74rem;
            color: {COLORS["muted"]};
            margin-top: 0.1rem;
        }}
        .ng-empty {{
            background: {COLORS["surface"]};
            border: 1px dashed {COLORS["border"]};
            border-radius: 12px;
            padding: 1.65rem 1.25rem;
            text-align: center;
            color: {COLORS["muted"]};
            font-size: 0.88rem;
            line-height: 1.5;
            margin: 0.4rem 0 0.8rem 0;
        }}
        .ng-empty strong {{
            color: {COLORS["text"]};
            display: block;
            margin-bottom: 0.25rem;
            font-size: 0.94rem;
        }}

        /* ---- Result Panel (Manual Detection) ---- */
        .ng-result-panel {{
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
            margin: 1rem 0 1.2rem 0;
            border: 1px solid {COLORS["border"]};
            animation: ng-fade-in 0.3s ease;
        }}
        .ng-result-panel.benign {{
            background: rgba(34, 197, 94, 0.10);
            border-color: rgba(34, 197, 94, 0.55);
            box-shadow: 0 0 28px rgba(34, 197, 94, 0.12);
        }}
        .ng-result-panel.attack {{
            background: rgba(239, 68, 68, 0.10);
            border-color: rgba(239, 68, 68, 0.55);
            box-shadow: 0 0 28px rgba(239, 68, 68, 0.14);
        }}
        .ng-result-label {{
            font-size: 0.76rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: {COLORS["muted"]};
            font-weight: 600;
        }}
        .ng-result-class {{
            font-size: 1.9rem;
            font-weight: 800;
            margin: 0.2rem 0 0.75rem 0;
            letter-spacing: 0.02em;
        }}
        .ng-result-meta {{
            display: flex;
            flex-wrap: wrap;
            gap: 1.5rem;
            font-size: 0.88rem;
            color: {COLORS["text"]};
        }}
        .ng-result-meta span {{
            color: {COLORS["muted"]};
            display: block;
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 0.15rem;
        }}

        /* ---- Training Animated Banner ---- */
        .ng-training-banner {{
            display: flex;
            align-items: center;
            gap: 0.8rem;
            padding: 0.85rem 1.05rem;
            border-radius: 10px;
            background: rgba(34, 211, 238, 0.08);
            border: 1px solid rgba(34, 211, 238, 0.42);
            margin: 0.65rem 0 0.9rem 0;
            color: {COLORS["text"]};
            font-size: 0.88rem;
        }}
        .ng-spinner {{
            width: 18px;
            height: 18px;
            border-radius: 50%;
            border: 2.5px solid rgba(34, 211, 238, 0.22);
            border-top-color: {COLORS["cyan"]};
            animation: ng-spin-slow 0.9s linear infinite;
            flex-shrink: 0;
        }}

        /* ---- Button Audit & Standardization ---- */
        div.stButton > button,
        div.stDownloadButton > button,
        div[data-testid="stFormSubmitButton"] > button {{
            min-height: 44px;
            padding: 0.55rem 1.25rem;
            border-radius: 10px;
            font-weight: 600;
            font-size: 0.88rem;
            line-height: 1.3;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            text-align: center;
            white-space: normal;
            overflow-wrap: break-word;
            gap: 0.4rem;
            border: 1px solid {COLORS["border"]};
            background-color: {COLORS["card"]};
            color: {COLORS["text"]};
            transition: transform 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease, background-color 0.16s ease;
            margin-top: 0.2rem;
            margin-bottom: 0.2rem;
        }}
        div.stButton > button:hover:not(:disabled),
        div.stDownloadButton > button:hover:not(:disabled),
        div[data-testid="stFormSubmitButton"] > button:hover:not(:disabled) {{
            border-color: {COLORS["cyan"]};
            transform: translateY(-1px);
            box-shadow: 0 6px 18px rgba(34, 211, 238, 0.16);
        }}
        div.stButton > button:active:not(:disabled),
        div.stDownloadButton > button:active:not(:disabled),
        div[data-testid="stFormSubmitButton"] > button:active:not(:disabled) {{
            transform: translateY(0px);
        }}
        div.stButton > button:focus-visible,
        div.stDownloadButton > button:focus-visible,
        div[data-testid="stFormSubmitButton"] > button:focus-visible {{
            outline: 2px solid {COLORS["cyan"]};
            outline-offset: 2px;
        }}
        div.stButton > button[kind="primary"],
        div.stDownloadButton > button[kind="primary"],
        div[data-testid="stFormSubmitButton"] > button[kind="primary"] {{
            background-color: {COLORS["cyan"]};
            color: #06121F;
            border-color: {COLORS["cyan"]};
            font-weight: 700;
        }}
        div.stButton > button[kind="primary"]:hover:not(:disabled),
        div.stDownloadButton > button[kind="primary"]:hover:not(:disabled),
        div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover:not(:disabled) {{
            background-color: #38DDF5;
            border-color: #38DDF5;
            color: #06121F;
        }}
        div.stButton > button:disabled,
        div.stDownloadButton > button:disabled,
        div[data-testid="stFormSubmitButton"] > button:disabled {{
            background-color: #1E2C42 !important;
            border-color: {COLORS["border"]} !important;
            color: {COLORS["muted"]} !important;
            opacity: 0.92 !important;
            cursor: not-allowed;
            transform: none !important;
            box-shadow: none !important;
        }}

        /* ---- Inputs & Dropdown Alignment ---- */
        label[data-testid="stWidgetLabel"] p {{
            font-size: 0.83rem !important;
            font-weight: 500 !important;
            color: {COLORS["muted"]} !important;
            margin-bottom: 0.25rem !important;
        }}
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div {{
            background-color: {COLORS["surface"]} !important;
            border-color: {COLORS["border"]} !important;
            border-radius: 9px !important;
            min-height: 42px;
        }}
        div[data-baseweb="select"] > div:focus-within,
        div[data-baseweb="input"] > div:focus-within {{
            border-color: {COLORS["cyan"]} !important;
            box-shadow: 0 0 0 1px {COLORS["cyan"]} !important;
        }}

        /* File uploader polish */
        section[data-testid="stFileUploaderDropzone"] {{
            background-color: {COLORS["surface"]};
            border: 1.5px dashed {COLORS["border"]};
            border-radius: 12px;
            padding: 1.15rem;
        }}
        section[data-testid="stFileUploaderDropzone"]:hover {{
            border-color: {COLORS["cyan"]};
        }}

        /* Tabs */
        div[data-baseweb="tab-list"] {{
            gap: 0.5rem;
            border-bottom: 1px solid {COLORS["border"]};
            margin-bottom: 1rem;
        }}
        button[data-baseweb="tab"] {{
            padding: 0.6rem 1rem !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            color: {COLORS["muted"]} !important;
            border-radius: 8px 8px 0 0 !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {COLORS["cyan"]} !important;
            border-bottom: 2px solid {COLORS["cyan"]} !important;
        }}

        /* Expanders */
        details[data-testid="stExpander"] {{
            background: {COLORS["surface"]};
            border: 1px solid {COLORS["border"]};
            border-radius: 12px;
            overflow: hidden;
        }}

        /* Dataframes never overflow container */
        div[data-testid="stDataFrame"] {{
            border: 1px solid {COLORS["border"]};
            border-radius: 10px;
            overflow: hidden;
            max-width: 100%;
        }}

        /* Horizontal column breathing room */
        div[data-testid="stHorizontalBlock"] {{
            gap: 1.1rem;
        }}

        /* Progress bar accent */
        div[data-testid="stProgress"] > div > div > div {{
            background-color: {COLORS["cyan"]};
        }}

        /* ---- Responsive breakpoints ---- */
        @media (max-width: 1100px) {{
            .block-container {{
                padding: 1.2rem 1.25rem 2.5rem 1.25rem;
            }}
            .ng-kpi-val {{
                font-size: 1.38rem;
            }}
        }}
        @media (max-width: 768px) {{
            .block-container {{
                padding: 1rem 0.9rem 2rem 0.9rem;
            }}
            div[data-testid="stHorizontalBlock"] {{
                flex-wrap: wrap !important;
            }}
            div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {{
                min-width: 100% !important;
                flex: 1 1 100% !important;
            }}
            .ng-page-title {{
                font-size: 1.22rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(
    title: str,
    description: str,
    status_text: Optional[str] = None,
    status_kind: str = "info",
) -> None:
    """Render minimal top header with optional animated status pill."""
    pill_html = ""
    if status_text:
        pill_html = (
            f'<div class="ng-status-pill {html.escape(status_kind)}">'
            f'<span class="ng-dot {html.escape(status_kind)}"></span>'
            f'{html.escape(status_text)}</div>'
        )
    st.markdown(
        f"""
        <div class="ng-page-header">
            <div>
                <h1 class="ng-page-title">{html.escape(title)}</h1>
                <p class="ng-page-desc">{html.escape(description)}</p>
            </div>
            {pill_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _icon_svg(kind: str, stroke: str) -> str:
    paths = {
        "database": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
        "shield": '<path d="M12 2l8 4v6c0 5-3.5 8.5-8 10-4.5-1.5-8-5-8-10V6l8-4z"/><path d="M9 12l2 2 4-4"/>',
        "alert": '<path d="M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
        "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    }
    inner = paths.get(kind, paths["activity"])
    return (
        f'<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        f'stroke="{stroke}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{inner}</svg>'
    )


def render_kpi_3d(
    label: str,
    value: str,
    subtext: str,
    accent: str = "#22D3EE",
    icon: str = "activity",
    delay_sec: float = 0.0,
) -> None:
    """Render a floating 3D-style metric card with subtle tilt on hover."""
    glow = "rgba(34, 211, 238, 0.18)"
    if accent == COLORS["success"]:
        glow = "rgba(34, 197, 94, 0.18)"
    elif accent == COLORS["danger"]:
        glow = "rgba(239, 68, 68, 0.18)"
    elif accent == COLORS["blue"]:
        glow = "rgba(59, 130, 246, 0.18)"

    st.markdown(
        f"""
        <div class="ng-kpi-stage">
            <div class="ng-kpi-3d" style="--accent:{accent}; --glow:{glow}; animation-delay:{delay_sec:.1f}s;">
                <div class="ng-kpi-top">
                    <div class="ng-kpi-label">{html.escape(label)}</div>
                    <div class="ng-kpi-icon">{_icon_svg(icon, accent)}</div>
                </div>
                <div class="ng-kpi-val" style="color:{COLORS['text']};">{html.escape(value)}</div>
                <div class="ng-kpi-sub">{html.escape(subtext)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, badge: Optional[str] = None) -> None:
    badge_html = (
        f'<span style="font-size:0.72rem;font-weight:600;color:{COLORS["muted"]};'
        f'text-transform:uppercase;letter-spacing:0.06em;">{html.escape(badge)}</span>'
        if badge
        else ""
    )
    st.markdown(
        f'<div class="ng-section-hdr"><span>{html.escape(title)}</span>{badge_html}</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str) -> None:
    st.markdown(
        f'<div class="ng-empty"><strong>{html.escape(title)}</strong>{html.escape(message)}</div>',
        unsafe_allow_html=True,
    )


def render_status_row(name: str, detail: str, badge: str, kind: str = "info") -> None:
    color_map = {
        "ok": COLORS["success"],
        "warn": COLORS["warning"],
        "danger": COLORS["danger"],
        "info": COLORS["cyan"],
    }
    c = color_map.get(kind, COLORS["cyan"])
    st.markdown(
        f"""
        <div class="ng-status-row">
            <div style="min-width:0;">
                <div class="ng-status-name">{html.escape(name)}</div>
                <div class="ng-status-detail">{html.escape(detail)}</div>
            </div>
            <span style="font-size:0.71rem;font-weight:700;letter-spacing:0.05em;
                         color:{c};white-space:nowrap;flex-shrink:0;">{html.escape(badge)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig: go.Figure, title: str = "", height: int = 330) -> go.Figure:
    """Apply strict SOC colour theme cleanly to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color=COLORS["text"])) if title else None,
        paper_bgcolor="rgba(23, 36, 56, 0.85)",
        plot_bgcolor="rgba(11, 18, 32, 0.65)",
        font=dict(color=COLORS["text"], size=12),
        height=height,
        margin=dict(l=42, r=22, t=44 if title else 24, b=42),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor=COLORS["border"],
            font=dict(color=COLORS["muted"], size=11),
        ),
        xaxis=dict(gridcolor="rgba(38, 54, 77, 0.6)", zerolinecolor=COLORS["border"]),
        yaxis=dict(gridcolor="rgba(38, 54, 77, 0.6)", zerolinecolor=COLORS["border"]),
        transition=dict(duration=350, easing="cubic-in-out"),
    )
    return fig
