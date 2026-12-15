"""Credit Card Fraud Detection Benchmark and Real-time Inference Engine.

High-craft fintech research & monitoring workbench built with a violet-free
blue-black-cornflower token system, Be Vietnam Pro + JetBrains Mono typography,
sharp fintech radius scale, @st.fragment responsiveness, and dark-integrated
interactive Altair visualizations.
"""

import json
import sys
import time
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    BENCHMARK_CLASSIFIERS,
    BENCHMARK_RESAMPLERS,
    BEST_MODEL_FILE,
    CV_N_REPEATS,
    CV_N_SPLITS,
    DATASET_SAMPLE_SIZE,
    DEFAULT_CLASSIFIER,
    FEATURE_IMPORTANCE_FILE,
    FIGURES_DIR,
    FN_ERROR_ANALYSIS_FILE,
    K_NEIGHBORS_STUDY_FILE,
    METRICS_SUMMARY_FILE,
    MODEL_METADATA_FILE,
    PCA_COLS,
    PREPROCESSOR_FILE,
    RATIO_STUDY_FILE,
    RAW_DATA_FILE,
    RESAMPLER_DISPLAY_NAMES,
    SAMPLE_DATA_FILE,
    STAT_TEST_FILE,
    TARGET_COL,
    THRESHOLD_STUDY_FILE,
)
from src.data_loader import load_raw_data
from src.evaluate import (
    _fit_resample_with_probe,
    _safe_filename,
    _summarize_resampling_counts,
    NO_DATA_RESAMPLE_KEYS,
    run_benchmark,
    run_k_neighbors_study,
    run_sampling_ratio_study,
)
from src.models import RESAMPLER_REGISTRY
from src.preprocessor import FraudDataPreprocessor, prepare_train_test_split

# Page setup
st.set_page_config(
    page_title="Imbalance Lab — Phát hiện gian lận thẻ tín dụng",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Violet-free categorical palette for all Altair visualizations
FINTECH_PALETTE = [
    "#5ab9fc",  # Cornflower Blue
    "#34d399",  # Emerald
    "#fbbf24",  # Amber
    "#f87171",  # Coral Red
    "#22d3ee",  # Cyan
    "#fb923c",  # Orange
    "#94a3b8",  # Slate
    "#60a5fa",  # Sky Blue
    "#a3e635",  # Lime
    "#f472b6",  # Rose
]

# Inline Monochrome SVG Icons (16x16 / 14x14, stroke=currentColor)
ICON_SHIELD = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>'
ICON_ACTIVITY = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>'
ICON_LAYERS = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>'
ICON_ALERT = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
ICON_CHECK = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>'
ICON_TARGET = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>'
ICON_SLIDERS = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/></svg>'
ICON_DATABASE = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>'

# Vietnamese-native Fonts: Be Vietnam Pro + JetBrains Mono
FONT_LINKS = """
<meta name="google" content="notranslate">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap">
"""

CUSTOM_CSS = """
<style>
:root {
    /* Dealt Fintech Palette: Blue-Black-Cornflower (Zero Violet) */
    --p-bg: #080b12;
    --p-surface: #101521;
    --p-elevated: #171f31;
    --p-ink: #eef2f7;
    --p-ink-soft: #bcc7d6;
    --p-muted: #8290a5;
    --p-accent: #5ab9fc;
    --p-accent-ink: #080b12;
    --p-accent-subtle: rgba(90, 185, 252, 0.12);
    --p-accent-border: rgba(90, 185, 252, 0.34);

    /* Hairline Borders & Inner Top Highlight */
    --line: rgba(238, 242, 247, 0.085);
    --line-strong: rgba(238, 242, 247, 0.17);
    --card-hi: rgba(255, 255, 255, 0.055);

    /* Semantic Status Colors */
    --color-fraud: #f87171;
    --color-fraud-bg: rgba(248, 113, 113, 0.11);
    --color-fraud-border: rgba(248, 113, 113, 0.30);

    --color-legit: #34d399;
    --color-legit-bg: rgba(52, 211, 153, 0.11);
    --color-legit-border: rgba(52, 211, 153, 0.30);

    --color-warn: #fbbf24;
    --color-warn-bg: rgba(251, 191, 36, 0.11);
    --color-warn-border: rgba(251, 191, 36, 0.30);

    --color-cyan: #22d3ee;

    /* Typography */
    --font-display: 'Be Vietnam Pro', system-ui, -apple-system, sans-serif;
    --font-text: 'Be Vietnam Pro', system-ui, -apple-system, sans-serif;
    --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;

    /* Sharp Radius Scale (Fintech) */
    --r-sm: 4px;
    --r-md: 6px;
    --r-lg: 8px;
    --r-btn: 4px;

    /* Motion Tokens */
    --m-in: 150ms;
    --m-out: 120ms;
    --m-press: 90ms;
    --m-ease: cubic-bezier(0.2, 0.8, 0.2, 1);
    --m-ease-enter: cubic-bezier(0.22, 1, 0.36, 1);
    --m-cycle: 3.2s;
}

/* Base Resets & Typography */
html, body, .stApp, [class*="css"] {
    font-family: var(--font-text) !important;
    color: var(--p-ink);
    background-color: var(--p-bg) !important;
}

.mono-num, code, pre {
    font-family: var(--font-mono) !important;
    font-variant-numeric: tabular-nums !important;
}

/* Scrollbar Polish */
::-webkit-scrollbar {
    width: 7px;
    height: 7px;
}
::-webkit-scrollbar-track {
    background: var(--p-bg);
}
::-webkit-scrollbar-thumb {
    background: rgba(238, 242, 247, 0.16);
    border-radius: 4px;
}
::-webkit-scrollbar-thumb:hover {
    background: rgba(238, 242, 247, 0.28);
}

/* Preserve Header Collapse Control while hiding Streamlit Chrome */
header[data-testid="stHeader"] {
    background: transparent !important;
    border-bottom: none !important;
}
#MainMenu, footer, .stDeployButton, [data-testid="stToolbar"], [data-testid="stDecoration"] {
    display: none !important;
}
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="collapsedControl"] button {
    background-color: var(--p-surface) !important;
    color: var(--p-ink) !important;
    border: 1px solid var(--line-strong) !important;
    border-radius: var(--r-sm) !important;
}

/* Main Container: 1280px max-width, balanced side padding */
.block-container {
    max-width: 1280px !important;
    padding-top: 0.75rem !important;
    padding-bottom: 3rem !important;
    padding-left: 1.75rem !important;
    padding-right: 1.75rem !important;
}

/* Studio Top-Glow Backdrop */
.stApp::before {
    content: "";
    position: fixed;
    inset: 0 0 auto 0;
    height: 340px;
    pointer-events: none;
    z-index: 0;
    background: radial-gradient(58% 100% at 16% 0%, rgba(90, 185, 252, 0.085), transparent 72%);
}

/* Hero Entrance Animation (once on load) */
@keyframes heroRise {
    from {
        opacity: 0;
        transform: translateY(8px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

/* Top Navigation Bar (52px fixed rhythm) */
.top-bar {
    position: relative;
    z-index: 1;
    display: flex;
    justify-content: space-between;
    align-items: center;
    height: 52px;
    border-bottom: 1px solid var(--line);
    margin-bottom: 16px;
}

.top-bar-left {
    display: flex;
    align-items: center;
    gap: 10px;
}

.brand-mark {
    display: inline-grid;
    grid-template-columns: 5px 5px;
    grid-template-rows: 5px 5px;
    gap: 2px;
    padding: 5px;
    border-radius: var(--r-sm);
    background-color: var(--p-surface);
    border: 1px solid var(--line-strong);
    box-shadow: inset 0 1px 0 var(--card-hi);
}

.brand-mark i {
    display: block;
    width: 5px;
    height: 5px;
    border-radius: 1px;
    background-color: rgba(238, 242, 247, 0.25);
}

.brand-mark i.on {
    background-color: var(--p-accent);
}

.system-title {
    font-family: var(--font-display);
    font-size: 15px;
    font-weight: 600;
    color: var(--p-ink);
    letter-spacing: -0.015em;
}

.system-divider {
    color: var(--p-muted);
    font-size: 13px;
}

.system-env {
    font-size: 12.5px;
    color: var(--p-muted);
    font-family: var(--font-mono);
}

.top-bar-right {
    display: flex;
    align-items: center;
    gap: 10px;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 12.5px;
    font-weight: 500;
    color: var(--p-ink-soft);
    background-color: var(--p-surface);
    border: 1px solid var(--line);
    padding: 4px 10px;
    border-radius: var(--r-sm);
}

.status-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    flex-shrink: 0;
}

.status-dot--ready { background-color: var(--color-legit); }
.status-dot--warn { background-color: var(--color-warn); }

.version-tag {
    font-family: var(--font-mono);
    font-size: 12px;
    color: var(--p-muted);
    background-color: var(--p-surface);
    border: 1px solid var(--line);
    padding: 4px 9px;
    border-radius: var(--r-sm);
}

/* Compact Workspace Hero Strip */
.hero-strip {
    position: relative;
    z-index: 1;
    display: grid;
    grid-template-columns: 1.5fr 1fr;
    gap: 24px;
    align-items: end;
    padding-bottom: 18px;
    margin-bottom: 14px;
    border-bottom: 1px solid var(--line);
    animation: heroRise 640ms var(--m-ease-enter) both;
}

.hero-eyebrow {
    font-family: var(--font-mono);
    font-size: 11.5px;
    font-weight: 500;
    letter-spacing: 0.06em;
    color: var(--p-accent);
    margin-bottom: 6px;
}

.hero-h1 {
    font-family: var(--font-display) !important;
    font-size: clamp(22px, 1.3vw + 16px, 29px) !important;
    font-weight: 600 !important;
    letter-spacing: -0.025em !important;
    line-height: 1.2 !important;
    color: var(--p-ink) !important;
    margin: 0 0 8px 0 !important;
    padding: 0 !important;
}

.hero-lead {
    font-size: 14.5px;
    line-height: 1.55;
    color: var(--p-ink-soft);
    max-width: 62ch;
    margin: 0;
}

.hero-facts {
    display: grid;
    grid-template-columns: max-content max-content 1fr;
    background-color: var(--p-surface);
    border: 1px solid var(--line);
    border-radius: var(--r-md);
    box-shadow: inset 0 1px 0 var(--card-hi);
}

.hero-fact {
    padding: 12px 15px;
    border-right: 1px solid var(--line);
}

.hero-fact:last-child {
    border-right: none;
    min-width: 0;
}

.hero-fact-label {
    font-size: 12px;
    font-weight: 500;
    color: var(--p-muted);
    margin-bottom: 4px;
    white-space: nowrap;
}

.hero-fact-val {
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 15px;
    font-weight: 600;
    color: var(--p-ink);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.hero-fact-sub {
    font-family: var(--font-mono);
    font-size: 11.5px;
    color: var(--p-accent);
    margin-top: 2px;
    white-space: nowrap;
}

/* Sidebar Command Rail */
section[data-testid="stSidebar"] {
    background-color: var(--p-surface) !important;
    border-right: 1px solid var(--line) !important;
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1.1rem !important;
    padding-left: 1.15rem !important;
    padding-right: 1.15rem !important;
}

.sidebar-brand {
    padding-bottom: 12px;
    border-bottom: 1px solid var(--line);
    margin-bottom: 14px;
}

.sidebar-brand-title {
    font-size: 14.5px;
    font-weight: 600;
    color: var(--p-ink);
    letter-spacing: -0.01em;
}

.sidebar-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--p-accent);
    background-color: var(--p-accent-subtle);
    border: 1px solid var(--p-accent-border);
    border-radius: var(--r-sm);
    padding: 3px 8px;
    margin-top: 7px;
}

.sidebar-champion {
    background-color: var(--p-elevated);
    border: 1px solid var(--line-strong);
    border-left: 3px solid var(--p-accent);
    border-radius: var(--r-md);
    box-shadow: inset 0 1px 0 var(--card-hi);
    padding: 12px 13px;
    margin-bottom: 16px;
}

.sidebar-champion-tag {
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--p-muted);
    letter-spacing: 0.04em;
    margin-bottom: 4px;
}

.sidebar-champion-name {
    font-size: 13.5px;
    font-weight: 600;
    color: var(--p-ink);
    line-height: 1.3;
    margin-bottom: 9px;
}

.sidebar-champion-metrics {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 6px;
    border-top: 1px solid var(--line);
    padding-top: 8px;
}

.scm-label {
    font-size: 11px;
    color: var(--p-muted);
}

.scm-val {
    font-family: var(--font-mono);
    font-size: 12.5px;
    font-weight: 600;
    color: var(--p-ink);
    margin-top: 1px;
}

.sidebar-label {
    font-size: 12.5px;
    font-weight: 600;
    color: var(--p-ink-soft);
    margin-top: 16px;
    margin-bottom: 6px;
}

.kv-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    margin-bottom: 10px;
    border: none !important;
}

.kv-table tr {
    border-top: none !important;
    border-left: none !important;
    border-right: none !important;
    border-bottom: 1px solid var(--line) !important;
}

.kv-table tr:last-child {
    border-bottom: none !important;
}

.kv-table td, .kv-table th {
    padding: 7px 0 !important;
    border: none !important;
}

.kv-key {
    color: var(--p-muted);
    width: 48%;
}

.kv-val {
    color: var(--p-ink);
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    text-align: right;
    font-size: 12.5px;
}

.kv-status {
    display: inline-flex;
    align-items: center;
    gap: 6px;
}

/* Panel Card & Editorial Figure Stage */
.panel-card {
    background-color: var(--p-surface);
    border: 1px solid var(--line);
    border-radius: var(--r-lg);
    box-shadow: inset 0 1px 0 var(--card-hi);
    padding: 16px 18px;
    margin-bottom: 16px;
}

.figure-stage-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background-color: var(--p-elevated);
    border: 1px solid var(--line-strong);
    border-bottom: none;
    border-radius: var(--r-md) var(--r-md) 0 0;
    padding: 8px 13px;
}

.figure-stage-title {
    font-size: 13px;
    font-weight: 500;
    color: var(--p-ink);
}

.figure-stage-meta {
    font-family: var(--font-mono);
    font-size: 11.5px;
    color: var(--p-muted);
}

.figure-stage {
    background-color: #f4f6f9;
    border: 1px solid var(--line-strong);
    border-radius: 0 0 var(--r-md) var(--r-md);
    padding: 10px;
    margin-bottom: 14px;
}

.figure-stage--solo {
    border-radius: var(--r-md);
}

/* Insight Callouts */
.insight-callout {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    background-color: var(--p-surface);
    border: 1px solid var(--line);
    border-left: 3px solid var(--p-accent);
    border-radius: var(--r-md);
    box-shadow: inset 0 1px 0 var(--card-hi);
    padding: 12px 15px;
    margin-bottom: 18px;
}

.insight-callout--info {
    border-left-color: var(--p-accent);
    background-color: rgba(90, 185, 252, 0.055);
}

.insight-callout--warn {
    border-left-color: var(--color-warn);
    background-color: rgba(251, 191, 36, 0.055);
}

.insight-callout--accent {
    border-left-color: var(--color-legit);
    background-color: rgba(52, 211, 153, 0.055);
}

.insight-callout-icon {
    color: var(--p-accent);
    margin-top: 2px;
    flex-shrink: 0;
}

.insight-callout--warn .insight-callout-icon { color: var(--color-warn); }
.insight-callout--accent .insight-callout-icon { color: var(--color-legit); }

.insight-callout-title {
    font-size: 13.5px;
    font-weight: 600;
    color: var(--p-ink);
    margin-bottom: 3px;
}

.insight-callout-body {
    font-size: 13.5px;
    line-height: 1.55;
    color: var(--p-ink-soft);
}

/* Delta Badges */
.delta-badge {
    display: inline-flex;
    align-items: center;
    font-family: var(--font-mono);
    font-size: 11.5px;
    font-weight: 500;
    padding: 1px 6px;
    border-radius: var(--r-sm);
    margin-left: 4px;
}

.delta-badge--pos {
    background-color: var(--color-legit-bg);
    color: var(--color-legit);
    border: 1px solid var(--color-legit-border);
}

.delta-badge--neg {
    background-color: var(--color-fraud-bg);
    color: var(--color-fraud);
    border: 1px solid var(--color-fraud-border);
}

.delta-badge--neutral {
    background-color: var(--p-elevated);
    color: var(--p-ink-soft);
    border: 1px solid var(--line-strong);
}

/* Control Bar */
.control-bar {
    background-color: var(--p-surface);
    border: 1px solid var(--line);
    border-radius: var(--r-md);
    padding: 10px 14px 4px 14px;
    margin-bottom: 12px;
}

/* Underline Sub-Tabs (st.tabs) */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid var(--line) !important;
    gap: 24px !important;
    padding: 0 !important;
    border-radius: 0 !important;
    margin-bottom: 18px !important;
}

.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    color: var(--p-muted) !important;
    font-family: var(--font-text) !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    padding: 9px 2px !important;
    border-radius: 0 !important;
    transition: color var(--m-out) var(--m-ease), border-color var(--m-out) var(--m-ease) !important;
}

.stTabs [data-baseweb="tab"]:hover {
    color: var(--p-ink) !important;
}

.stTabs [aria-selected="true"] {
    color: var(--p-ink) !important;
    border-bottom: 2px solid var(--p-accent) !important;
    font-weight: 600 !important;
}

/* Stateful Top Underline Navigation Bar */
.st-key-main_nav_tab [data-testid="stRadio"] > div {
    flex-direction: row !important;
    gap: 26px !important;
    border-bottom: 1px solid var(--line) !important;
    margin-bottom: 20px !important;
    padding-bottom: 0 !important;
    flex-wrap: wrap !important;
}

.st-key-main_nav_tab [data-testid="stRadio"] label {
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    padding: 10px 2px !important;
    margin: 0 !important;
    border-radius: 0 !important;
    cursor: pointer !important;
    transition: color var(--m-out) var(--m-ease), border-color var(--m-out) var(--m-ease) !important;
}

.st-key-main_nav_tab [data-testid="stRadio"] label > div:first-child {
    display: none !important;
}

.st-key-main_nav_tab [data-testid="stRadio"] label p {
    font-family: var(--font-text) !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    color: var(--p-muted) !important;
    margin: 0 !important;
}

.st-key-main_nav_tab [data-testid="stRadio"] label:hover p {
    color: var(--p-ink) !important;
}

.st-key-main_nav_tab [data-testid="stRadio"] label:has(input:checked) {
    border-bottom: 2px solid var(--p-accent) !important;
}

.st-key-main_nav_tab [data-testid="stRadio"] label:has(input:checked) p {
    color: var(--p-ink) !important;
    font-weight: 600 !important;
}

/* Segmented Control Pill Radios (inf_submode, eda_filter_choice, batch_filter_status) */
.st-key-inf_submode [data-testid="stRadio"] > div,
.st-key-eda_filter_choice [data-testid="stRadio"] > div,
.st-key-batch_filter_status [data-testid="stRadio"] > div {
    display: inline-flex !important;
    flex-direction: row !important;
    flex-wrap: wrap !important;
    gap: 4px !important;
    background-color: var(--p-surface) !important;
    border: 1px solid var(--line) !important;
    border-radius: var(--r-md) !important;
    padding: 4px !important;
    margin-bottom: 12px !important;
}

.st-key-inf_submode [data-testid="stRadio"] label,
.st-key-eda_filter_choice [data-testid="stRadio"] label,
.st-key-batch_filter_status [data-testid="stRadio"] label {
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: var(--r-sm) !important;
    padding: 6px 13px !important;
    margin: 0 !important;
    cursor: pointer !important;
    transition: background-color var(--m-out) var(--m-ease), border-color var(--m-out) var(--m-ease) !important;
}

.st-key-inf_submode [data-testid="stRadio"] label > div:first-child,
.st-key-eda_filter_choice [data-testid="stRadio"] label > div:first-child,
.st-key-batch_filter_status [data-testid="stRadio"] label > div:first-child {
    display: none !important;
}

.st-key-inf_submode [data-testid="stRadio"] label p,
.st-key-eda_filter_choice [data-testid="stRadio"] label p,
.st-key-batch_filter_status [data-testid="stRadio"] label p {
    font-family: var(--font-text) !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    color: var(--p-muted) !important;
    margin: 0 !important;
}

.st-key-inf_submode [data-testid="stRadio"] label:hover p,
.st-key-eda_filter_choice [data-testid="stRadio"] label:hover p,
.st-key-batch_filter_status [data-testid="stRadio"] label:hover p {
    color: var(--p-ink) !important;
}

.st-key-inf_submode [data-testid="stRadio"] label:has(input:checked),
.st-key-eda_filter_choice [data-testid="stRadio"] label:has(input:checked),
.st-key-batch_filter_status [data-testid="stRadio"] label:has(input:checked) {
    background-color: var(--p-elevated) !important;
    border-color: var(--p-accent-border) !important;
}

.st-key-inf_submode [data-testid="stRadio"] label:has(input:checked) p,
.st-key-eda_filter_choice [data-testid="stRadio"] label:has(input:checked) p,
.st-key-batch_filter_status [data-testid="stRadio"] label:has(input:checked) p {
    color: var(--p-ink) !important;
    font-weight: 600 !important;
}

/* Section Headers */
.section-meta {
    margin-bottom: 16px;
}

.section-label {
    font-family: var(--font-mono);
    font-size: 12px;
    font-weight: 500;
    color: var(--p-accent);
    margin-bottom: 4px;
}

.section-title {
    font-family: var(--font-display) !important;
    font-size: 20px !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em !important;
    color: var(--p-ink) !important;
    margin: 0 !important;
    padding: 0 !important;
    line-height: 1.25 !important;
}

.section-desc {
    font-size: 14px;
    line-height: 1.55;
    color: var(--p-ink-soft);
    max-width: 66ch;
    margin-top: 4px;
    margin-bottom: 0;
}

/* Horizontal KPI Strip */
.kpi-strip {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    background-color: var(--p-surface);
    border: 1px solid var(--line);
    border-radius: var(--r-lg);
    box-shadow: inset 0 1px 0 var(--card-hi);
    margin-bottom: 18px;
    overflow: hidden;
}

.kpi-item {
    padding: 15px 17px;
    border-right: 1px solid var(--line);
    transition: background-color var(--m-out) var(--m-ease);
}

.kpi-item:hover {
    background-color: var(--p-elevated);
}

.kpi-item:last-child {
    border-right: none;
}

.kpi-item--alert {
    background-color: rgba(248, 113, 113, 0.045);
}

.kpi-label {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 12.5px;
    font-weight: 500;
    color: var(--p-muted);
    margin-bottom: 6px;
}

.kpi-label svg {
    color: var(--p-accent);
    flex-shrink: 0;
}

.kpi-item--alert .kpi-label svg {
    color: var(--color-fraud);
}

.kpi-value {
    font-size: 23px;
    font-weight: 600;
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    color: var(--p-ink);
    line-height: 1.15;
    letter-spacing: -0.02em;
}

.kpi-sub {
    font-size: 12.5px;
    color: var(--p-muted);
    margin-top: 5px;
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 4px;
}

/* Chart / Section Headers */
.chart-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
    padding-bottom: 8px;
    margin-bottom: 10px;
    border-bottom: 1px solid var(--line);
}

.chart-title {
    font-size: 14px;
    font-weight: 600;
    color: var(--p-ink);
}

.chart-caption {
    font-size: 12.5px;
    color: var(--p-muted);
    text-align: right;
}

/* Pipeline Diagram Card (technical nodes + animated pulse) */
.dg-card {
    position: relative;
    background-color: var(--p-surface);
    background-image:
        radial-gradient(circle at 1px 1px, rgba(238, 242, 247, 0.07) 1px, transparent 0);
    background-size: 20px 20px;
    border: 1px solid var(--line);
    border-radius: var(--r-lg);
    box-shadow: inset 0 1px 0 var(--card-hi);
    padding: 16px 18px;
    margin-bottom: 18px;
    overflow: hidden;
}

.dg-card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 13px;
}

.dg-card-title {
    font-size: 14px;
    font-weight: 600;
    color: var(--p-ink);
}

.dg-card-meta {
    font-family: var(--font-mono);
    font-size: 12px;
    color: var(--p-muted);
}

.dg-flow {
    display: grid;
    grid-template-columns: 1fr 40px 1fr 40px 1fr 40px 1fr;
    align-items: center;
    gap: 0;
}

.dg-node {
    background-color: var(--p-bg);
    border: 1px solid var(--line-strong);
    border-radius: var(--r-md);
    padding: 12px 14px;
    transition: border-color var(--m-out) var(--m-ease), transform var(--m-out) var(--m-ease);
}

.dg-node:hover {
    border-color: rgba(238, 242, 247, 0.30);
    transform: translateY(-2px);
}

.dg-node--accent {
    border-color: var(--p-accent-border);
    background-color: rgba(90, 185, 252, 0.05);
}

.dg-node-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 6px;
}

.dg-step-tag {
    font-family: var(--font-mono);
    font-size: 11px;
    font-weight: 600;
    color: var(--p-muted);
    background-color: var(--p-surface);
    border: 1px solid var(--line);
    border-radius: 3px;
    padding: 1px 5px;
}

.dg-node--accent .dg-step-tag {
    color: var(--p-accent);
    border-color: var(--p-accent-border);
}

.dg-node-icon {
    color: var(--p-muted);
}

.dg-node--accent .dg-node-icon {
    color: var(--p-accent);
}

.dg-node-title {
    font-size: 13.5px;
    font-weight: 600;
    color: var(--p-ink);
    margin-bottom: 3px;
}

.dg-node--accent .dg-node-title {
    color: var(--p-accent);
}

.dg-node-meta {
    font-family: var(--font-mono);
    font-size: 11.5px;
    color: var(--p-muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.dg-conn {
    position: relative;
    height: 2px;
    background-color: var(--line-strong);
    overflow: hidden;
}

.dg-conn::after {
    content: "";
    position: absolute;
    inset: 0 auto 0 -40%;
    width: 45%;
    background: linear-gradient(90deg, transparent, var(--p-accent), transparent);
    animation: dgPulse var(--m-cycle) linear infinite;
}

.dg-conn--d2::after { animation-delay: 0.4s; }
.dg-conn--d3::after { animation-delay: 0.8s; }

@keyframes dgPulse {
    from { transform: translateX(0); }
    to { transform: translateX(320%); }
}

@media (max-width: 960px) {
    .dg-flow {
        grid-template-columns: 1fr;
        gap: 8px;
    }
    .dg-conn {
        width: 2px;
        height: 18px;
        margin: 0 auto;
    }
    .dg-conn::after {
        display: none;
    }
}

/* Verdict Panel */
.verdict-panel {
    background-color: var(--p-surface);
    border: 1px solid var(--line);
    border-radius: var(--r-lg);
    box-shadow: inset 0 1px 0 var(--card-hi);
    padding: 18px 20px;
    transition: border-color var(--m-out) var(--m-ease);
}

.verdict-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid var(--line);
    padding-bottom: 12px;
    margin-bottom: 14px;
}

.badge-status {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 12.5px;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: var(--r-sm);
}

.badge-fraud {
    background-color: var(--color-fraud-bg);
    color: var(--color-fraud);
    border: 1px solid var(--color-fraud-border);
}

.badge-legit {
    background-color: var(--color-legit-bg);
    color: var(--color-legit);
    border: 1px solid var(--color-legit-border);
}

.badge-warn {
    background-color: var(--color-warn-bg);
    color: var(--color-warn);
    border: 1px solid var(--color-warn-border);
}

.verdict-prob-label {
    font-size: 12.5px;
    font-weight: 500;
    color: var(--p-muted);
}

.verdict-prob-value {
    font-size: 36px;
    font-weight: 600;
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.025em;
    line-height: 1.1;
    margin-top: 4px;
    margin-bottom: 14px;
}

/* Custom Threshold-Marked Risk Meter */
.risk-meter-wrap {
    position: relative;
    height: 11px;
    background-color: var(--p-bg);
    border: 1px solid var(--line-strong);
    border-radius: var(--r-sm);
    margin-bottom: 16px;
    overflow: visible;
}

.risk-meter-fill {
    height: 100%;
    border-radius: 3px;
    transition: width 240ms var(--m-ease);
}

.risk-meter-threshold {
    position: absolute;
    top: -4px;
    bottom: -4px;
    width: 2px;
    background-color: var(--p-ink);
    z-index: 2;
}

.risk-meter-legend {
    display: flex;
    justify-content: space-between;
    font-family: var(--font-mono);
    font-size: 11.5px;
    color: var(--p-muted);
    margin-top: -10px;
    margin-bottom: 14px;
}

.verdict-directive {
    border-top: 1px solid var(--line);
    padding-top: 12px;
    margin-top: 10px;
    font-size: 13.5px;
    color: var(--p-ink-soft);
    line-height: 1.55;
}

/* Native Dark Confusion Matrix Grid */
.cm-grid {
    display: grid;
    grid-template-columns: 92px 1fr 1fr;
    gap: 6px;
    background-color: var(--p-surface);
    border: 1px solid var(--line);
    border-radius: var(--r-lg);
    box-shadow: inset 0 1px 0 var(--card-hi);
    padding: 15px;
}

.cm-axis-head {
    font-size: 12px;
    font-weight: 500;
    color: var(--p-muted);
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 4px;
}

.cm-axis-row {
    font-size: 12px;
    font-weight: 500;
    color: var(--p-muted);
    display: flex;
    align-items: center;
    justify-content: flex-end;
    text-align: right;
    padding-right: 8px;
}

.cm-cell {
    border-radius: var(--r-sm);
    padding: 14px 10px;
    border: 1px solid var(--line);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    transition: transform var(--m-out) var(--m-ease), border-color var(--m-out) var(--m-ease);
}

.cm-cell:hover {
    transform: translateY(-2px);
    border-color: var(--line-strong);
}

.cm-cell--good {
    background-color: rgba(52, 211, 153, 0.09);
    border-color: rgba(52, 211, 153, 0.24);
}

.cm-cell--bad {
    background-color: rgba(248, 113, 113, 0.09);
    border-color: rgba(248, 113, 113, 0.24);
}

.cm-cell--warn {
    background-color: rgba(251, 191, 36, 0.08);
    border-color: rgba(251, 191, 36, 0.24);
}

.cm-cell--neutral {
    background-color: var(--p-bg);
}

.cm-val {
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 21px;
    font-weight: 600;
    color: var(--p-ink);
}

.cm-rate {
    font-family: var(--font-mono);
    font-size: 11.5px;
    color: var(--p-ink-soft);
    margin-top: 2px;
}

.cm-tag {
    font-size: 11.5px;
    color: var(--p-muted);
    margin-top: 3px;
}

.cm-mini-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 6px;
    margin-top: 8px;
}

.cm-mini-item {
    background-color: var(--p-surface);
    border: 1px solid var(--line);
    border-radius: var(--r-sm);
    padding: 8px 10px;
}

.cm-mini-label {
    font-size: 11px;
    color: var(--p-muted);
}

.cm-mini-val {
    font-family: var(--font-mono);
    font-size: 13.5px;
    font-weight: 600;
    color: var(--p-ink);
    margin-top: 2px;
}

/* Altair Tooltip Dark Polish */
#vg-tooltip-element {
    background-color: #101521 !important;
    color: #eef2f7 !important;
    border: 1px solid rgba(238, 242, 247, 0.18) !important;
    border-radius: 6px !important;
    font-family: var(--font-text) !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45) !important;
}
#vg-tooltip-element table td.key {
    color: #8290a5 !important;
}
#vg-tooltip-element table td.value {
    color: #eef2f7 !important;
    font-family: var(--font-mono) !important;
}

/* Native Streamlit Widget Overrides */
.stButton > button, .stDownloadButton > button {
    background-color: var(--p-surface) !important;
    color: var(--p-ink) !important;
    border: 1px solid var(--line-strong) !important;
    border-radius: var(--r-btn) !important;
    font-family: var(--font-text) !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    min-height: 40px !important;
    padding: 8px 14px !important;
    transition: background-color var(--m-out) var(--m-ease),
                border-color var(--m-out) var(--m-ease),
                transform var(--m-press) var(--m-ease) !important;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    background-color: var(--p-elevated) !important;
    border-color: rgba(238, 242, 247, 0.30) !important;
    transform: translateY(-1px);
}

.stButton > button:active, .stDownloadButton > button:active {
    transform: translateY(1px) scale(0.985) !important;
}

.stButton > button:focus-visible, .stDownloadButton > button:focus-visible {
    outline: 2px solid var(--p-accent) !important;
    outline-offset: 2px !important;
    transition: none !important;
}

.stButton > button[kind="primary"] {
    background-color: var(--p-accent) !important;
    color: var(--p-accent-ink) !important;
    font-weight: 600 !important;
    border: 1px solid var(--p-accent) !important;
}

.stButton > button[kind="primary"]:hover {
    background-color: #7cc8fd !important;
    border-color: #7cc8fd !important;
}

.stNumberInput input, .stTextInput input, .stSelectbox [data-baseweb="select"] > div {
    background-color: var(--p-surface) !important;
    border: 1px solid var(--line-strong) !important;
    border-radius: var(--r-sm) !important;
    color: var(--p-ink) !important;
    font-family: var(--font-mono) !important;
    font-size: 13px !important;
    font-variant-numeric: tabular-nums !important;
    transition: border-color var(--m-out) var(--m-ease) !important;
}

.stNumberInput input:focus, .stTextInput input:focus {
    border-color: var(--p-accent) !important;
    box-shadow: 0 0 0 2px var(--p-accent-subtle) !important;
}

/* DataFrame, Expander, Slider, Checkbox, CodeBlock */
[data-testid="stDataFrame"] {
    border: 1px solid var(--line) !important;
    border-radius: var(--r-md) !important;
    overflow: hidden !important;
}

[data-testid="stExpander"] {
    border: 1px solid var(--line) !important;
    border-radius: var(--r-md) !important;
    background-color: var(--p-surface) !important;
}

[data-testid="stCodeBlock"] {
    border: 1px solid var(--line) !important;
    border-radius: var(--r-md) !important;
}

[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
    background-color: var(--p-accent) !important;
    border: 2px solid var(--p-ink) !important;
}

[data-testid="stFileUploader"] {
    border: 1px dashed var(--line-strong) !important;
    border-radius: var(--r-md) !important;
    padding: 12px !important;
    background-color: var(--p-surface) !important;
}

/* Responsive Breakpoints */
@media (max-width: 960px) {
    .hero-strip {
        grid-template-columns: 1fr;
        gap: 14px;
    }
    .kpi-strip {
        grid-template-columns: repeat(2, 1fr) !important;
    }
    .kpi-item {
        border-bottom: 1px solid var(--line);
    }
}

@media (max-width: 639px) {
    .hero-facts, .kpi-strip, .cm-mini-strip {
        grid-template-columns: 1fr !important;
    }
    .hero-fact {
        border-right: none;
        border-bottom: 1px solid var(--line);
    }
    .hero-fact:last-child {
        border-bottom: none;
    }
}

/* Reduced Motion Respect */
@media (prefers-reduced-motion: reduce) {
    .hero-strip, .dg-conn::after {
        animation: none !important;
    }
    .stButton > button:hover, .cm-cell:hover, .dg-node:hover {
        transform: none !important;
    }
}
</style>
"""

st.html(FONT_LINKS)
st.html(CUSTOM_CSS)


def render_html(markup: str) -> None:
    """Render HTML cleanly without CommonMark blank-line or 4-space-indent code-block pitfalls."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def render_section_meta(label: str, title: str, desc: str) -> None:
    """Render standardized section eyebrow, title, and description."""
    render_html(
        f"""
        <div class="section-meta">
            <div class="section-label">{label}</div>
            <h2 class="section-title">{title}</h2>
            <p class="section-desc">{desc}</p>
        </div>
        """
    )


def render_chart_header(title: str, caption: str = "", margin_top: int = 0) -> None:
    """Render inline chart header with hairline bottom divider."""
    style_attr = f' style="margin-top: {margin_top}px;"' if margin_top else ""
    render_html(
        f"""
        <div class="chart-header"{style_attr}>
            <span class="chart-title">{title}</span>
            <span class="chart-caption">{caption}</span>
        </div>
        """
    )


def render_callout(title: str, body: str, variant: str = "info", icon_svg: str = ICON_ACTIVITY) -> None:
    """Render sleek fintech callout banner with 3px left accent bar."""
    render_html(
        f"""
        <div class="insight-callout insight-callout--{variant}">
            <div class="insight-callout-icon">{icon_svg}</div>
            <div>
                <div class="insight-callout-title">{title}</div>
                <div class="insight-callout-body">{body}</div>
            </div>
        </div>
        """
    )


def render_figure_stage(img_path: Path, title: str, caption: str = "") -> None:
    """Render high-DPI thesis PNG inside an editorial framed preview stage."""
    if not img_path.exists():
        render_callout("Chưa có hình ảnh tĩnh", f"Không tìm thấy tệp `{img_path.name}`.", variant="warn", icon_svg=ICON_ALERT)
        return
    render_html(
        f"""
        <div class="figure-stage-bar">
            <span class="figure-stage-title">{title}</span>
            <span class="figure-stage-meta">{caption}</span>
        </div>
        """
    )
    st.markdown('<div class="figure-stage">', unsafe_allow_html=True)
    st.image(str(img_path), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


def style_altair(chart: alt.Chart, height: int = 230) -> alt.Chart:
    """Apply consistent blue-black-cornflower styling to Altair charts (call AFTER layering)."""
    return (
        chart.properties(height=height)
        .configure(background="transparent")
        .configure_axis(
            gridColor="rgba(238, 242, 247, 0.06)",
            labelColor="#8290a5",
            titleColor="#bcc7d6",
            labelFont="Be Vietnam Pro, sans-serif",
            titleFont="Be Vietnam Pro, sans-serif",
            labelFontSize=12,
            titleFontSize=12,
            domainColor="rgba(238, 242, 247, 0.14)",
            tickColor="rgba(238, 242, 247, 0.14)",
        )
        .configure_legend(
            labelColor="#bcc7d6",
            titleColor="#8290a5",
            labelFont="Be Vietnam Pro, sans-serif",
            titleFont="Be Vietnam Pro, sans-serif",
            labelFontSize=12,
            titleFontSize=12,
            orient="top",
        )
        .configure_view(strokeWidth=0)
    )


def _file_mtime(path: Path) -> float:
    """Return file mtime in nanoseconds (or 0.0 if missing) for cache invalidation."""
    try:
        return float(path.stat().st_mtime_ns) if path.exists() else 0.0
    except OSError:
        return 0.0


@st.cache_data
def _read_csv_cached(path_str: str, mtime: float) -> pd.DataFrame:
    """Read a CSV file with mtime-based Streamlit cache invalidation."""
    return pd.read_csv(path_str)


@st.cache_data
def _read_json_cached(path_str: str, mtime: float) -> dict:
    """Read a JSON file with mtime-based Streamlit cache invalidation."""
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


@st.cache_data
def get_dataset() -> pd.DataFrame:
    """Load cached 20,000-row stratified Credit Card Fraud dataset."""
    return load_raw_data(n_samples=DATASET_SAMPLE_SIZE, auto_generate_mock=True)


@st.cache_resource
def load_artifacts():
    """Load trained preprocessor and best model if available."""
    preprocessor = None
    model = None

    if PREPROCESSOR_FILE.exists():
        try:
            preprocessor = FraudDataPreprocessor.load(PREPROCESSOR_FILE)
        except Exception:
            preprocessor = None

    if BEST_MODEL_FILE.exists():
        try:
            model = joblib.load(BEST_MODEL_FILE)
            clf = model.named_steps.get("classifier") if hasattr(model, "named_steps") else model
            if clf is not None and hasattr(clf, "n_jobs"):
                clf.n_jobs = 1
        except Exception:
            model = None

    return preprocessor, model


@st.cache_data
def _get_best_model_summary_cached(path_str: str, mtime: float):
    """Read and score benchmark summary CSV with mtime cache key."""
    metrics_df = pd.read_csv(path_str)
    if metrics_df.empty:
        return metrics_df, None
    scored = metrics_df.copy()
    scored["_score"] = (
        scored["pr_auc"] * 0.5
        + scored["f1_score"] * 0.4
        + scored["recall"] * 0.1
    )
    best_row = scored.sort_values(by="_score", ascending=False).iloc[0].drop(labels=["_score"])
    return metrics_df, best_row


def get_best_model_summary():
    """Read benchmark summary CSV if available and return (df, best_row)."""
    if not METRICS_SUMMARY_FILE.exists():
        return None, None
    try:
        return _get_best_model_summary_cached(
            str(METRICS_SUMMARY_FILE), _file_mtime(METRICS_SUMMARY_FILE)
        )
    except Exception:
        return None, None


def get_recommended_threshold() -> float:
    """Read optimal decision threshold from model_metadata.json or benchmark summary."""
    if MODEL_METADATA_FILE.exists():
        try:
            meta = _read_json_cached(
                str(MODEL_METADATA_FILE), _file_mtime(MODEL_METADATA_FILE)
            )
            th = float(meta.get("recommended_threshold", 0.50))
            return min(max(round(th, 2), 0.10), 0.90)
        except Exception:
            pass
    _, best_row = get_best_model_summary()
    if best_row is not None:
        th = float(best_row.get("nested_opt_threshold_mean", best_row.get("opt_threshold", 0.50)))
        return min(max(round(th, 2), 0.10), 0.90)
    return 0.50


@st.cache_data
def _get_normal_reference_stats(_df: pd.DataFrame, _preprocessor) -> tuple[pd.Series, pd.Series]:
    """Compute mean and std of Class-0 transactions in scaled feature space."""
    normal_df = _df[_df[TARGET_COL] == 0].drop(columns=[TARGET_COL])
    scaled_norm = _preprocessor.transform(normal_df)
    return scaled_norm.mean(axis=0), scaled_norm.std(axis=0).replace(0.0, 1.0)


def _compute_local_risk_drivers(df: pd.DataFrame, preprocessor, model, tx_scaled: pd.DataFrame) -> pd.DataFrame:
    """Rank top features driving a single transaction's fraud score using importance * |z-score|."""
    clf = model.named_steps.get("classifier") if hasattr(model, "named_steps") else model
    if not hasattr(clf, "feature_importances_"):
        return pd.DataFrame()
    norm_mean, norm_std = _get_normal_reference_stats(df, preprocessor)
    tx_row = tx_scaled.iloc[0]
    z_scores = (tx_row - norm_mean) / norm_std
    importances = np.asarray(clf.feature_importances_, dtype=float)
    raw_contrib = np.abs(z_scores.values) * importances
    total_contrib = float(np.sum(raw_contrib)) or 1.0
    contrib_pct = (raw_contrib / total_contrib) * 100.0
    drivers = pd.DataFrame({
        "Feature": list(tx_scaled.columns),
        "ZScore": np.round(z_scores.values, 2),
        "Importance": np.round(importances, 4),
        "ContributionPct": np.round(contrib_pct, 2),
        "Direction": ["Đẩy tăng rủi ro" if abs(z) >= 1.5 else "Gần mức bình thường" for z in z_scores.values],
    }).sort_values("ContributionPct", ascending=False).head(8)
    return drivers


def render_header(model_ready: bool, best_row, n_total: int, fraud_pct: float):
    """Render minimal top bar and compact workspace hero strip."""
    status_dot_cls = "status-dot--ready" if model_ready else "status-dot--warn"
    status_text = "Mô hình sẵn sàng" if model_ready else "Chưa nạp mô hình"
    champion_name = str(best_row.get("resampler_display", best_row["model"])) if best_row is not None else "Chưa huấn luyện"
    best_pr_sub = f"PR-AUC {best_row['pr_auc']:.4f} · F1 {best_row['f1_score']:.4f}" if best_row is not None else "Chưa có benchmark"
    imbalance_str = f"{fraud_pct:.3f}%"

    render_html(
        f"""
        <div class="top-bar">
            <div class="top-bar-left">
                <span class="brand-mark" aria-hidden="true"><i class="on"></i><i></i><i></i><i class="on"></i></span>
                <span class="system-title">Imbalance Lab</span>
                <span class="system-divider">/</span>
                <span class="system-env">Credit Card Fraud · Imbalanced-learn</span>
            </div>
            <div class="top-bar-right">
                <div class="status-pill">
                    <span class="status-dot {status_dot_cls}"></span>
                    <span>{status_text}</span>
                </div>
                <span class="version-tag">v2.1 · Imbalanced-learn</span>
            </div>
        </div>
        <div class="hero-strip">
            <div>
                <div class="hero-eyebrow">IMBALANCED-LEARN RESEARCH WORKBENCH · REPEATED STRATIFIED CV</div>
                <h1 class="hero-h1">Phát hiện gian lận thẻ tín dụng trên dữ liệu mất cân bằng</h1>
                <p class="hero-lead">
                    Khảo sát {n_total:,} giao dịch thực tế (mlg-ulb/creditcardfraud, tỷ lệ 1 : 570), cố định Random Forest và đối chiếu Random Undersampling, SMOTE, ADASYN, SMOTE-Tomek theo Recall, F1-score và PR-AUC.
                </p>
            </div>
            <div class="hero-facts">
                <div class="hero-fact">
                    <div class="hero-fact-label">Số bản ghi</div>
                    <div class="hero-fact-val">{n_total:,}</div>
                    <div class="hero-fact-sub">Stratified Sample</div>
                </div>
                <div class="hero-fact">
                    <div class="hero-fact-label">Tỷ lệ gian lận</div>
                    <div class="hero-fact-val" style="color: var(--color-fraud);">{imbalance_str}</div>
                    <div class="hero-fact-sub">Lệch lớp 1 : 570</div>
                </div>
                <div class="hero-fact">
                    <div class="hero-fact-label">Phương pháp dẫn đầu</div>
                    <div class="hero-fact-val" title="{champion_name}">{champion_name}</div>
                    <div class="hero-fact-sub">{best_pr_sub}</div>
                </div>
            </div>
        </div>
        """
    )


def render_sidebar(df: pd.DataFrame, model_ready: bool, best_row):
    """Render sidebar command rail with champion status card and specifications."""
    n_total = len(df)
    n_fraud = int(df[TARGET_COL].sum())
    fraud_pct = (n_fraud / max(n_total, 1)) * 100.0
    has_data = RAW_DATA_FILE.exists()
    has_metrics = METRICS_SUMMARY_FILE.exists()
    has_ratio_study = RATIO_STUDY_FILE.exists()

    rec_th = get_recommended_threshold()
    champ_name = str(best_row.get("resampler_display", best_row["model"])) if best_row is not None else "Chưa huấn luyện"
    best_pr_auc = f"{best_row['pr_auc']:.4f}" if best_row is not None else "—"
    best_f1 = f"{best_row['f1_score']:.4f}" if best_row is not None else "—"
    eval_mode_label = (
        f"{CV_N_SPLITS}x{CV_N_REPEATS} Stratified CV"
        if best_row is not None and str(best_row.get("eval_mode", "cv")) == "cv"
        else "Hold-out 80/20"
    )

    def _status_badge(ok: bool, ok_text: str, miss_text: str) -> str:
        dot = "status-dot--ready" if ok else "status-dot--warn"
        txt = ok_text if ok else miss_text
        return f'<span class="kv-status"><span class="status-dot {dot}"></span>{txt}</span>'

    with st.sidebar:
        render_html(
            f"""
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">Imbalanced-Learn Bench</div>
                <div class="sidebar-pill">{ICON_SHIELD}<span>In-Fold Resampling · Zero Leakage</span></div>
            </div>
            <div class="sidebar-champion">
                <div class="sidebar-champion-tag">CHAMPION PIPELINE · {eval_mode_label.upper()}</div>
                <div class="sidebar-champion-name">{champ_name}</div>
                <div class="sidebar-champion-metrics">
                    <div>
                        <div class="scm-label">PR-AUC</div>
                        <div class="scm-val" style="color: var(--color-legit);">{best_pr_auc}</div>
                    </div>
                    <div>
                        <div class="scm-label">F1-Score</div>
                        <div class="scm-val">{best_f1}</div>
                    </div>
                    <div>
                        <div class="scm-label">Ngưỡng</div>
                        <div class="scm-val" style="color: var(--p-accent);">{rec_th:.2f}</div>
                    </div>
                </div>
            </div>
            <div class="sidebar-label">Đặc trưng mất cân bằng</div>
            <table class="kv-table">
                <tr><td class="kv-key">Tổng giao dịch</td><td class="kv-val">{n_total:,}</td></tr>
                <tr><td class="kv-key">Gian lận (Class 1)</td><td class="kv-val">{n_fraud:,} ({fraud_pct:.3f}%)</td></tr>
                <tr><td class="kv-key">Chế độ thẩm định</td><td class="kv-val">{eval_mode_label}</td></tr>
                <tr><td class="kv-key">Chống rò rỉ</td><td class="kv-val">In-Fold Fit Only</td></tr>
            </table>
            <div class="sidebar-label">Cấu hình thực nghiệm</div>
            <table class="kv-table">
                <tr><td class="kv-key">Resampling</td><td class="kv-val">RUS, SMOTE, ADASYN, Tomek</td></tr>
                <tr><td class="kv-key">Mô hình cố định</td><td class="kv-val">Random Forest (100 trees)</td></tr>
                <tr><td class="kv-key">Chỉ số chính</td><td class="kv-val">Recall · F1 · PR-AUC</td></tr>
            </table>
            <div class="sidebar-label">Trạng thái Artifact</div>
            <table class="kv-table">
                <tr><td class="kv-key">Dữ liệu thô</td><td class="kv-val">{_status_badge(has_data, "Sẵn sàng", "Thiếu file")}</td></tr>
                <tr><td class="kv-key">Pipeline dự báo</td><td class="kv-val">{_status_badge(model_ready, "Đã nạp", "Chưa nạp")}</td></tr>
                <tr><td class="kv-key">Bảng đối chiếu</td><td class="kv-val">{_status_badge(has_metrics, "Đã lưu", "Chưa có")}</td></tr>
                <tr><td class="kv-key">Khảo sát tỷ lệ</td><td class="kv-val">{_status_badge(has_ratio_study, "Đã lưu", "Chưa chạy")}</td></tr>
            </table>
            """
        )


def render_pipeline_diagram():
    """Render technical HTML/CSS pipeline diagram with subtle 3.2s comet pulse."""
    render_html(
        f"""
        <div class="dg-card">
            <div class="dg-card-head">
                <span class="dg-card-title">Luồng xử lý mất cân bằng chống rò rỉ (In-Fold ImbPipeline)</span>
                <span class="dg-card-meta">Stratified K-Fold → RobustScaler → Imbalanced-learn → Fixed Random Forest</span>
            </div>
            <div class="dg-flow">
                <div class="dg-node">
                    <div class="dg-node-top">
                        <span class="dg-step-tag">01</span>
                        <span class="dg-node-icon">{ICON_DATABASE}</span>
                    </div>
                    <div class="dg-node-title">Dữ liệu lệch 1:570</div>
                    <div class="dg-node-meta">35 Fraud / 19,965 Normal</div>
                </div>
                <div class="dg-conn"></div>
                <div class="dg-node">
                    <div class="dg-node-top">
                        <span class="dg-step-tag">02</span>
                        <span class="dg-node-icon">{ICON_SLIDERS}</span>
                    </div>
                    <div class="dg-node-title">RobustScaler (In-Fold)</div>
                    <div class="dg-node-meta">Fit riêng trên Train Fold</div>
                </div>
                <div class="dg-conn dg-conn--d2"></div>
                <div class="dg-node dg-node--accent">
                    <div class="dg-node-top">
                        <span class="dg-step-tag">03</span>
                        <span class="dg-node-icon">{ICON_LAYERS}</span>
                    </div>
                    <div class="dg-node-title">Imbalanced-learn</div>
                    <div class="dg-node-meta">RUS / SMOTE / ADASYN / Tomek</div>
                </div>
                <div class="dg-conn dg-conn--d3"></div>
                <div class="dg-node">
                    <div class="dg-node-top">
                        <span class="dg-step-tag">04</span>
                        <span class="dg-node-icon">{ICON_TARGET}</span>
                    </div>
                    <div class="dg-node-title">Mô hình cố định</div>
                    <div class="dg-node-meta">Random Forest (100 trees)</div>
                </div>
            </div>
        </div>
        """
    )


def render_confusion_matrix_html(row: pd.Series):
    """Render native dark-theme 2x2 confusion matrix with rates and mini-metrics strip."""
    tn = int(row["true_negatives"])
    fp = int(row["false_positives"])
    fn = int(row["false_negatives"])
    tp = int(row["true_positives"])

    neg_total = max(tn + fp, 1)
    pos_total = max(tp + fn, 1)
    tnr_pct = (tn / neg_total) * 100.0
    fpr_pct = (fp / neg_total) * 100.0
    fnr_pct = (fn / pos_total) * 100.0
    tpr_pct = (tp / pos_total) * 100.0

    render_html(
        f"""
        <div class="cm-grid">
            <div></div>
            <div class="cm-axis-head">Dự báo: Bình thường</div>
            <div class="cm-axis-head">Dự báo: Gian lận</div>
            <div class="cm-axis-row">Thực tế:<br>Bình thường</div>
            <div class="cm-cell cm-cell--neutral">
                <div class="cm-val">{tn:,}</div>
                <div class="cm-rate">TNR {tnr_pct:.2f}%</div>
                <div class="cm-tag">True Negative (TN)</div>
            </div>
            <div class="cm-cell cm-cell--warn">
                <div class="cm-val" style="color: var(--color-warn);">{fp:,}</div>
                <div class="cm-rate">FPR {fpr_pct:.2f}%</div>
                <div class="cm-tag">False Positive (FP)</div>
            </div>
            <div class="cm-axis-row">Thực tế:<br>Gian lận</div>
            <div class="cm-cell cm-cell--bad">
                <div class="cm-val" style="color: var(--color-fraud);">{fn:,}</div>
                <div class="cm-rate">FNR {fnr_pct:.1f}%</div>
                <div class="cm-tag">False Negative (FN)</div>
            </div>
            <div class="cm-cell cm-cell--good">
                <div class="cm-val" style="color: var(--color-legit);">{tp:,}</div>
                <div class="cm-rate">Recall {tpr_pct:.1f}%</div>
                <div class="cm-tag">True Positive (TP)</div>
            </div>
        </div>
        <div class="cm-mini-strip">
            <div class="cm-mini-item">
                <div class="cm-mini-label">Recall</div>
                <div class="cm-mini-val">{float(row['recall']):.4f}</div>
            </div>
            <div class="cm-mini-item">
                <div class="cm-mini-label">Precision</div>
                <div class="cm-mini-val">{float(row['precision']):.4f}</div>
            </div>
            <div class="cm-mini-item">
                <div class="cm-mini-label">F1-Score</div>
                <div class="cm-mini-val" style="color: var(--p-accent);">{float(row['f1_score']):.4f}</div>
            </div>
            <div class="cm-mini-item">
                <div class="cm-mini-label">PR-AUC</div>
                <div class="cm-mini-val" style="color: var(--color-legit);">{float(row['pr_auc']):.4f}</div>
            </div>
        </div>
        """
    )


@st.cache_data
def _prepare_eda_data(df: pd.DataFrame) -> dict:
    """Precompute KPI summaries, chart samples, and table previews for the EDA tab."""
    n_total = len(df)
    fraud_mask = df[TARGET_COL] == 1
    n_fraud = int(fraud_mask.sum())
    n_normal = n_total - n_fraud
    fraud_pct = (n_fraud / max(n_total, 1)) * 100.0
    normal_pct = 100.0 - fraud_pct

    avg_normal_amount = float(df.loc[~fraud_mask, "Amount"].mean())
    avg_fraud_amount = float(df.loc[fraud_mask, "Amount"].mean())
    imbalance_ratio = f"1 : {int(n_normal / max(n_fraud, 1))}"

    class_df = pd.DataFrame({
        "Class": ["Bình thường (0)", "Gian lận (1)"],
        "Count": [n_normal, n_fraud],
        "LabelText": [f"{n_normal:,} ({normal_pct:.2f}%)", f"{n_fraud:,} ({fraud_pct:.3f}%)"],
        "Percentage": [normal_pct, fraud_pct],
        "Color": ["#34d399", "#f87171"],
    })

    normal_df = df.loc[~fraud_mask]
    fraud_df = df.loc[fraud_mask]

    sample_subset = pd.concat([
        normal_df.sample(n=min(1200, n_normal), random_state=42),
        fraud_df,
    ]).copy()
    sample_subset["Type"] = sample_subset[TARGET_COL].map({0: "Bình thường", 1: "Gian lận"})

    fraud_hours = (fraud_df["Time"] // 3600) % 24
    hourly_fraud = (
        fraud_hours.value_counts()
        .reindex(range(24), fill_value=0)
        .rename_axis("Hour")
        .reset_index(name="Incidents")
    )

    scatter_sample = pd.concat([
        normal_df.sample(n=min(650, n_normal), random_state=42),
        fraud_df,
    ]).copy()
    scatter_sample["Status"] = scatter_sample[TARGET_COL].map({0: "Bình thường", 1: "Gian lận"})

    previews = {
        "Tất cả giao dịch": df.head(50),
        "Chỉ gian lận (Class 1)": fraud_df.head(50),
        "Chỉ hợp lệ (Class 0)": normal_df.head(50),
    }

    return {
        "n_total": n_total,
        "n_fraud": n_fraud,
        "n_normal": n_normal,
        "fraud_pct": fraud_pct,
        "normal_pct": normal_pct,
        "avg_normal_amount": avg_normal_amount,
        "avg_fraud_amount": avg_fraud_amount,
        "imbalance_ratio": imbalance_ratio,
        "class_df": class_df,
        "sample_subset": sample_subset,
        "hourly_fraud": hourly_fraud,
        "scatter_sample": scatter_sample,
        "previews": previews,
    }


@st.fragment
def _render_eda_inspector_fragment(previews: dict):
    """Render raw data inspector segmented radio + formatted dataframe inside a fragment."""
    filter_choice = st.radio(
        "Lọc bản ghi:",
        ["Tất cả giao dịch", "Chỉ gian lận (Class 1)", "Chỉ hợp lệ (Class 0)"],
        horizontal=True,
        label_visibility="collapsed",
        key="eda_filter_choice",
    )
    st.dataframe(
        previews[filter_choice],
        use_container_width=True,
        height=265,
        hide_index=True,
        column_config={
            "Time": st.column_config.NumberColumn("Time (s)", format="%.0f s"),
            "Amount": st.column_config.NumberColumn("Amount ($)", format="$%.2f"),
            "Class": st.column_config.NumberColumn("Class", format="%d"),
        },
    )


def render_eda_tab(df: pd.DataFrame):
    """Exploratory Data Analysis tab with KPI strip, Accuracy Paradox callout, and Altair charts."""
    render_section_meta(
        "01 · PHÂN TÍCH KHÁM PHÁ (EDA)",
        "Phân bố giao dịch và độ lệch không gian đặc trưng",
        "Định lượng mức độ mất cân bằng lớp giữa giao dịch hợp lệ và gian lận theo thời gian, giá trị và thành phần PCA.",
    )

    eda = _prepare_eda_data(df)
    n_total = eda["n_total"]
    n_fraud = eda["n_fraud"]
    n_normal = eda["n_normal"]
    fraud_pct = eda["fraud_pct"]
    normal_pct = eda["normal_pct"]
    avg_normal_amount = eda["avg_normal_amount"]
    avg_fraud_amount = eda["avg_fraud_amount"]
    imbalance_ratio = eda["imbalance_ratio"]

    render_html(
        f"""
        <div class="kpi-strip">
            <div class="kpi-item">
                <div class="kpi-label">{ICON_DATABASE}<span>Tổng số giao dịch</span></div>
                <div class="kpi-value">{n_total:,}</div>
                <div class="kpi-sub">Bản ghi hợp nhất</div>
            </div>
            <div class="kpi-item">
                <div class="kpi-label">{ICON_CHECK}<span>Tỷ lệ hợp lệ</span></div>
                <div class="kpi-value" style="color: var(--color-legit);">{normal_pct:.2f}%</div>
                <div class="kpi-sub">{n_normal:,} giao dịch</div>
            </div>
            <div class="kpi-item kpi-item--alert">
                <div class="kpi-label">{ICON_ALERT}<span>Số ca gian lận</span></div>
                <div class="kpi-value" style="color: var(--color-fraud);">{n_fraud:,}</div>
                <div class="kpi-sub" style="color: var(--color-fraud);">{fraud_pct:.3f}% tổng mẫu</div>
            </div>
            <div class="kpi-item">
                <div class="kpi-label">{ICON_TARGET}<span>Độ lệch mất cân bằng</span></div>
                <div class="kpi-value">{imbalance_ratio}</div>
                <div class="kpi-sub">Tỷ số bình thường / gian lận</div>
            </div>
            <div class="kpi-item">
                <div class="kpi-label">{ICON_ACTIVITY}<span>Giá trị gian lận TB</span></div>
                <div class="kpi-value">${avg_fraud_amount:.2f}</div>
                <div class="kpi-sub">Hợp lệ TB: ${avg_normal_amount:.2f}</div>
            </div>
        </div>
        """
    )

    render_callout(
        "Nghịch lý Accuracy trong bài toán mất cân bằng cực đoan",
        f"Với tỷ lệ lệch <b>{imbalance_ratio}</b> ({fraud_pct:.3f}% gian lận), một bộ phân loại ngây thơ dự đoán <i>100% hợp lệ</i> vẫn đạt "
        f"<b>Accuracy = {normal_pct:.3f}%</b>, nhưng <b>Recall = 0.0000</b> và bỏ lọt toàn bộ {n_fraud} ca gian lận. "
        f"Vì vậy nghiên cứu cố định Random Forest và đánh giá bằng <b>Recall, F1-score, PR-AUC</b> trên <b>Repeated Stratified {CV_N_SPLITS}x{CV_N_REPEATS}-Fold CV</b>.",
        variant="info",
        icon_svg=ICON_ALERT,
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        render_chart_header("Phân bố hai lớp (Thang Symlog)", "So sánh số lượng bản ghi")
        bars = (
            alt.Chart(eda["class_df"])
            .mark_bar(cornerRadius=4, size=26)
            .encode(
                x=alt.X("Count:Q", title="Số lượng giao dịch (symlog)", scale=alt.Scale(type="symlog", domain=[0, 80000])),
                y=alt.Y("Class:N", title="", sort="-x"),
                color=alt.Color("Color:N", scale=None),
                tooltip=["Class", alt.Tooltip("Count:Q", format=","), alt.Tooltip("Percentage:Q", format=".3f", title="Tỷ lệ (%)")],
            )
        )
        bar_labels = (
            alt.Chart(eda["class_df"])
            .mark_text(align="left", dx=8, color="#eef2f7", font="JetBrains Mono, monospace", fontSize=11.5)
            .encode(
                x=alt.X("Count:Q"),
                y=alt.Y("Class:N", sort="-x"),
                text="LabelText:N",
            )
        )
        st.altair_chart(style_altair(bars + bar_labels, height=225), use_container_width=True)

    with c2:
        render_chart_header("Phân tán giá trị giao dịch", "Thang đo Symlog ($)")
        box_chart = (
            alt.Chart(eda["sample_subset"])
            .mark_boxplot(extent="min-max", size=40)
            .encode(
                x=alt.X("Type:N", title="Nhóm giao dịch"),
                y=alt.Y("Amount:Q", title="Giá trị ($)", scale=alt.Scale(type="symlog")),
                color=alt.Color(
                    "Type:N",
                    scale=alt.Scale(domain=["Bình thường", "Gian lận"], range=["#34d399", "#f87171"]),
                    legend=None,
                ),
                tooltip=["Type", alt.Tooltip("Amount:Q", format="$.2f")],
            )
        )
        st.altair_chart(style_altair(box_chart, height=225), use_container_width=True)

    c3, c4 = st.columns(2, gap="large")
    with c3:
        render_chart_header("Tần suất gian lận theo chu kỳ 24 giờ", "Tổng hợp theo giờ UTC")
        base_hr = alt.Chart(eda["hourly_fraud"]).encode(
            x=alt.X("Hour:Q", title="Khung giờ (0–23h)", scale=alt.Scale(domain=[0, 23])),
            y=alt.Y("Incidents:Q", title="Số ca gian lận"),
            tooltip=[alt.Tooltip("Hour:Q", title="Giờ UTC"), alt.Tooltip("Incidents:Q", title="Số ca gian lận")],
        )
        hr_area = base_hr.mark_area(color="#f87171", opacity=0.14)
        hr_line = base_hr.mark_line(color="#f87171", strokeWidth=2)
        hr_pts = base_hr.mark_point(color="#f87171", filled=True, size=46)
        st.altair_chart(style_altair(hr_area + hr_line + hr_pts, height=225), use_container_width=True)

    with c4:
        render_chart_header("Biên phân tách không gian ẩn (V14 và V12)", "Mẫu đối chiếu PCA")
        scatter_chart = (
            alt.Chart(eda["scatter_sample"])
            .mark_circle(size=34, opacity=0.76)
            .encode(
                x=alt.X("V14:Q", title="Thành phần PCA V14"),
                y=alt.Y("V12:Q", title="Thành phần PCA V12"),
                color=alt.Color(
                    "Status:N",
                    scale=alt.Scale(domain=["Bình thường", "Gian lận"], range=["#64748b", "#f87171"]),
                    title="Phân loại",
                ),
                tooltip=["Status", alt.Tooltip("V14:Q", format=".3f"), alt.Tooltip("V12:Q", format=".3f"), alt.Tooltip("Amount:Q", format="$.2f")],
            )
        )
        st.altair_chart(style_altair(scatter_chart, height=225), use_container_width=True)

    render_chart_header("Kiểm tra bản ghi dữ liệu gốc", "Hiển thị tối đa 50 dòng theo bộ lọc", margin_top=14)
    _render_eda_inspector_fragment(eda["previews"])


@st.fragment
def _render_bench_metric_chart_fragment(metrics_df: pd.DataFrame):
    """Render metric comparison bar chart with direct labels and baseline reference rule."""
    metric_choice = st.selectbox(
        "Chỉ số đối chiếu:",
        ["recall", "f1_score", "pr_auc", "precision", "roc_auc"],
        key="bench_metric_choice",
        format_func=lambda x: {
            "recall": "Recall (Tỷ lệ phát hiện đúng gian lận)",
            "f1_score": "F1-Score (Trung bình điều hòa Precision và Recall)",
            "pr_auc": "PR-AUC (Diện tích đường cong Precision-Recall)",
            "precision": "Precision (Độ chính xác của cảnh báo)",
            "roc_auc": "ROC-AUC (Diện tích dưới đường cong ROC)",
        }[x],
        label_visibility="collapsed",
    )

    chart_data = metrics_df.sort_values(by=metric_choice, ascending=False).copy()
    label_col = "resampler_display" if "resampler_display" in chart_data.columns else "model"
    top_val = float(chart_data[metric_choice].max()) if not chart_data.empty else 1.0
    chart_data["_tier"] = np.where(
        chart_data["resampler"] == "none",
        "Baseline",
        np.where(chart_data[metric_choice] >= top_val - 1e-6, "Dẫn đầu", "Resampling"),
    )
    chart_data["_val_str"] = chart_data[metric_choice].map(lambda v: f"{v:.4f}")

    bars = (
        alt.Chart(chart_data)
        .mark_bar(cornerRadius=3, height=20)
        .encode(
            x=alt.X(f"{metric_choice}:Q", title=f"Điểm {metric_choice.upper()}", scale=alt.Scale(domain=[0, 1.08])),
            y=alt.Y(f"{label_col}:N", title="", sort="-x"),
            color=alt.Color(
                "_tier:N",
                scale=alt.Scale(
                    domain=["Dẫn đầu", "Resampling", "Baseline"],
                    range=["#34d399", "#5ab9fc", "#64748b"],
                ),
                legend=None,
            ),
            tooltip=["model", "sampling_strategy", alt.Tooltip(f"{metric_choice}:Q", format=".4f")],
        )
    )
    labels = (
        alt.Chart(chart_data)
        .mark_text(align="left", dx=6, color="#eef2f7", font="JetBrains Mono, monospace", fontSize=11)
        .encode(
            x=alt.X(f"{metric_choice}:Q"),
            y=alt.Y(f"{label_col}:N", sort="-x"),
            text="_val_str:N",
        )
    )

    layered = bars + labels
    baseline_sub = chart_data[chart_data["resampler"] == "none"]
    if not baseline_sub.empty:
        base_score = float(baseline_sub.iloc[0][metric_choice])
        rule_df = pd.DataFrame({"x": [base_score]})
        base_rule = (
            alt.Chart(rule_df)
            .mark_rule(strokeDash=[4, 4], color="#94a3b8", strokeWidth=1.5)
            .encode(x="x:Q")
        )
        layered = layered + base_rule

    st.altair_chart(style_altair(layered, height=295), use_container_width=True)


@st.fragment
def _render_bench_cm_fragment(metrics_df: pd.DataFrame):
    """Render confusion matrix and diagnostic curves selector in a fragment."""
    selected_model = st.selectbox(
        "Chọn pipeline kiểm tra:",
        metrics_df["model"].tolist(),
        label_visibility="collapsed",
        key="bench_selected_model",
    )
    if selected_model:
        selected_row = metrics_df[metrics_df["model"] == selected_model].iloc[0]
        safe_name = _safe_filename(selected_model)
        curve_path = FIGURES_DIR / f"curves_{safe_name}.png"

        col_art1, col_art2 = st.columns([1.0, 1.1], gap="large")
        with col_art1:
            render_confusion_matrix_html(selected_row)
        with col_art2:
            render_figure_stage(
                curve_path,
                title=f"Đường cong PR & ROC · {selected_row.get('resampler_display', selected_model)}",
                caption="High-DPI Diagnostic Curve",
            )


@st.fragment
def _render_bench_stat_fragment(stat_df: pd.DataFrame):
    """Render Wilcoxon statistical significance selector and table in a fragment."""
    stat_metric = st.selectbox(
        "Chọn chỉ số kiểm định:",
        ["pr_auc", "f1_score", "recall"],
        key="bench_stat_metric",
        format_func=lambda m: {"pr_auc": "PR-AUC", "f1_score": "F1-Score", "recall": "Recall"}[m],
    )
    sub_stat = stat_df[stat_df["metric"] == stat_metric][
        ["method", "baseline_mean", "method_mean", "mean_diff", "win_tie_loss", "wilcoxon_p_value", "significant_p05"]
    ].copy()
    sub_stat["significant_label"] = np.where(sub_stat["significant_p05"].astype(bool), "✓ Có ý nghĩa", "— Không")
    sub_stat = sub_stat.drop(columns=["significant_p05"]).rename(
        columns={
            "method": "Phương pháp",
            "baseline_mean": "Baseline TB",
            "method_mean": "Phương pháp TB",
            "mean_diff": "Chênh lệch (Δ)",
            "win_tie_loss": "Thắng/Hòa/Thua",
            "wilcoxon_p_value": "Wilcoxon p",
            "significant_label": "Ý nghĩa (p < 0.05)",
        }
    )
    st.dataframe(
        sub_stat,
        use_container_width=True,
        height=275,
        hide_index=True,
        column_config={
            "Baseline TB": st.column_config.NumberColumn("Baseline TB", format="%.4f"),
            "Phương pháp TB": st.column_config.NumberColumn("Phương pháp TB", format="%.4f"),
            "Chênh lệch (Δ)": st.column_config.NumberColumn("Chênh lệch (Δ)", format="%+.4f"),
            "Wilcoxon p": st.column_config.NumberColumn("Wilcoxon p", format="%.4f"),
        },
    )


def render_benchmark_tab(df: pd.DataFrame):
    """Imbalanced-learn benchmark evaluation tab."""
    render_section_meta(
        "02 · THỰC NGHIỆM IMBALANCED-LEARN (BENCHMARK)",
        "So sánh Data-level, Hybrid Cleaning, Ensemble & Post-processing",
        f"Cố định mô hình Random Forest, đánh giá bằng Repeated Stratified {CV_N_SPLITS}x{CV_N_REPEATS}-Fold CV, Nested Threshold Tuning không rò rỉ và phân tích chi phí theo Amount.",
    )

    render_pipeline_diagram()

    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([1.15, 1.15, 1.05, 1.05], gap="medium")
    with ctrl_col1:
        st.text_input(
            "Mô hình cố định:",
            value="Random Forest (scikit-learn)",
            disabled=True,
        )
        selected_clf = DEFAULT_CLASSIFIER
    with ctrl_col2:
        eval_mode = st.selectbox(
            "Chế độ thẩm định:",
            ["cv", "holdout"],
            key="bench_eval_mode",
            format_func=lambda x: f"Repeated Stratified {CV_N_SPLITS}x{CV_N_REPEATS}-Fold CV" if x == "cv" else "Hold-out 80/20 (7 ca Test)",
        )
    with ctrl_col3:
        sampling_strategy = st.selectbox(
            "Tỷ lệ sampling_strategy:",
            [0.1, 0.05, 0.25, 0.5, 1.0],
            key="bench_sampling_strategy",
            format_func=lambda r: {
                0.05: "0.05 (~1:20)",
                0.1: "0.10 (~1:10 · Tối ưu)",
                0.25: "0.25 (~1:4)",
                0.5: "0.50 (~1:2)",
                1.0: "1.00 (1:1 · Mặc định)",
            }[r],
        )
    with ctrl_col4:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        run_btn = st.button("Chạy thực nghiệm Imbalanced-learn", type="primary", use_container_width=True, key="bench_run_btn")

    include_cw = st.checkbox(
        "Đối chiếu thêm Class-Weighted (xử lý mất cân bằng ở tầng thuật toán: class_weight='balanced')",
        value=True,
        key="bench_include_cw",
    )

    if run_btn:
        with st.spinner(f"Đang chạy benchmark ({eval_mode.upper()}, ratio={sampling_strategy}, {selected_clf.upper()})..."):
            X_full = df.drop(columns=[TARGET_COL])
            y_full = df[TARGET_COL].astype(int)
            X_train, X_test, y_train, y_test, preprocessor = prepare_train_test_split(df)
            preprocessor.save()
            run_benchmark(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                X_full=X_full,
                y_full=y_full,
                resamplers=BENCHMARK_RESAMPLERS,
                classifiers=[selected_clf],
                eval_mode=eval_mode,
                sampling_strategy=sampling_strategy,
                include_class_weighted=include_cw,
            )
            st.cache_resource.clear()
            st.rerun()

    metrics_df, best_row = get_best_model_summary()
    if metrics_df is None or metrics_df.empty:
        render_callout(
            "Chưa có kết quả thực nghiệm",
            "Nhấn nút <b>Chạy thực nghiệm Imbalanced-learn</b> ở trên để huấn luyện và sinh bảng đối chiếu.",
            variant="info",
            icon_svg=ICON_LAYERS,
        )
        return

    baseline_rows = metrics_df[metrics_df["resampler"] == "none"]
    baseline_pr = float(baseline_rows.iloc[0]["pr_auc"]) if not baseline_rows.empty else None
    baseline_rec = float(baseline_rows.iloc[0]["recall"]) if not baseline_rows.empty else None
    baseline_f1 = float(baseline_rows.iloc[0]["f1_score"]) if not baseline_rows.empty else None

    if best_row is not None:
        rec_diff = (best_row["recall"] - baseline_rec) * 100.0 if baseline_rec is not None else 0.0
        pr_diff = best_row["pr_auc"] - baseline_pr if baseline_pr is not None else 0.0
        f1_diff = best_row["f1_score"] - baseline_f1 if baseline_f1 is not None else 0.0
        rec_badge = f'<span class="delta-badge delta-badge--pos">{rec_diff:+.1f}% vs Base</span>' if baseline_rec is not None else ""
        pr_badge = f'<span class="delta-badge delta-badge--pos">{pr_diff:+.4f} vs Base</span>' if baseline_pr is not None else ""
        f1_badge = f'<span class="delta-badge delta-badge--pos">{f1_diff:+.4f} vs Base</span>' if baseline_f1 is not None else ""

        champ_display = best_row.get("resampler_display", best_row["model"])
        render_html(
            f"""
            <div class="kpi-strip" style="grid-template-columns: repeat(4, 1fr);">
                <div class="kpi-item">
                    <div class="kpi-label">{ICON_SHIELD}<span>Phương pháp dẫn đầu</span></div>
                    <div class="kpi-value" style="font-size: 16px; color: var(--p-accent);">{champ_display}</div>
                    <div class="kpi-sub">Tỷ lệ: {best_row.get('sampling_strategy', 'N/A')}</div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-label">{ICON_TARGET}<span>Recall (Phát hiện gian lận)</span></div>
                    <div class="kpi-value">{best_row['recall']:.4f}</div>
                    <div class="kpi-sub">TP: {int(best_row['true_positives'])}/{int(best_row['true_positives']) + int(best_row['false_negatives'])} {rec_badge}</div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-label">{ICON_ACTIVITY}<span>F1-Score</span></div>
                    <div class="kpi-value">{best_row['f1_score']:.4f}</div>
                    <div class="kpi-sub">Prec: {best_row['precision']:.4f} {f1_badge}</div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-label">{ICON_CHECK}<span>PR-AUC</span></div>
                    <div class="kpi-value" style="color: var(--color-legit);">{best_row['pr_auc']:.4f}</div>
                    <div class="kpi-sub">FN: {int(best_row['false_negatives'])} · FP: {int(best_row['false_positives'])} {pr_badge}</div>
                </div>
            </div>
            """
        )

    render_chart_header(
        "Bảng kết quả so sánh Recall, F1-score, PR-AUC",
        "Thanh tiến độ trực quan tỷ lệ hiệu năng từng phương pháp",
    )

    col_map = [
        ("resampler_display", "Phương pháp"),
        ("sampling_strategy", "Tỷ lệ"),
        ("recall", "Recall"),
        ("f1_score", "F1-Score"),
        ("pr_auc", "PR-AUC"),
        ("precision", "Precision"),
        ("nested_opt_threshold_mean", "Ngưỡng"),
        ("brier_score", "Brier"),
        ("fraud_amount_caught", "Thu hồi ($)"),
        ("total_financial_cost", "Chi phí ($)"),
        ("true_positives", "TP"),
        ("false_negatives", "FN"),
        ("false_positives", "FP"),
    ]
    avail_pairs = [(src, dst) for src, dst in col_map if src in metrics_df.columns]
    leader_df = metrics_df[[src for src, _ in avail_pairs]].rename(columns=dict(avail_pairs)).copy()

    col_cfg = {
        "Recall": st.column_config.ProgressColumn("Recall", min_value=0.0, max_value=1.0, format="%.4f"),
        "F1-Score": st.column_config.ProgressColumn("F1-Score", min_value=0.0, max_value=1.0, format="%.4f"),
        "PR-AUC": st.column_config.ProgressColumn("PR-AUC", min_value=0.0, max_value=1.0, format="%.4f"),
        "Precision": st.column_config.ProgressColumn("Precision", min_value=0.0, max_value=1.0, format="%.4f"),
        "Ngưỡng": st.column_config.NumberColumn("Ngưỡng", format="%.2f"),
        "Brier": st.column_config.NumberColumn("Brier", format="%.4f"),
        "Thu hồi ($)": st.column_config.NumberColumn("Thu hồi ($)", format="$%,.0f"),
        "Chi phí ($)": st.column_config.NumberColumn("Chi phí ($)", format="$%,.0f"),
        "TP": st.column_config.NumberColumn("TP", format="%d"),
        "FN": st.column_config.NumberColumn("FN", format="%d"),
        "FP": st.column_config.NumberColumn("FP", format="%d"),
    }
    active_col_cfg = {k: v for k, v in col_cfg.items() if k in leader_df.columns}
    st.dataframe(leader_df, use_container_width=True, height=360, hide_index=True, column_config=active_col_cfg)

    render_chart_header(
        "So sánh trực quan Recall, F1-score và PR-AUC",
        "Đường đứt nét biểu thị mức Baseline (None)",
        margin_top=18,
    )
    _render_bench_metric_chart_fragment(metrics_df)

    if {"train_normal_before", "train_fraud_before", "train_normal_after", "train_fraud_after"}.issubset(metrics_df.columns):
        render_chart_header(
            "Tác động lên tập Train & Đường biên đánh đổi Precision–Recall",
            "Biến đổi mẫu Imbalanced-learn (trái) & Pareto Precision vs Recall (phải)",
            margin_top=18,
        )
        dist_col, pr_col = st.columns([1.05, 1.1], gap="large")
        with dist_col:
            dist_cols = [
                c for c in [
                    "resampler_display", "train_normal_before", "train_fraud_before",
                    "train_normal_after", "train_fraud_after", "synthetic_frauds_added",
                    "majority_removed", "minority_removed", "tomek_links_removed", "enn_cleaned_total",
                    "imbalance_ratio_after",
                ]
                if c in metrics_df.columns
            ]
            dist_df = metrics_df[dist_cols].rename(
                columns={
                    "resampler_display": "Phương pháp",
                    "train_normal_before": "C0 Trước",
                    "train_fraud_before": "C1 Trước",
                    "train_normal_after": "C0 Sau",
                    "train_fraud_after": "C1 Sau",
                    "synthetic_frauds_added": "C1 Tổng hợp (+)",
                    "majority_removed": "C0 Loại (-)",
                    "minority_removed": "C1 Loại (-)",
                    "tomek_links_removed": "Tomek",
                    "enn_cleaned_total": "ENN",
                    "imbalance_ratio_after": "Tỷ lệ sau",
                }
            )
            st.dataframe(dist_df, use_container_width=True, height=255, hide_index=True)
            with st.expander("Xem code mẫu Imbalanced-learn (chống rò rỉ dữ liệu)", expanded=False):
                st.code(
                    """from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler, TomekLinks, EditedNearestNeighbours
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN
from imblearn.combine import SMOTETomek, SMOTEENN
from sklearn.ensemble import RandomForestClassifier

samplers = {
    "Random Undersampling": RandomUnderSampler(sampling_strategy=0.1, random_state=42),
    "SMOTE": SMOTE(sampling_strategy=0.1, random_state=42),
    "Borderline-SMOTE": BorderlineSMOTE(sampling_strategy=0.1, random_state=42),
    "ADASYN": ADASYN(sampling_strategy=0.1, random_state=42),
    "SMOTE-Tomek (all)": SMOTETomek(sampling_strategy=0.1, tomek=TomekLinks(sampling_strategy="all"), random_state=42),
    "SMOTE-ENN": SMOTEENN(sampling_strategy=0.1, enn=EditedNearestNeighbours(sampling_strategy="all"), random_state=42),
}

for name, sampler in samplers.items():
    pipe = ImbPipeline([
        ("scaler", FraudDataPreprocessor()),
        ("resampler", sampler),
        ("classifier", RandomForestClassifier(n_estimators=100, max_depth=14, random_state=42)),
    ])
    pipe.fit(X_train, y_train)
""",
                    language="python",
                )

        with pr_col:
            pareto_df = metrics_df.copy()
            label_field = "resampler_display" if "resampler_display" in pareto_df.columns else "model"
            pareto_pts = (
                alt.Chart(pareto_df)
                .mark_circle(opacity=0.92, stroke="#080b12", strokeWidth=1.2)
                .encode(
                    x=alt.X("recall:Q", title="Recall", scale=alt.Scale(domain=[0.65, 0.96])),
                    y=alt.Y("precision:Q", title="Precision", scale=alt.Scale(domain=[0.20, 1.02])),
                    size=alt.Size("f1_score:Q", title="F1-Score", scale=alt.Scale(range=[90, 340]), legend=None),
                    color=alt.Color(
                        f"{label_field}:N",
                        scale=alt.Scale(range=FINTECH_PALETTE),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip(f"{label_field}:N", title="Phương pháp"),
                        alt.Tooltip("recall:Q", format=".4f", title="Recall"),
                        alt.Tooltip("precision:Q", format=".4f", title="Precision"),
                        alt.Tooltip("f1_score:Q", format=".4f", title="F1-Score"),
                        alt.Tooltip("pr_auc:Q", format=".4f", title="PR-AUC"),
                    ],
                )
            )
            pareto_txt = (
                alt.Chart(pareto_df)
                .mark_text(align="left", dx=8, dy=-4, color="#bcc7d6", font="Be Vietnam Pro, sans-serif", fontSize=10.5)
                .encode(
                    x="recall:Q",
                    y="precision:Q",
                    text=f"{label_field}:N",
                )
            )
            st.altair_chart(style_altair(pareto_pts + pareto_txt, height=255), use_container_width=True)

            pr_comp_path = FIGURES_DIR / "pr_curves_comparison.png"
            if pr_comp_path.exists():
                with st.expander("Xem biểu đồ đường cong PR gốc (High-DPI Thesis Figure)", expanded=False):
                    render_figure_stage(
                        pr_comp_path,
                        title="Precision–Recall Curves Comparison",
                        caption="pr_curves_comparison.png",
                    )

    render_chart_header(
        "Kiểm tra ma trận nhầm lẫn và đường cong chẩn đoán",
        "Chọn từng pipeline để xem chi tiết TNR / FPR / FNR / Recall",
        margin_top=18,
    )
    _render_bench_cm_fragment(metrics_df)

    if STAT_TEST_FILE.exists():
        stat_df = _read_csv_cached(str(STAT_TEST_FILE), _file_mtime(STAT_TEST_FILE))
        if not stat_df.empty:
            render_chart_header(
                "Kiểm định Ý nghĩa Thống kê (Wilcoxon Signed-Rank Test vs Baseline)",
                "Kiểm chứng sự cải thiện trên các Fold CV có ý nghĩa thống kê (p < 0.05) hay không",
                margin_top=20,
            )
            _render_bench_stat_fragment(stat_df)


@st.cache_data
def _get_cached_train_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Compute and cache the stratified 80% scaled training split for Deep-Dive geometry."""
    X_tr, _, y_tr, _, _ = prepare_train_test_split(df)
    return X_tr, y_tr


@st.cache_data
def _get_cached_resampling_viz(
    _X_tr: pd.DataFrame,
    _y_tr: pd.Series,
    resampler_name: str,
    ratio: float,
    n_rows: int,
) -> tuple[dict, pd.DataFrame]:
    """Compute resampling counts and 2D (V14, V12) scatter data in a single pass, cached by (resampler, ratio)."""
    r_key = resampler_name.lower()
    random_state = 42
    max_normal_plot = 800

    X_arr = _X_tr.reset_index(drop=True)
    y_arr = _y_tr.reset_index(drop=True)
    orig_normal = X_arr[y_arr == 0]
    orig_fraud = X_arr[y_arr == 1]

    if r_key in NO_DATA_RESAMPLE_KEYS:
        counts = _summarize_resampling_counts(r_key, y_arr, y_arr)
        sampled_normal = orig_normal.sample(
            n=min(max_normal_plot, len(orig_normal)), random_state=random_state
        )
        df_norm = sampled_normal[["V14", "V12"]].copy()
        df_norm["SampleType"] = "Hợp lệ gốc (Class 0)"
        df_fraud = orig_fraud[["V14", "V12"]].copy()
        df_fraud["SampleType"] = "Gian lận gốc (Class 1)"
        return counts, pd.concat([df_norm, df_fraud], ignore_index=True)

    resampler = RESAMPLER_REGISTRY[r_key](random_state=random_state, sampling_strategy=ratio)
    X_res, y_res, n_fraud_pre_clean = _fit_resample_with_probe(resampler, r_key, X_arr, y_arr)
    counts = _summarize_resampling_counts(
        r_key, y_arr, y_res, n_fraud_pre_clean=n_fraud_pre_clean
    )

    X_res_df = pd.DataFrame(X_res, columns=X_arr.columns)
    y_res_s = pd.Series(y_res)

    if r_key == "rus":
        res_normal = X_res_df[y_res_s == 0]
        res_fraud = X_res_df[y_res_s == 1]
        if len(res_normal) > max_normal_plot:
            res_normal = res_normal.sample(n=max_normal_plot, random_state=random_state)
        df_norm = res_normal[["V14", "V12"]].copy()
        df_norm["SampleType"] = "Hợp lệ giữ lại (RUS)"
        df_fraud = res_fraud[["V14", "V12"]].copy()
        df_fraud["SampleType"] = "Gian lận gốc (Class 1)"
        return counts, pd.concat([df_norm, df_fraud], ignore_index=True)

    res_normal = X_res_df[y_res_s == 0]
    if len(res_normal) > max_normal_plot:
        res_normal = res_normal.sample(n=max_normal_plot, random_state=random_state)
    df_norm = res_normal[["V14", "V12"]].copy()
    df_norm["SampleType"] = "Hợp lệ gốc (Class 0)"

    orig_coords = set(map(tuple, np.round(orig_fraud[["V14", "V12"]].values, 8)))
    res_fraud_df = X_res_df[y_res_s == 1][["V14", "V12"]].copy()
    is_orig = [tuple(np.round(row, 8)) in orig_coords for row in res_fraud_df.values]

    df_fraud_orig = res_fraud_df[is_orig].copy()
    df_fraud_orig["SampleType"] = "Gian lận gốc (Class 1)"
    df_fraud_syn = res_fraud_df[[not v for v in is_orig]].copy()
    df_fraud_syn["SampleType"] = "Gian lận tổng hợp (Synthetic)"
    return counts, pd.concat([df_norm, df_fraud_orig, df_fraud_syn], ignore_index=True)


@st.fragment
def _render_deep_dive_geometry_fragment(df: pd.DataFrame):
    """Render Deep-Dive resampling geometry controls, KPIs, and scatter chart in a fragment."""
    g_col1, g_col2 = st.columns([1.2, 1.0], gap="medium")
    with g_col1:
        vis_resampler = st.selectbox(
            "Kỹ thuật Resampling muốn quan sát:",
            ["smote", "borderline_smote", "adasyn", "smote_tomek", "smote_enn", "rus", "none"],
            key="deep_vis_resampler",
            format_func=lambda k: RESAMPLER_DISPLAY_NAMES.get(k, k.upper()),
        )
    with g_col2:
        vis_ratio = st.selectbox(
            "Tỷ lệ sampling_strategy:",
            [0.1, 0.05, 0.25, 0.5, 1.0],
            key="deep_dive_ratio",
            format_func=lambda r: f"{r:.2f} (1:{int(round(1/r))})" if r < 1.0 else "1.00 (1:1)",
        )

    X_tr, y_tr = _get_cached_train_split(df)
    counts, geo_df = _get_cached_resampling_viz(X_tr, y_tr, vis_resampler, vis_ratio, len(df))

    render_html(
        f"""
        <div class="kpi-strip" style="grid-template-columns: repeat(4, 1fr);">
            <div class="kpi-item">
                <div class="kpi-label">{ICON_DATABASE}<span>Train Class 0 (Sau)</span></div>
                <div class="kpi-value">{counts['train_normal_after']:,}</div>
                <div class="kpi-sub">Trước: {counts['train_normal_before']:,} (Loại: {counts['majority_removed']:,})</div>
            </div>
            <div class="kpi-item">
                <div class="kpi-label">{ICON_ALERT}<span>Train Class 1 (Sau)</span></div>
                <div class="kpi-value" style="color: var(--color-fraud);">{counts['train_fraud_after']:,}</div>
                <div class="kpi-sub">Trước: {counts['train_fraud_before']:,} (Tổng hợp: +{counts['synthetic_frauds_added']:,})</div>
            </div>
            <div class="kpi-item">
                <div class="kpi-label">{ICON_TARGET}<span>Tỷ lệ sau Resample</span></div>
                <div class="kpi-value" style="color: var(--p-accent);">{counts['imbalance_ratio_after']}</div>
                <div class="kpi-sub">Gốc: 1 : {counts['train_normal_before'] // max(counts['train_fraud_before'], 1)}</div>
            </div>
            <div class="kpi-item">
                <div class="kpi-label">{ICON_LAYERS}<span>Làm sạch biên (Tomek / ENN)</span></div>
                <div class="kpi-value">{counts['tomek_links_removed'] + counts.get('enn_cleaned_total', 0)}</div>
                <div class="kpi-sub">C0 loại: {counts['majority_removed']:,} · C1 loại: {counts.get('minority_removed', 0):,}</div>
            </div>
        </div>
        """
    )

    color_domain = [
        "Hợp lệ gốc (Class 0)",
        "Hợp lệ giữ lại (RUS)",
        "Gian lận tổng hợp (Synthetic)",
        "Gian lận gốc (Class 1)",
    ]
    color_range = ["#64748b", "#34d399", "#fbbf24", "#f87171"]
    geo_chart = (
        alt.Chart(geo_df)
        .mark_circle(size=44, opacity=0.80)
        .encode(
            x=alt.X("V14:Q", title="Thành phần PCA V14"),
            y=alt.Y("V12:Q", title="Thành phần PCA V12"),
            color=alt.Color(
                "SampleType:N",
                scale=alt.Scale(domain=color_domain, range=color_range),
                title="Loại mẫu",
            ),
            tooltip=["SampleType", alt.Tooltip("V14:Q", format=".3f"), alt.Tooltip("V12:Q", format=".3f")],
        )
    )
    st.altair_chart(style_altair(geo_chart, height=300), use_container_width=True)


def _render_deep_subtab_geometry_and_ratio(df: pd.DataFrame):
    """Sub-tab 1: Geometry visualization + interactive Sampling Ratio sensitivity."""
    render_chart_header(
        "Không gian mẫu Train trước và sau Resampling (V14 vs V12)",
        "Minh họa điểm hợp lệ gốc, gian lận gốc và gian lận tổng hợp (Synthetic)",
    )
    _render_deep_dive_geometry_fragment(df)

    render_chart_header(
        "Khảo sát độ nhạy tỷ lệ sampling_strategy (0.05 → 1.0)",
        "Lý giải vì sao ép cân bằng 1:1 từ 28 ca gốc làm giảm PR-AUC & Precision",
        margin_top=18,
    )

    r_col1, r_col2 = st.columns([1.3, 1.0], gap="medium")
    with r_col1:
        st.text_input(
            "Mô hình cố định cho khảo sát tỷ lệ:",
            value="Random Forest (scikit-learn)",
            disabled=True,
            key="ratio_study_clf_label",
        )
        ratio_clf = DEFAULT_CLASSIFIER
    with r_col2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        run_ratio_btn = st.button("Chạy khảo sát tỷ lệ (5-Fold CV)", use_container_width=True, key="deep_run_ratio_btn")

    if run_ratio_btn:
        with st.spinner("Đang chạy 5-Fold CV qua các tỷ lệ 0.05, 0.10, 0.25, 0.50, 1.00..."):
            X_full = df.drop(columns=[TARGET_COL])
            y_full = df[TARGET_COL].astype(int)
            run_sampling_ratio_study(X_full=X_full, y_full=y_full, classifier_name=ratio_clf)
            st.rerun()

    if RATIO_STUDY_FILE.exists():
        ratio_df = _read_csv_cached(str(RATIO_STUDY_FILE), _file_mtime(RATIO_STUDY_FILE))
        ratio_metric = st.selectbox(
            "Chỉ số quan sát theo tỷ lệ sampling_strategy:",
            ["pr_auc", "f1_score", "recall", "precision"],
            key="deep_ratio_metric",
            format_func=lambda m: {"pr_auc": "PR-AUC", "f1_score": "F1-Score", "recall": "Recall", "precision": "Precision"}[m],
        )

        line_df = ratio_df[ratio_df["sampling_ratio"].notna()].copy()
        if not line_df.empty:
            ratio_lines = (
                alt.Chart(line_df)
                .mark_line(point=True, strokeWidth=2.2)
                .encode(
                    x=alt.X("sampling_ratio:O", title="Tỷ lệ sampling_strategy (Class 1 / Class 0)"),
                    y=alt.Y(f"{ratio_metric}:Q", title=ratio_metric.upper(), scale=alt.Scale(zero=False)),
                    color=alt.Color("resampler_display:N", title="Phương pháp", scale=alt.Scale(range=FINTECH_PALETTE)),
                    tooltip=[
                        alt.Tooltip("resampler_display:N", title="Phương pháp"),
                        alt.Tooltip("ratio_label:N", title="Tỷ lệ"),
                        alt.Tooltip("pr_auc:Q", format=".4f", title="PR-AUC"),
                        alt.Tooltip("f1_score:Q", format=".4f", title="F1-Score"),
                        alt.Tooltip("recall:Q", format=".4f", title="Recall"),
                        alt.Tooltip("precision:Q", format=".4f", title="Precision"),
                    ],
                )
            )
            layered_ratio = ratio_lines
            base_rows = ratio_df[ratio_df["resampler"] == "none"]
            if not base_rows.empty:
                base_val = float(base_rows.iloc[0][ratio_metric])
                base_line = (
                    alt.Chart(pd.DataFrame({"y": [base_val], "lbl": [f"Baseline ({base_val:.4f})"]}))
                    .mark_rule(strokeDash=[5, 4], color="#94a3b8", strokeWidth=1.5)
                    .encode(y="y:Q")
                )
                layered_ratio = layered_ratio + base_line
            st.altair_chart(style_altair(layered_ratio, height=270), use_container_width=True)

        display_ratio = ratio_df[
            ["resampler_display", "ratio_label", "train_normal_after", "train_fraud_after", "recall", "f1_score", "pr_auc", "precision"]
        ].rename(
            columns={
                "resampler_display": "Phương pháp",
                "ratio_label": "Tỷ lệ",
                "train_normal_after": "Train C0 (Sau)",
                "train_fraud_after": "Train C1 (Sau)",
                "recall": "Recall",
                "f1_score": "F1-score",
                "pr_auc": "PR-AUC",
                "precision": "Precision",
            }
        )
        st.dataframe(
            display_ratio,
            use_container_width=True,
            height=265,
            hide_index=True,
            column_config={
                "Recall": st.column_config.ProgressColumn("Recall", min_value=0.0, max_value=1.0, format="%.4f"),
                "F1-score": st.column_config.ProgressColumn("F1-score", min_value=0.0, max_value=1.0, format="%.4f"),
                "PR-AUC": st.column_config.ProgressColumn("PR-AUC", min_value=0.0, max_value=1.0, format="%.4f"),
                "Precision": st.column_config.ProgressColumn("Precision", min_value=0.0, max_value=1.0, format="%.4f"),
            },
        )
        ratio_fig = FIGURES_DIR / "sampling_ratio_sensitivity.png"
        if ratio_fig.exists():
            with st.expander("Xem biểu đồ tĩnh Khảo sát tỷ lệ (High-DPI Thesis Figure)", expanded=False):
                render_figure_stage(ratio_fig, "Sampling Ratio Sensitivity", "sampling_ratio_sensitivity.png")
    else:
        render_callout("Chưa có dữ liệu khảo sát tỷ lệ", "Nhấn nút <b>Chạy khảo sát tỷ lệ (5-Fold CV)</b> để tạo phân tích.", variant="info")


def _render_deep_subtab_threshold_and_cost():
    """Sub-tab 2: Threshold Tuning + Prior Shift + Cost-Sensitive dark interactive charts."""
    render_chart_header(
        "Tối ưu ngưỡng quyết định (Threshold Tuning) sau Resampling",
        "Đường đứt nét đánh dấu ngưỡng mặc định 0.50 — Resampling dịch chuyển ngưỡng tối ưu",
    )

    if THRESHOLD_STUDY_FILE.exists():
        th_df = _read_csv_cached(str(THRESHOLD_STUDY_FILE), _file_mtime(THRESHOLD_STUDY_FILE))
        default_rule = alt.Chart(pd.DataFrame({"x": [0.50]})).mark_rule(strokeDash=[4, 4], color="#94a3b8", strokeWidth=1.3).encode(x="x:Q")

        th_c1, th_c2 = st.columns(2, gap="large")
        with th_c1:
            f1_th_chart = (
                alt.Chart(th_df)
                .mark_line(point=True, strokeWidth=2)
                .encode(
                    x=alt.X("threshold:Q", title="Ngưỡng quyết định (Threshold)"),
                    y=alt.Y("f1_score:Q", title="F1-Score", scale=alt.Scale(domain=[0, 1.02])),
                    color=alt.Color("method:N", title="Phương pháp", scale=alt.Scale(range=FINTECH_PALETTE)),
                    tooltip=["method", "threshold", alt.Tooltip("f1_score:Q", format=".4f"), alt.Tooltip("recall:Q", format=".4f")],
                )
            )
            st.altair_chart(style_altair(f1_th_chart + default_rule, height=265), use_container_width=True)
        with th_c2:
            rec_th_chart = (
                alt.Chart(th_df)
                .mark_line(point=True, strokeWidth=2)
                .encode(
                    x=alt.X("threshold:Q", title="Ngưỡng quyết định (Threshold)"),
                    y=alt.Y("recall:Q", title="Recall", scale=alt.Scale(domain=[0, 1.02])),
                    color=alt.Color("method:N", title="Phương pháp", scale=alt.Scale(range=FINTECH_PALETTE)),
                    tooltip=["method", "threshold", alt.Tooltip("recall:Q", format=".4f"), alt.Tooltip("precision:Q", format=".4f")],
                )
            )
            st.altair_chart(style_altair(rec_th_chart + default_rule, height=265), use_container_width=True)
    else:
        render_callout("Chưa có dữ liệu Threshold Tuning", "Chạy Benchmark ở tab <b>02 · Thực nghiệm Imbalanced-learn</b> để sinh dữ liệu phân tích ngưỡng.", variant="info")

    render_chart_header(
        "Dịch chuyển Xác suất (Prior Shift) & Chi phí Tài chính (Amount)",
        "Tổng hợp chi phí gian lận bỏ sót + chi phí xác minh cảnh báo giả ($10/FP)",
        margin_top=18,
    )
    metrics_df, _ = get_best_model_summary()
    if metrics_df is not None and {"fraud_amount_missed", "fp_verification_cost", "total_financial_cost", "prior_shift_ratio"}.issubset(metrics_df.columns):
        label_col = "resampler_display" if "resampler_display" in metrics_df.columns else "model"
        cc1, cc2 = st.columns(2, gap="large")
        with cc1:
            cost_melt = metrics_df[[label_col, "fraud_amount_missed", "fp_verification_cost", "total_financial_cost"]].melt(
                id_vars=[label_col, "total_financial_cost"],
                value_vars=["fraud_amount_missed", "fp_verification_cost"],
                var_name="CostType",
                value_name="AmountUSD",
            )
            cost_melt["CostLabel"] = cost_melt["CostType"].map({
                "fraud_amount_missed": "Thiệt hại bỏ sót (FN)",
                "fp_verification_cost": "Chi phí xác minh (FP)",
            })
            cost_chart = (
                alt.Chart(cost_melt)
                .mark_bar(cornerRadius=2, height=19)
                .encode(
                    x=alt.X("sum(AmountUSD):Q", title="Tổng chi phí tài chính ($)"),
                    y=alt.Y(f"{label_col}:N", title="", sort=alt.EncodingSortField(field="total_financial_cost", order="ascending")),
                    color=alt.Color(
                        "CostLabel:N",
                        title="Loại chi phí",
                        scale=alt.Scale(
                            domain=["Thiệt hại bỏ sót (FN)", "Chi phí xác minh (FP)"],
                            range=["#f87171", "#fbbf24"],
                        ),
                    ),
                    tooltip=[
                        alt.Tooltip(f"{label_col}:N", title="Phương pháp"),
                        alt.Tooltip("CostLabel:N", title="Thành phần"),
                        alt.Tooltip("AmountUSD:Q", format="$.2f", title="Chi phí"),
                        alt.Tooltip("total_financial_cost:Q", format="$.2f", title="Tổng chi phí"),
                    ],
                )
            )
            st.altair_chart(style_altair(cost_chart, height=285), use_container_width=True)

        with cc2:
            shift_df = metrics_df[[label_col, "prior_shift_ratio", "mean_pred_prob", "brier_score"]].copy()
            shift_df["_severity"] = np.where(
                shift_df["prior_shift_ratio"] >= 5.0,
                "Dịch chuyển mạnh (>= 5x)",
                np.where(shift_df["prior_shift_ratio"] >= 1.5, "Dịch chuyển vừa", "Ổn định (~1x)"),
            )
            shift_bars = (
                alt.Chart(shift_df)
                .mark_bar(cornerRadius=3, height=19)
                .encode(
                    x=alt.X("prior_shift_ratio:Q", title="Hệ số dịch chuyển Prior Shift (symlog)", scale=alt.Scale(type="symlog")),
                    y=alt.Y(f"{label_col}:N", title="", sort="-x"),
                    color=alt.Color(
                        "_severity:N",
                        title="Mức độ lệch",
                        scale=alt.Scale(
                            domain=["Dịch chuyển mạnh (>= 5x)", "Dịch chuyển vừa", "Ổn định (~1x)"],
                            range=["#f87171", "#fbbf24", "#34d399"],
                        ),
                    ),
                    tooltip=[
                        alt.Tooltip(f"{label_col}:N", title="Phương pháp"),
                        alt.Tooltip("prior_shift_ratio:Q", format=".2f", title="Prior Shift (x)"),
                        alt.Tooltip("mean_pred_prob:Q", format=".5f", title="Mean P(Fraud)"),
                        alt.Tooltip("brier_score:Q", format=".5f", title="Brier Score"),
                    ],
                )
            )
            shift_rule = alt.Chart(pd.DataFrame({"x": [1.0]})).mark_rule(strokeDash=[4, 4], color="#94a3b8").encode(x="x:Q")
            st.altair_chart(style_altair(shift_bars + shift_rule, height=285), use_container_width=True)

    cal_fig = FIGURES_DIR / "calibration_prior_shift.png"
    cost_fig = FIGURES_DIR / "cost_sensitive_comparison.png"
    if cal_fig.exists() or cost_fig.exists():
        with st.expander("Xem biểu đồ tĩnh Calibration & Cost-Sensitive (High-DPI Thesis Figures)", expanded=False):
            fc1, fc2 = st.columns(2, gap="large")
            with fc1:
                if cal_fig.exists():
                    render_figure_stage(cal_fig, "Calibration & Prior Shift", "calibration_prior_shift.png")
            with fc2:
                if cost_fig.exists():
                    render_figure_stage(cost_fig, "Cost-Sensitive Comparison", "cost_sensitive_comparison.png")


def _render_deep_subtab_k_and_features(df: pd.DataFrame):
    """Sub-tab 3: k_neighbors sensitivity + Feature Importance heatmap & Spearman rho."""
    render_chart_header(
        "Khảo sát tham số k_neighbors (3, 5, 7) trên tập cực ít mẫu",
        "Kiểm tra độ nhạy của SMOTE, Borderline-SMOTE và ADASYN khi mỗi fold chỉ có ~28 ca Fraud gốc",
    )
    if st.button("Chạy khảo sát k_neighbors (3, 5, 7)", key="deep_run_k_btn"):
        with st.spinner("Đang chạy 5-Fold CV qua k_neighbors = 3, 5, 7..."):
            X_full = df.drop(columns=[TARGET_COL])
            y_full = df[TARGET_COL].astype(int)
            run_k_neighbors_study(X_full=X_full, y_full=y_full, classifier_name=DEFAULT_CLASSIFIER)
            st.rerun()

    if K_NEIGHBORS_STUDY_FILE.exists():
        k_df = _read_csv_cached(str(K_NEIGHBORS_STUDY_FILE), _file_mtime(K_NEIGHBORS_STUDY_FILE))
        k_metric = st.selectbox(
            "Chỉ số khảo sát k_neighbors:",
            ["pr_auc", "f1_score", "recall", "precision"],
            key="deep_k_metric",
            format_func=lambda m: {"pr_auc": "PR-AUC", "f1_score": "F1-Score", "recall": "Recall", "precision": "Precision"}[m],
        )
        k_chart = (
            alt.Chart(k_df)
            .mark_line(point=alt.OverlayMarkDef(size=75), strokeWidth=2.3)
            .encode(
                x=alt.X("k_neighbors:O", title="Tham số k_neighbors"),
                y=alt.Y(f"{k_metric}:Q", title=k_metric.upper(), scale=alt.Scale(zero=False)),
                color=alt.Color("resampler_display:N", title="Phương pháp", scale=alt.Scale(range=FINTECH_PALETTE)),
                tooltip=[
                    alt.Tooltip("resampler_display:N", title="Phương pháp"),
                    alt.Tooltip("k_neighbors:O", title="k_neighbors"),
                    alt.Tooltip("pr_auc:Q", format=".4f", title="PR-AUC"),
                    alt.Tooltip("f1_score:Q", format=".4f", title="F1-Score"),
                    alt.Tooltip("recall:Q", format=".4f", title="Recall"),
                ],
            )
        )
        st.altair_chart(style_altair(k_chart, height=245), use_container_width=True)

        k_clean = k_df[["resampler_display", "k_neighbors", "sampling_strategy", "recall", "f1_score", "pr_auc", "precision"]].rename(
            columns={
                "resampler_display": "Phương pháp",
                "k_neighbors": "k",
                "sampling_strategy": "Tỷ lệ",
                "recall": "Recall",
                "f1_score": "F1-score",
                "pr_auc": "PR-AUC",
                "precision": "Precision",
            }
        )
        st.dataframe(k_clean, use_container_width=True, height=225, hide_index=True)

        k_fig = FIGURES_DIR / "k_neighbors_sensitivity.png"
        if k_fig.exists():
            with st.expander("Xem biểu đồ tĩnh k_neighbors (High-DPI Thesis Figure)", expanded=False):
                render_figure_stage(k_fig, "k_neighbors Sensitivity", "k_neighbors_sensitivity.png")
    else:
        render_callout("Chưa có dữ liệu khảo sát k_neighbors", "Nhấn nút ở trên hoặc chạy <code>python main.py --k-study</code>.", variant="info")

    render_chart_header(
        "Ảnh hưởng của Resampling lên Độ quan trọng Đặc trưng (Feature Importance)",
        "Tương quan hạng Spearman ρ so với Baseline & Heatmap Top-10 đặc trưng",
        margin_top=18,
    )
    if FEATURE_IMPORTANCE_FILE.exists():
        fi_df = _read_csv_cached(str(FEATURE_IMPORTANCE_FILE), _file_mtime(FEATURE_IMPORTANCE_FILE))
        rho_summary = fi_df[["resampler_display", "spearman_vs_baseline"]].drop_duplicates()

        # Render Spearman rho stability strip
        rho_items_html = []
        for _, r_row in rho_summary.iterrows():
            rho_val = float(r_row["spearman_vs_baseline"])
            val_color = "var(--color-legit)" if rho_val >= 0.85 else ("var(--p-accent)" if rho_val >= 0.80 else "var(--color-warn)")
            rho_items_html.append(
                f'<div class="kpi-item">'
                f'<div class="kpi-label">{r_row["resampler_display"]}</div>'
                f'<div class="kpi-value" style="font-size: 19px; color: {val_color};">ρ = {rho_val:.4f}</div>'
                f'<div class="kpi-sub">Spearman vs Baseline</div>'
                f'</div>'
            )
        n_cols_rho = max(len(rho_items_html), 1)
        render_html(
            f'<div class="kpi-strip" style="grid-template-columns: repeat({n_cols_rho}, 1fr);">{"".join(rho_items_html)}</div>'
        )

        # Top-10 features by Baseline importance
        base_fi = fi_df[fi_df["resampler"] == "none"].sort_values("importance", ascending=False)
        top_feats = base_fi["feature"].head(10).tolist() if not base_fi.empty else fi_df["feature"].unique()[:10].tolist()
        heat_df = fi_df[fi_df["feature"].isin(top_feats)].copy()
        heat_df["imp_txt"] = heat_df["importance"].map(lambda v: f"{v:.3f}")

        heat_rect = (
            alt.Chart(heat_df)
            .mark_rect(cornerRadius=2)
            .encode(
                x=alt.X("resampler_display:N", title="Phương pháp Resampling"),
                y=alt.Y("feature:N", title="Đặc trưng PCA", sort=top_feats),
                color=alt.Color("importance:Q", title="Importance", scale=alt.Scale(scheme="tealblues")),
                tooltip=[
                    alt.Tooltip("feature:N", title="Đặc trưng"),
                    alt.Tooltip("resampler_display:N", title="Phương pháp"),
                    alt.Tooltip("importance:Q", format=".4f", title="Importance"),
                    alt.Tooltip("rank:Q", title="Hạng"),
                ],
            )
        )
        heat_txt = (
            alt.Chart(heat_df)
            .mark_text(font="JetBrains Mono, monospace", fontSize=10.5)
            .encode(
                x="resampler_display:N",
                y=alt.Y("feature:N", sort=top_feats),
                text="imp_txt:N",
                color=alt.condition(alt.datum.importance > 0.11, alt.value("#080b12"), alt.value("#eef2f7")),
            )
        )
        st.altair_chart(style_altair(heat_rect + heat_txt, height=320), use_container_width=True)

        fi_fig = FIGURES_DIR / "feature_importance_comparison.png"
        if fi_fig.exists():
            with st.expander("Xem biểu đồ tĩnh Feature Importance (High-DPI Thesis Figure)", expanded=False):
                render_figure_stage(fi_fig, "Feature Importance Comparison", "feature_importance_comparison.png")
    else:
        render_callout("Chưa có dữ liệu Feature Importance", "Chạy Benchmark (<code>--run-all</code>) để sinh phân tích độ quan trọng đặc trưng.", variant="info")


def _render_deep_subtab_fn_errors():
    """Sub-tab 4: False Negative Error Analysis with interactive scatter + KPI strip."""
    render_chart_header(
        "Phân tích Lỗi các ca Gian lận bị bỏ sót (FN Error Analysis)",
        "Đường chéo y = x phân định vùng gần Class 0 (Overlap) vs vùng gần cụm Fraud",
    )
    if not FN_ERROR_ANALYSIS_FILE.exists():
        render_callout("Chưa có dữ liệu phân tích FN", "Chạy Benchmark ở chế độ CV để tạo phân tích chi tiết các ca False Negative.", variant="info")
        return

    fn_df = _read_csv_cached(str(FN_ERROR_ANALYSIS_FILE), _file_mtime(FN_ERROR_ANALYSIS_FILE))
    n_cases = len(fn_df)
    n_hard_overlap = int((fn_df["missed_count"] >= 8).sum()) if "missed_count" in fn_df.columns else 0
    diag_series = fn_df["error_diagnosis"].astype(str) if "error_diagnosis" in fn_df.columns else pd.Series(dtype=str)
    n_borderline = int(diag_series.str.contains("Borderline|Vùng biên", case=False, regex=True).sum())
    n_outlier = int(diag_series.str.contains("Outlier", case=False, regex=True).sum())

    render_html(
        f"""
        <div class="kpi-strip" style="grid-template-columns: repeat(4, 1fr);">
            <div class="kpi-item">
                <div class="kpi-label">{ICON_DATABASE}<span>Tổng ca Fraud phân tích</span></div>
                <div class="kpi-value">{n_cases}</div>
                <div class="kpi-sub">Toàn bộ ca Fraud trong tập mẫu</div>
            </div>
            <div class="kpi-item kpi-item--alert">
                <div class="kpi-label">{ICON_ALERT}<span>Hard Overlap (Bỏ sót ≥ 8/9)</span></div>
                <div class="kpi-value" style="color: var(--color-fraud);">{n_hard_overlap}</div>
                <div class="kpi-sub">Lẫn sâu vào cụm Class 0</div>
            </div>
            <div class="kpi-item">
                <div class="kpi-label">{ICON_ACTIVITY}<span>Vùng biên (Borderline)</span></div>
                <div class="kpi-value" style="color: var(--color-warn);">{n_borderline}</div>
                <div class="kpi-sub">Nằm sát ranh giới hai lớp</div>
            </div>
            <div class="kpi-item">
                <div class="kpi-label">{ICON_TARGET}<span>Outlier / Cô lập</span></div>
                <div class="kpi-value" style="color: var(--p-accent);">{n_outlier}</div>
                <div class="kpi-sub">Xa cả cụm Fraud lẫn Normal</div>
            </div>
        </div>
        """
    )

    if {"nearest_normal_dist", "nearest_fraud_dist", "error_diagnosis", "missed_count"}.issubset(fn_df.columns):
        plot_fn = fn_df.copy()
        plot_fn["_size"] = plot_fn["missed_count"] + 1
        max_d = float(max(plot_fn["nearest_normal_dist"].max(), plot_fn["nearest_fraud_dist"].max(), 10.0))
        min_d = float(max(min(plot_fn["nearest_normal_dist"].min(), plot_fn["nearest_fraud_dist"].min(), 0.5), 0.2))
        diag_line = (
            alt.Chart(pd.DataFrame({"x": [min_d, max_d], "y": [min_d, max_d]}))
            .mark_line(strokeDash=[5, 4], color="#94a3b8", strokeWidth=1.4)
            .encode(x="x:Q", y="y:Q")
        )
        fn_scatter = (
            alt.Chart(plot_fn)
            .mark_circle(opacity=0.88, stroke="#080b12", strokeWidth=1)
            .encode(
                x=alt.X("nearest_normal_dist:Q", title="Khoảng cách tới Normal gần nhất (symlog)", scale=alt.Scale(type="symlog")),
                y=alt.Y("nearest_fraud_dist:Q", title="Khoảng cách tới Fraud gần nhất (symlog)", scale=alt.Scale(type="symlog")),
                color=alt.Color("error_diagnosis:N", title="Chẩn đoán lỗi", scale=alt.Scale(range=FINTECH_PALETTE)),
                size=alt.Size("_size:Q", title="Số PP bỏ sót", scale=alt.Scale(range=[55, 340]), legend=None),
                tooltip=[
                    alt.Tooltip("tx_index:Q", title="Index"),
                    alt.Tooltip("Amount:Q", format="$.2f", title="Amount"),
                    alt.Tooltip("mean_fraud_prob:Q", format=".4f", title="Mean P(Fraud)"),
                    alt.Tooltip("missed_count:Q", title="Số PP bỏ sót"),
                    alt.Tooltip("error_diagnosis:N", title="Chẩn đoán"),
                ],
            )
        )
        st.altair_chart(style_altair(diag_line + fn_scatter, height=310), use_container_width=True)

    st.dataframe(
        fn_df,
        use_container_width=True,
        height=280,
        hide_index=True,
        column_config={
            "Amount": st.column_config.NumberColumn("Amount ($)", format="$%.2f"),
            "mean_fraud_prob": st.column_config.ProgressColumn("Mean P(Fraud)", min_value=0.0, max_value=1.0, format="%.4f"),
            "missed_count": st.column_config.NumberColumn("Bỏ sót", format="%d"),
        },
    )

    fn_fig = FIGURES_DIR / "fn_error_analysis.png"
    if fn_fig.exists():
        with st.expander("Xem biểu đồ tĩnh Phân tích lỗi FN (High-DPI Thesis Figure)", expanded=False):
            render_figure_stage(fn_fig, "False Negative Error Analysis", "fn_error_analysis.png")


def render_deep_dive_tab(df: pd.DataFrame):
    """Deep-dive tab organized into 4 clean underline sub-tabs with dark interactive Altair charts."""
    render_section_meta(
        "03 · PHÂN TÍCH CHUYÊN SÂU XỬ LÝ MẤT CÂN BẰNG",
        "Cơ chế Resampling, Độ nhạy Tỷ lệ & Phân tích Lỗi chuyên sâu",
        "Quan sát trực tiếp cách Imbalanced-learn biến đổi không gian mẫu Train, ảnh hưởng tỷ lệ, chi phí tài chính, k_neighbors và nguyên nhân bỏ sót FN.",
    )

    sub_t1, sub_t2, sub_t3, sub_t4 = st.tabs([
        "Không gian mẫu & Tỷ lệ",
        "Ngưỡng & Chi phí tài chính",
        "k_neighbors & Đặc trưng",
        "Phân tích lỗi bỏ sót (FN)",
    ])

    with sub_t1:
        _render_deep_subtab_geometry_and_ratio(df)
    with sub_t2:
        _render_deep_subtab_threshold_and_cost()
    with sub_t3:
        _render_deep_subtab_k_and_features(df)
    with sub_t4:
        _render_deep_subtab_fn_errors()


def _apply_inference_preset(row_dict: dict, amount_override: float | None = None, time_override: float | None = None):
    """Persist preset transaction values into session_state so inputs remain reactive."""
    st.session_state["inf_amount"] = float(amount_override if amount_override is not None else row_dict.get("Amount", 42.50))
    st.session_state["inf_time"] = float(time_override if time_override is not None else row_dict.get("Time", 35400.0))
    for col_name in PCA_COLS:
        st.session_state[f"inf_{col_name}"] = float(row_dict.get(col_name, 0.0))


def _reset_threshold_state(key: str, value: float):
    """Callback to reset a slider threshold in session_state without extra rerun."""
    st.session_state[key] = float(value)


@st.cache_data
def _get_inference_presets(df: pd.DataFrame) -> dict:
    """Cache sample preset transaction rows extracted from the dataset."""
    fraud_samples = df[df[TARGET_COL] == 1]
    normal_samples = df[df[TARGET_COL] == 0]
    default_row = normal_samples.iloc[0].to_dict() if len(normal_samples) > 0 else df.iloc[0].to_dict()
    night_row = fraud_samples.iloc[0].to_dict() if len(fraud_samples) > 0 else df.iloc[0].to_dict()
    small_idx = min(1, max(len(fraud_samples) - 1, 0))
    small_row = fraud_samples.iloc[small_idx].to_dict() if len(fraud_samples) > 0 else df.iloc[0].to_dict()
    return {
        "default": default_row,
        "legit": default_row,
        "night": night_row,
        "small": small_row,
    }


@st.fragment
def _render_live_inference_fragment(df: pd.DataFrame, preprocessor, model, rec_th: float):
    """Render live single-transaction inference inputs and verdict inside a fragment."""
    presets = _get_inference_presets(df)

    if "inf_amount" not in st.session_state:
        _apply_inference_preset(presets["default"])

    left_col, right_col = st.columns([1.1, 1.0], gap="large")

    with left_col:
        render_chart_header("Tham số giao dịch đầu vào", "Kịch bản mẫu & thông số")

        p_col1, p_col2, p_col3 = st.columns(3)
        with p_col1:
            st.button(
                "Nạp mẫu hợp lệ ($42.50)",
                use_container_width=True,
                key="inf_preset_legit",
                on_click=_apply_inference_preset,
                args=(presets["legit"], 42.50, 35400.0),
            )
        with p_col2:
            st.button(
                "Nạp tấn công đêm ($750)",
                use_container_width=True,
                key="inf_preset_night",
                on_click=_apply_inference_preset,
                args=(presets["night"], 750.00, 14200.0),
            )
        with p_col3:
            st.button(
                "Nạp thử thẻ nhỏ ($2.99)",
                use_container_width=True,
                key="inf_preset_small",
                on_click=_apply_inference_preset,
                args=(presets["small"], 2.99, 42100.0),
            )

        c_amt, c_time = st.columns(2)
        with c_amt:
            tx_amount = st.number_input("Giá trị giao dịch ($)", key="inf_amount", step=5.0, format="%.2f")
        with c_time:
            tx_time = st.number_input("Mốc thời gian (giây)", key="inf_time", step=100.0, format="%.1f")

        if "inf_threshold_slider" not in st.session_state:
            st.session_state["inf_threshold_slider"] = rec_th

        th_col1, th_col2 = st.columns([2.1, 1.0], gap="small")
        with th_col1:
            threshold = st.slider(
                "Ngưỡng kích hoạt cảnh báo",
                min_value=0.10,
                max_value=0.90,
                step=0.01,
                key="inf_threshold_slider",
                help=f"Mặc định nạp ngưỡng tối ưu Nested CV ({rec_th:.2f}). Xác suất vượt ngưỡng này sẽ chặn giao dịch.",
            )
        with th_col2:
            st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)
            st.button(
                f"Ngưỡng tối ưu ({rec_th:.2f})",
                use_container_width=True,
                key="inf_reset_opt_th",
                on_click=_reset_threshold_state,
                args=("inf_threshold_slider", rec_th),
            )

        render_chart_header("Tín hiệu ẩn trọng yếu (PCA)", "Các thành phần nhạy cảm nhất", margin_top=8)

        pca_inputs = {}
        s1, s2, s3, s4 = st.columns(4)
        for col_widget, col_name in zip([s1, s2, s3, s4], ["V14", "V12", "V10", "V17"]):
            with col_widget:
                pca_inputs[col_name] = st.number_input(col_name, key=f"inf_{col_name}", format="%.3f")

        with st.expander("Các thành phần phụ (V1–V28)", expanded=False):
            sec_cols = st.columns(4)
            sec_idx = 0
            for col_name in PCA_COLS:
                if col_name not in pca_inputs:
                    with sec_cols[sec_idx % 4]:
                        pca_inputs[col_name] = st.number_input(
                            col_name,
                            format="%.3f",
                            key=f"inf_{col_name}",
                        )
                    sec_idx += 1

        st.button("Đánh giá lại giao dịch", type="primary", use_container_width=True, key="inf_re_eval_btn")

    with right_col:
        render_chart_header("Kết quả thẩm định rủi ro", "Phản hồi từ mô hình đang nạp")

        record = {"Time": tx_time}
        record.update(pca_inputs)
        record["Amount"] = tx_amount
        tx_df = pd.DataFrame([record])

        t0 = time.perf_counter()
        tx_scaled = preprocessor.transform(tx_df)
        prob = float(model.predict_proba(tx_scaled)[:, 1][0])
        latency_ms = (time.perf_counter() - t0) * 1000.0

        is_fraud = prob >= threshold
        prob_pct = min(max(prob * 100.0, 0.0), 100.0)
        threshold_pct = threshold * 100.0

        if is_fraud:
            status_badge = '<span class="badge-status badge-fraud"><span class="status-dot" style="background-color:#f87171;"></span>CHẶN GIAO DỊCH (GIAN LẬN)</span>'
            status_text_color = "var(--color-fraud)"
            bar_color = "#f87171"
            directive = "Phát hiện độ lệch nghiêm trọng tại các thành phần PCA đặc trưng. Khuyến nghị chặn tức thời và yêu cầu xác thực sinh trắc học."
        elif prob >= max(0.25, threshold * 0.6):
            status_badge = '<span class="badge-status badge-warn"><span class="status-dot" style="background-color:#fbbf24;"></span>XEM XÉT (NGHI NGỜ)</span>'
            status_text_color = "var(--color-warn)"
            bar_color = "#fbbf24"
            directive = "Xác suất tiệm cận ngưỡng cảnh báo. Khuyến nghị kích hoạt bước xác thực bổ sung 3D-Secure 2.0 (OTP)."
        else:
            status_badge = '<span class="badge-status badge-legit"><span class="status-dot" style="background-color:#34d399;"></span>PHÊ DUYỆT (HỢP LỆ)</span>'
            status_text_color = "var(--color-legit)"
            bar_color = "#34d399"
            directive = "Giao dịch nằm trong vùng phân bố thông thường. Cho phép thông qua tự động."

        render_html(
            f"""
            <div class="verdict-panel" style="border-top: 3px solid {bar_color};">
                <div class="verdict-header">
                    {status_badge}
                    <span class="mono-num" style="font-size:12px; color:var(--p-muted);">Độ trễ: {latency_ms:.2f} ms</span>
                </div>
                <div class="verdict-prob-label">Xác suất gian lận ước tính</div>
                <div class="verdict-prob-value" style="color: {status_text_color};">{prob_pct:.2f}%</div>
                <div class="risk-meter-wrap" title="Xác suất {prob_pct:.2f}% so với ngưỡng {threshold_pct:.0f}%">
                    <div class="risk-meter-fill" style="width: {prob_pct:.2f}%; background-color: {bar_color};"></div>
                    <div class="risk-meter-threshold" style="left: {threshold_pct:.1f}%;"></div>
                </div>
                <div class="risk-meter-legend">
                    <span>0%</span>
                    <span>Ngưỡng chặn: {threshold_pct:.0f}%</span>
                    <span>100%</span>
                </div>
                <table class="kv-table" style="margin-bottom: 6px;">
                    <tr><td class="kv-key">Ngưỡng quyết định</td><td class="kv-val">{threshold:.2f}</td></tr>
                    <tr><td class="kv-key">Giá trị giao dịch</td><td class="kv-val">${tx_amount:,.2f}</td></tr>
                    <tr><td class="kv-key">Tín hiệu V14 / V12</td><td class="kv-val">{pca_inputs['V14']:.3f} / {pca_inputs['V12']:.3f}</td></tr>
                </table>
                <div class="verdict-directive">{directive}</div>
            </div>
            """
        )

        drivers_df = _compute_local_risk_drivers(df, preprocessor, model, tx_scaled)
        if not drivers_df.empty:
            render_chart_header(
                "Giải thích tín hiệu rủi ro cục bộ (Local Risk Drivers)",
                "Top-8 đặc trưng đóng góp (|Z-score vs Class 0| × Importance)",
                margin_top=14,
            )
            drivers_plot = drivers_df.copy()
            drivers_plot["_pct_lbl"] = drivers_plot["ContributionPct"].map(lambda v: f"{v:.1f}%")
            max_contrib = float(drivers_plot["ContributionPct"].max()) if not drivers_plot.empty else 50.0
            driver_bars = (
                alt.Chart(drivers_plot)
                .mark_bar(cornerRadius=3, height=16)
                .encode(
                    x=alt.X("ContributionPct:Q", title="Tỷ trọng đóng góp (%)", scale=alt.Scale(domain=[0, max(max_contrib * 1.18, 10.0)])),
                    y=alt.Y("Feature:N", title="", sort="-x"),
                    color=alt.Color(
                        "Direction:N",
                        scale=alt.Scale(
                            domain=["Đẩy tăng rủi ro", "Gần mức bình thường"],
                            range=["#f87171", "#5ab9fc"],
                        ),
                        legend=None,
                    ),
                    tooltip=[
                        "Feature",
                        alt.Tooltip("ContributionPct:Q", format=".2f", title="Đóng góp (%)"),
                        alt.Tooltip("ZScore:Q", format=".2f", title="Độ lệch Z"),
                        alt.Tooltip("Importance:Q", format=".4f", title="Importance"),
                    ],
                )
            )
            driver_txt = (
                alt.Chart(drivers_plot)
                .mark_text(align="left", dx=5, color="#eef2f7", font="JetBrains Mono, monospace", fontSize=11)
                .encode(
                    x="ContributionPct:Q",
                    y=alt.Y("Feature:N", sort="-x"),
                    text="_pct_lbl:N",
                )
            )
            st.altair_chart(style_altair(driver_bars + driver_txt, height=230), use_container_width=True)


def render_inference_tab(df: pd.DataFrame):
    """Live inference tab with persistent session_state presets and real latency measurement."""
    render_section_meta(
        "04A · GIÁM SÁT TRỰC TIẾP (LIVE INFERENCE)",
        "Chấm điểm rủi ro giao dịch theo thời gian thực",
        "Nạp nhanh kịch bản mẫu hoặc hiệu chỉnh vector PCA để quan sát phản hồi xác suất và ngưỡng ra quyết định.",
    )

    preprocessor, model = load_artifacts()

    if preprocessor is None or model is None:
        render_callout("Chưa tìm thấy pipeline đã huấn luyện", "Hệ thống đang khởi tạo nhanh baseline...", variant="warn", icon_svg=ICON_ALERT)
        with st.spinner("Đang chuẩn bị mô hình..."):
            X_train, X_test, y_train, y_test, prep = prepare_train_test_split(df)
            prep.save()
            run_benchmark(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                resamplers=["none", "smote"],
                classifiers=[DEFAULT_CLASSIFIER],
            )
            st.cache_resource.clear()
            st.rerun()

    rec_th = get_recommended_threshold()
    _render_live_inference_fragment(df, preprocessor, model, rec_th)


@st.cache_data
def _score_batch_csv(
    csv_bytes: bytes,
    _preprocessor,
    _model,
    model_mtime: float,
) -> tuple[pd.DataFrame | None, np.ndarray | None, str | None]:
    """Parse uploaded/sample CSV bytes and compute fraud probabilities once per file+model."""
    from io import BytesIO

    try:
        batch_df = pd.read_csv(BytesIO(csv_bytes))
    except Exception as exc:
        return None, None, f"Lỗi đọc tệp CSV: {exc}"

    missing_cols = [c for c in ["Time", "Amount"] + PCA_COLS if c not in batch_df.columns]
    if missing_cols:
        return None, None, f"Tệp CSV thiếu các trường bắt buộc: {missing_cols[:4]}"

    feature_cols = [c for c in batch_df.columns if c != TARGET_COL]
    tx_scaled = _preprocessor.transform(batch_df[feature_cols])
    probs = _model.predict_proba(tx_scaled)[:, 1]
    return batch_df, probs, None


@st.cache_data
def _score_fallback_sample_df(
    _df: pd.DataFrame,
    _preprocessor,
    _model,
    model_mtime: float,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Fallback batch scoring when SAMPLE_DATA_FILE does not exist."""
    batch_df = _df.head(30).copy()
    feature_cols = [c for c in batch_df.columns if c != TARGET_COL]
    tx_scaled = _preprocessor.transform(batch_df[feature_cols])
    probs = _model.predict_proba(tx_scaled)[:, 1]
    return batch_df, probs


@st.fragment
def _render_batch_scanner_fragment(df: pd.DataFrame, preprocessor, model, rec_batch_th: float):
    """Render batch upload, cached scoring, risk histogram, threshold slicing, and CSV export."""
    b1, b2 = st.columns([2.4, 1.0], gap="medium")
    with b1:
        uploaded_file = st.file_uploader(
            "Tải tệp CSV giao dịch:",
            type=["csv"],
            label_visibility="collapsed",
            key="batch_csv_uploader",
        )
    with b2:
        use_sample = st.button("Nạp tệp giao dịch mẫu", use_container_width=True, key="batch_use_sample_btn")
        if "batch_threshold_slider" not in st.session_state:
            st.session_state["batch_threshold_slider"] = rec_batch_th
        batch_threshold = st.slider("Ngưỡng phân loại lô", 0.10, 0.90, step=0.01, key="batch_threshold_slider")

    if use_sample:
        st.session_state["batch_use_sample"] = True
    if uploaded_file is not None:
        st.session_state["batch_use_sample"] = False

    model_mtime = _file_mtime(BEST_MODEL_FILE)
    batch_df = None
    probs = None

    if uploaded_file is not None:
        batch_df, probs, err_msg = _score_batch_csv(
            uploaded_file.getvalue(), preprocessor, model, model_mtime
        )
        if err_msg:
            st.error(err_msg)
            return
    elif st.session_state.get("batch_use_sample", False):
        if SAMPLE_DATA_FILE.exists():
            sample_bytes = SAMPLE_DATA_FILE.read_bytes()
            batch_df, probs, err_msg = _score_batch_csv(
                sample_bytes, preprocessor, model, model_mtime
            )
            if err_msg:
                st.error(err_msg)
                return
        else:
            batch_df, probs = _score_fallback_sample_df(df, preprocessor, model, model_mtime)

    if batch_df is not None and probs is not None:
        preds = (probs >= batch_threshold).astype(int)

        results_df = batch_df.copy()
        results_df["Probability"] = np.round(probs, 4)
        results_df["Risk (%)"] = np.round(probs * 100.0, 2)
        results_df["Status"] = np.where(preds == 1, "Gian lận", "Hợp lệ")

        n_flagged = int(preds.sum())
        total_vol = results_df["Amount"].sum()
        risk_vol = results_df.loc[preds == 1, "Amount"].sum()

        render_html(
            f"""
            <div class="kpi-strip" style="grid-template-columns: repeat(4, 1fr); margin-top: 14px;">
                <div class="kpi-item">
                    <div class="kpi-label">{ICON_DATABASE}<span>Tổng giao dịch quét</span></div>
                    <div class="kpi-value">{len(batch_df):,}</div>
                    <div class="kpi-sub">Ngưỡng: {batch_threshold:.2f}</div>
                </div>
                <div class="kpi-item kpi-item--alert">
                    <div class="kpi-label">{ICON_ALERT}<span>Giao dịch bị gắn cờ</span></div>
                    <div class="kpi-value" style="color: var(--color-fraud);">{n_flagged:,}</div>
                    <div class="kpi-sub">{n_flagged/max(len(batch_df), 1)*100:.2f}% tổng lô</div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-label">{ICON_SHIELD}<span>Giá trị rủi ro chặn được</span></div>
                    <div class="kpi-value" style="color: var(--color-warn);">${risk_vol:,.2f}</div>
                    <div class="kpi-sub">Tổng tiền gắn cờ</div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-label">{ICON_ACTIVITY}<span>Tổng giá trị lô</span></div>
                    <div class="kpi-value">${total_vol:,.2f}</div>
                    <div class="kpi-sub">Quy mô giao dịch</div>
                </div>
            </div>
            """
        )

        # Interactive Batch Risk Probability Histogram
        render_chart_header(
            "Phân bố xác suất rủi ro toàn lô (%)",
            f"Đường đứt nét tại ngưỡng cắt {batch_threshold * 100:.0f}%",
        )
        hist_df = pd.DataFrame({
            "RiskPct": probs * 100.0,
            "Segment": np.where(preds == 1, "Bị gắn cờ (Gian lận)", "Hợp lệ"),
        })
        hist_bars = (
            alt.Chart(hist_df)
            .mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2, opacity=0.88)
            .encode(
                x=alt.X("RiskPct:Q", bin=alt.Bin(step=5, extent=[0, 100]), title="Xác suất rủi ro (%)"),
                y=alt.Y("count():Q", title="Số giao dịch"),
                color=alt.Color(
                    "Segment:N",
                    title="Phân loại",
                    scale=alt.Scale(domain=["Hợp lệ", "Bị gắn cờ (Gian lận)"], range=["#5ab9fc", "#f87171"]),
                ),
                tooltip=[alt.Tooltip("count():Q", title="Số giao dịch"), "Segment"],
            )
        )
        th_rule = (
            alt.Chart(pd.DataFrame({"x": [batch_threshold * 100.0]}))
            .mark_rule(strokeDash=[5, 4], color="#eef2f7", strokeWidth=1.6)
            .encode(x="x:Q")
        )
        st.altair_chart(style_altair(hist_bars + th_rule, height=195), use_container_width=True)

        render_chart_header("Danh sách kết quả kiểm toán", "Lọc theo phân loại rủi ro", margin_top=10)

        filter_status = st.radio(
            "Phân loại:",
            ["Tất cả bản ghi", "Chỉ ca gian lận", "Chỉ giao dịch hợp lệ"],
            horizontal=True,
            label_visibility="collapsed",
            key="batch_filter_status",
        )

        if filter_status == "Chỉ ca gian lận":
            filtered_df = results_df[results_df["Status"] == "Gian lận"]
        elif filter_status == "Chỉ giao dịch hợp lệ":
            filtered_df = results_df[results_df["Status"] == "Hợp lệ"]
        else:
            filtered_df = results_df

        st.dataframe(
            filtered_df,
            use_container_width=True,
            height=275,
            hide_index=True,
            column_config={
                "Amount": st.column_config.NumberColumn("Amount ($)", format="$%.2f"),
                "Probability": st.column_config.NumberColumn("Probability", format="%.4f"),
                "Risk (%)": st.column_config.ProgressColumn("Risk (%)", min_value=0.0, max_value=100.0, format="%.1f%%"),
            },
        )

        csv_bytes = results_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Xuất báo cáo kiểm toán CSV",
            data=csv_bytes,
            file_name="audit_report.csv",
            mime="text/csv",
            key="batch_export_csv_btn",
        )


def render_batch_tab(df: pd.DataFrame):
    """Batch audit scanner with drop zone, threshold selector, and CSV export."""
    render_section_meta(
        "04B · KIỂM TOÁN THEO LÔ (BATCH AUDIT)",
        "Quét rủi ro hàng loạt từ tệp giao dịch CSV",
        "Tải lên danh sách giao dịch để tính xác suất gian lận đồng loạt, lọc các ca vượt ngưỡng và xuất báo cáo kiểm toán.",
    )

    preprocessor, model = load_artifacts()
    if preprocessor is None or model is None:
        render_callout("Chưa có pipeline", "Vui lòng hoàn tất huấn luyện mô hình trước khi quét theo lô.", variant="warn", icon_svg=ICON_ALERT)
        return

    rec_batch_th = get_recommended_threshold()
    _render_batch_scanner_fragment(df, preprocessor, model, rec_batch_th)


def render_inference_combined_tab(df: pd.DataFrame):
    """Combined tab for testing the imbalance-handled champion model on single/batch records."""
    mode = st.radio(
        "Chế độ kiểm thử mô hình sau xử lý mất cân bằng:",
        ["Chấm điểm giao dịch đơn lẻ (Live)", "Quét lô giao dịch CSV (Batch Audit)"],
        horizontal=True,
        label_visibility="collapsed",
        key="inf_submode",
    )
    if mode == "Chấm điểm giao dịch đơn lẻ (Live)":
        render_inference_tab(df)
    else:
        render_batch_tab(df)


def main():
    """Application Entry Point."""
    try:
        df = get_dataset()
    except Exception as e:
        st.error(f"Lỗi nạp dữ liệu: {e}")
        return

    preprocessor, model = load_artifacts()
    model_ready = preprocessor is not None and model is not None
    _, best_row = get_best_model_summary()

    n_total = len(df)
    fraud_pct = (int(df[TARGET_COL].sum()) / max(n_total, 1)) * 100.0

    render_header(model_ready=model_ready, best_row=best_row, n_total=n_total, fraud_pct=fraud_pct)
    render_sidebar(df=df, model_ready=model_ready, best_row=best_row)

    tab_options = [
        "01 · Khám phá mất cân bằng (EDA)",
        "02 · Thực nghiệm Imbalanced-learn",
        "03 · Phân tích sâu Resampling",
        "04 · Kiểm thử suy luận (Live & Batch)",
    ]
    active_tab = st.radio(
        "Điều hướng:",
        tab_options,
        horizontal=True,
        label_visibility="collapsed",
        key="main_nav_tab",
    )

    if active_tab == tab_options[0]:
        render_eda_tab(df)
    elif active_tab == tab_options[1]:
        render_benchmark_tab(df)
    elif active_tab == tab_options[2]:
        render_deep_dive_tab(df)
    else:
        render_inference_combined_tab(df)


if __name__ == "__main__":
    main()
