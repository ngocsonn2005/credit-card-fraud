"""Credit Card Fraud Detection Benchmark and Real-time Inference Engine.

High-craft fintech monitoring workspace built with the blue-black-cornflower
token system, Instrument Sans + DM Mono typography, sharp radius scale,
and disciplined micro-interactions.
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
    DEFAULT_SAMPLING_STRATEGY,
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
    SAMPLING_RATIOS,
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
    page_title="Fraud Risk Monitor — Giám sát gian lận thẻ",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Design System CSS (tasteskill: blue-black-cornflower + instrument + sharp)
FONT_LINKS = """
<meta name="google" content="notranslate">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&family=DM+Mono:wght@400;500&display=swap">
"""

CUSTOM_CSS = """
<style>
:root {
    /* Dealt Palette: blue-black-cornflower */
    --p-bg: #0a0d14;
    --p-surface: #131824;
    --p-elevated: #192030;
    --p-ink: #e9edf3;
    --p-ink-soft: #c5cedb;
    --p-muted: #8891a1;
    --p-accent: #5ab9fc;
    --p-accent-ink: #0a0d14;
    --p-accent-subtle: rgba(90, 185, 252, 0.12);
    --p-accent-border: rgba(90, 185, 252, 0.30);

    /* Hairline Borders & Inner Top Highlight */
    --line: rgba(233, 237, 243, 0.09);
    --line-strong: rgba(233, 237, 243, 0.18);
    --card-hi: rgba(255, 255, 255, 0.06);

    /* Semantic Status Colors (low saturation, high legibility) */
    --color-fraud: #f87171;
    --color-fraud-bg: rgba(248, 113, 113, 0.11);
    --color-fraud-border: rgba(248, 113, 113, 0.28);

    --color-legit: #34d399;
    --color-legit-bg: rgba(52, 211, 153, 0.11);
    --color-legit-border: rgba(52, 211, 153, 0.28);

    --color-warn: #fbbf24;
    --color-warn-bg: rgba(251, 191, 36, 0.11);
    --color-warn-border: rgba(251, 191, 36, 0.28);

    /* Typography */
    --font-display: 'Instrument Sans', system-ui, -apple-system, sans-serif;
    --font-text: 'Instrument Sans', system-ui, -apple-system, sans-serif;
    --font-mono: 'DM Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;

    /* Sharp Radius Scale (fintech) */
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

/* Hide Default Streamlit Chrome */
#MainMenu, header[data-testid="stHeader"], footer {
    visibility: hidden;
    height: 0;
}
.stDeployButton {
    display: none;
}

/* Main Container: 1280px max-width, balanced side padding */
.block-container {
    max-width: 1280px !important;
    padding-top: 0.75rem !important;
    padding-bottom: 3rem !important;
    padding-left: 1.75rem !important;
    padding-right: 1.75rem !important;
}

/* Studio Top-Glow Backdrop on App Root */
.stApp::before {
    content: "";
    position: fixed;
    inset: 0 0 auto 0;
    height: 360px;
    pointer-events: none;
    z-index: 0;
    background: radial-gradient(60% 100% at 18% 0%, rgba(90, 185, 252, 0.08), transparent 72%);
}

/* Hero Entrance Animation (once on load) */
@keyframes heroRise {
    from {
        opacity: 0;
        transform: translateY(10px);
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
    margin-bottom: 20px;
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
    background-color: rgba(233, 237, 243, 0.28);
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
    font-size: 13px;
    color: var(--p-muted);
    font-family: var(--font-mono);
}

.top-bar-right {
    display: flex;
    align-items: center;
    gap: 12px;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 13px;
    font-weight: 500;
    color: var(--p-ink-soft);
    background-color: var(--p-surface);
    border: 1px solid var(--line);
    padding: 4px 10px;
    border-radius: var(--r-sm);
}

.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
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
    grid-template-columns: 1.55fr 1fr;
    gap: 24px;
    align-items: end;
    padding-bottom: 22px;
    margin-bottom: 18px;
    border-bottom: 1px solid var(--line);
    animation: heroRise 700ms var(--m-ease-enter) both;
}

.hero-h1 {
    font-family: var(--font-display) !important;
    font-size: clamp(24px, 1.4vw + 18px, 32px) !important;
    font-weight: 500 !important;
    letter-spacing: -0.028em !important;
    line-height: 1.15 !important;
    color: var(--p-ink) !important;
    margin: 0 0 8px 0 !important;
    padding: 0 !important;
}

.hero-lead {
    font-size: 15px;
    line-height: 1.55;
    color: var(--p-ink-soft);
    max-width: 60ch;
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
    padding: 12px 16px;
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
    font-weight: 500;
    color: var(--p-ink);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
    background-color: var(--p-surface) !important;
    border-right: 1px solid var(--line) !important;
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1.25rem !important;
    padding-left: 1.25rem !important;
    padding-right: 1.25rem !important;
}

.sidebar-brand {
    padding-bottom: 14px;
    border-bottom: 1px solid var(--line);
    margin-bottom: 16px;
}

.sidebar-brand-title {
    font-size: 14px;
    font-weight: 600;
    color: var(--p-ink);
    letter-spacing: -0.01em;
}

.sidebar-brand-sub {
    font-size: 12px;
    color: var(--p-muted);
    font-family: var(--font-mono);
    margin-top: 3px;
}

.sidebar-label {
    font-size: 13px;
    font-weight: 500;
    color: var(--p-muted);
    margin-top: 18px;
    margin-bottom: 6px;
}

.kv-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    margin-bottom: 12px;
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

/* Underline Tabs (no pill containers) */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid var(--line) !important;
    gap: 28px !important;
    padding: 0 !important;
    border-radius: 0 !important;
    margin-bottom: 22px !important;
}

.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    color: var(--p-muted) !important;
    font-family: var(--font-text) !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    padding: 10px 0 !important;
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

/* Stateful Underline Navigation Bar (persists active tab across reruns) */
.st-key-main_nav_tab [data-testid="stRadio"] > div {
    flex-direction: row !important;
    gap: 28px !important;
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
    font-size: 14px !important;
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

/* Section Headers (sentence case, crisp measure) */
.section-meta {
    margin-bottom: 18px;
}

.section-label {
    font-size: 13px;
    font-weight: 500;
    color: var(--p-accent);
    margin-bottom: 4px;
}

.section-title {
    font-family: var(--font-display) !important;
    font-size: 20px !important;
    font-weight: 500 !important;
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
    max-width: 62ch;
    margin-top: 4px;
    margin-bottom: 0;
}

/* Horizontal KPI Strip (hairline dividers, top inner highlight) */
.kpi-strip {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    background-color: var(--p-surface);
    border: 1px solid var(--line);
    border-radius: var(--r-lg);
    box-shadow: inset 0 1px 0 var(--card-hi);
    margin-bottom: 22px;
    overflow: hidden;
}

.kpi-item {
    padding: 16px 18px;
    border-right: 1px solid var(--line);
    transition: background-color var(--m-out) var(--m-ease);
}

.kpi-item:hover {
    background-color: var(--p-elevated);
}

.kpi-item:last-child {
    border-right: none;
}

.kpi-label {
    font-size: 13px;
    font-weight: 500;
    color: var(--p-muted);
    margin-bottom: 6px;
}

.kpi-value {
    font-size: 24px;
    font-weight: 500;
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    color: var(--p-ink);
    line-height: 1.15;
    letter-spacing: -0.02em;
}

.kpi-sub {
    font-size: 13px;
    color: var(--p-muted);
    margin-top: 5px;
}

/* Chart / Section Headers (clean inline rule, no nested double-boxes) */
.chart-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding-bottom: 8px;
    margin-bottom: 10px;
    border-bottom: 1px solid var(--line);
}

.chart-title {
    font-size: 14px;
    font-weight: 500;
    color: var(--p-ink);
}

.chart-caption {
    font-size: 13px;
    color: var(--p-muted);
}

/* Pipeline Diagram Card (diagrams.md: technical nodes + animated pulse) */
.dg-card {
    position: relative;
    background-color: var(--p-surface);
    background-image:
        radial-gradient(circle at 1px 1px, rgba(233, 237, 243, 0.08) 1px, transparent 0);
    background-size: 20px 20px;
    border: 1px solid var(--line);
    border-radius: var(--r-lg);
    box-shadow: inset 0 1px 0 var(--card-hi);
    padding: 18px 20px;
    margin-bottom: 22px;
    overflow: hidden;
}

.dg-card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 14px;
}

.dg-card-title {
    font-size: 14px;
    font-weight: 500;
    color: var(--p-ink);
}

.dg-card-meta {
    font-family: var(--font-mono);
    font-size: 12px;
    color: var(--p-muted);
}

.dg-flow {
    display: grid;
    grid-template-columns: 1fr 44px 1fr 44px 1fr 44px 1fr;
    align-items: center;
    gap: 0;
}

.dg-node {
    background-color: var(--p-bg);
    border: 1px solid var(--line-strong);
    border-radius: var(--r-md);
    padding: 13px 15px;
    transition: border-color var(--m-out) var(--m-ease), transform var(--m-out) var(--m-ease);
}

.dg-node:hover {
    border-color: rgba(233, 237, 243, 0.30);
    transform: translateY(-2px);
}

.dg-node--accent {
    border-color: var(--p-accent-border);
}

.dg-node-title {
    font-size: 13.5px;
    font-weight: 600;
    color: var(--p-ink);
    margin-bottom: 4px;
}

.dg-node--accent .dg-node-title {
    color: var(--p-accent);
}

.dg-node-meta {
    font-family: var(--font-mono);
    font-size: 12px;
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

/* Verdict Panel (2-level card: card > content, sharp edges) */
.verdict-panel {
    background-color: var(--p-surface);
    border: 1px solid var(--line);
    border-radius: var(--r-lg);
    box-shadow: inset 0 1px 0 var(--card-hi);
    padding: 20px 22px;
    transition: border-color var(--m-out) var(--m-ease);
}

.verdict-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid var(--line);
    padding-bottom: 14px;
    margin-bottom: 16px;
}

.badge-status {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 13px;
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
    font-size: 13px;
    font-weight: 500;
    color: var(--p-muted);
}

.verdict-prob-value {
    font-size: 38px;
    font-weight: 500;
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
    height: 10px;
    background-color: var(--p-bg);
    border: 1px solid var(--line);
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
    font-size: 12px;
    color: var(--p-muted);
    margin-top: -10px;
    margin-bottom: 14px;
}

.verdict-directive {
    border-top: 1px solid var(--line);
    padding-top: 14px;
    margin-top: 10px;
    font-size: 14px;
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
    padding: 16px;
}

.cm-axis-head {
    font-size: 12px;
    font-weight: 500;
    color: var(--p-muted);
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 6px;
}

.cm-axis-row {
    font-size: 12px;
    font-weight: 500;
    color: var(--p-muted);
    display: flex;
    align-items: center;
    justify-content: flex-end;
    padding-right: 8px;
}

.cm-cell {
    border-radius: var(--r-sm);
    padding: 16px 12px;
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
    border-color: rgba(52, 211, 153, 0.22);
}

.cm-cell--bad {
    background-color: rgba(248, 113, 113, 0.09);
    border-color: rgba(248, 113, 113, 0.22);
}

.cm-cell--neutral {
    background-color: var(--p-bg);
}

.cm-val {
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 22px;
    font-weight: 500;
    color: var(--p-ink);
}

.cm-tag {
    font-size: 12px;
    color: var(--p-muted);
    margin-top: 4px;
}

/* Native Streamlit Widget Overrides (motion.md step & press) */
.stButton > button, .stDownloadButton > button {
    background-color: var(--p-surface) !important;
    color: var(--p-ink) !important;
    border: 1px solid var(--line-strong) !important;
    border-radius: var(--r-btn) !important;
    font-family: var(--font-text) !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    min-height: 40px !important;
    padding: 8px 16px !important;
    transition: background-color var(--m-out) var(--m-ease),
                border-color var(--m-out) var(--m-ease),
                transform var(--m-press) var(--m-ease) !important;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    background-color: var(--p-elevated) !important;
    border-color: rgba(233, 237, 243, 0.30) !important;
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
    background-color: #79c7fd !important;
    border-color: #79c7fd !important;
}

.stNumberInput input, .stTextInput input, .stSelectbox [data-baseweb="select"] > div {
    background-color: var(--p-surface) !important;
    border: 1px solid var(--line-strong) !important;
    border-radius: var(--r-sm) !important;
    color: var(--p-ink) !important;
    font-family: var(--font-mono) !important;
    font-size: 13.5px !important;
    font-variant-numeric: tabular-nums !important;
    transition: border-color var(--m-out) var(--m-ease) !important;
}

.stNumberInput input:focus, .stTextInput input:focus {
    border-color: var(--p-accent) !important;
    box-shadow: 0 0 0 2px var(--p-accent-subtle) !important;
}

/* File Uploader Minimalist Zone */
[data-testid="stFileUploader"] {
    border: 1px dashed var(--line-strong) !important;
    border-radius: var(--r-md) !important;
    padding: 12px !important;
    background-color: var(--p-surface) !important;
}

/* Expander */
[data-testid="stExpander"] {
    border: 1px solid var(--line) !important;
    border-radius: var(--r-md) !important;
    background-color: var(--p-surface) !important;
}

/* Responsive Breakpoints (1024, 768, 390) */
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
    .hero-facts, .kpi-strip {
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

/* Reduced Motion Respect (motion.md) */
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


def style_altair(chart: alt.Chart, height: int = 230) -> alt.Chart:
    """Apply consistent blue-black-cornflower styling to Altair charts."""
    return (
        chart.properties(height=height)
        .configure(background="transparent")
        .configure_axis(
            gridColor="rgba(233, 237, 243, 0.06)",
            labelColor="#8891a1",
            titleColor="#c5cedb",
            labelFont="Instrument Sans, sans-serif",
            titleFont="Instrument Sans, sans-serif",
            labelFontSize=12,
            titleFontSize=12,
            domainColor="rgba(233, 237, 243, 0.14)",
            tickColor="rgba(233, 237, 243, 0.14)",
        )
        .configure_legend(
            labelColor="#c5cedb",
            titleColor="#8891a1",
            labelFont="Instrument Sans, sans-serif",
            titleFont="Instrument Sans, sans-serif",
            labelFontSize=12,
            titleFontSize=12,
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
            # Avoid multi-thread dispatch overhead during single-row/small-batch UI inference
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
    """Read benchmark summary CSV if available and return (df, best_row) aligned with run_benchmark scoring."""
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
    champion_name = str(best_row["model"]) if best_row is not None else "Chưa huấn luyện"
    imbalance_str = f"{fraud_pct:.3f}%"

    render_html(
        f"""
        <div class="top-bar">
            <div class="top-bar-left">
                <span class="brand-mark" aria-hidden="true"><i class="on"></i><i></i><i></i><i class="on"></i></span>
                <span class="system-title">Imbalance Lab</span>
                <span class="system-divider">/</span>
                <span class="system-env">Xử lý mất cân bằng dữ liệu · Credit Card Fraud</span>
            </div>
            <div class="top-bar-right">
                <div class="status-pill">
                    <span class="status-dot {status_dot_cls}"></span>
                    <span>{status_text}</span>
                </div>
                <span class="version-tag">v2.0 · Imbalanced-learn</span>
            </div>
        </div>
        <div class="hero-strip">
            <div>
                <h1 class="hero-h1">Nghiên cứu so sánh các phương pháp xử lý mất cân bằng dữ liệu trong phát hiện gian lận thẻ tín dụng</h1>
                <p class="hero-lead">
                    Khảo sát 20,000 giao dịch thực tế (mlg-ulb/creditcardfraud, tỷ lệ 1 : 570), cố định mô hình phân loại và đối chiếu chuyên sâu Random Undersampling, SMOTE, ADASYN, SMOTE-Tomek theo Recall, F1-score và PR-AUC.
                </p>
            </div>
            <div class="hero-facts">
                <div class="hero-fact">
                    <div class="hero-fact-label">Số bản ghi</div>
                    <div class="hero-fact-val">{n_total:,}</div>
                </div>
                <div class="hero-fact">
                    <div class="hero-fact-label">Tỷ lệ gian lận</div>
                    <div class="hero-fact-val" style="color: var(--color-fraud);">{imbalance_str}</div>
                </div>
                <div class="hero-fact">
                    <div class="hero-fact-label">Phương pháp dẫn đầu</div>
                    <div class="hero-fact-val" title="{champion_name}">{champion_name}</div>
                </div>
            </div>
        </div>
        """
    )


def render_sidebar(df: pd.DataFrame, model_ready: bool, best_row):
    """Render sidebar with live dataset & imbalance-handling specifications."""
    n_total = len(df)
    n_fraud = int(df[TARGET_COL].sum())
    fraud_pct = (n_fraud / max(n_total, 1)) * 100.0
    has_data = RAW_DATA_FILE.exists()
    has_metrics = METRICS_SUMMARY_FILE.exists()
    has_ratio_study = RATIO_STUDY_FILE.exists()
    best_pr_auc = f"{best_row['pr_auc']:.4f}" if best_row is not None else "—"
    eval_mode_label = (
        f"{CV_N_SPLITS}x{CV_N_REPEATS} Repeated Stratified CV"
        if best_row is not None and str(best_row.get("eval_mode", "cv")) == "cv"
        else "Hold-out 80/20"
    )

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">Imbalanced-Learn Bench</div>
                <div class="sidebar-brand-sub">In-Fold Resampling · No Leakage</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-label">Đặc trưng mất cân bằng</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <table class="kv-table">
                <tr><td class="kv-key">Tổng giao dịch</td><td class="kv-val">{n_total:,}</td></tr>
                <tr><td class="kv-key">Gian lận (Class 1)</td><td class="kv-val">{n_fraud:,} ({fraud_pct:.3f}%)</td></tr>
                <tr><td class="kv-key">Chế độ thẩm định</td><td class="kv-val">{eval_mode_label}</td></tr>
                <tr><td class="kv-key">Chống rò rỉ dữ liệu</td><td class="kv-val">In-Fold Fit Only</td></tr>
            </table>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-label">Cấu hình thực nghiệm</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <table class="kv-table">
                <tr><td class="kv-key">Kỹ thuật Imbalanced-learn</td><td class="kv-val">RUS, SMOTE, ADASYN, SMOTE-Tomek</td></tr>
                <tr><td class="kv-key">Mô hình cố định</td><td class="kv-val">Random Forest (scikit-learn)</td></tr>
                <tr><td class="kv-key">Chỉ số đánh giá chính</td><td class="kv-val">Recall · F1-score · PR-AUC</td></tr>
            </table>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-label">Trạng thái kết quả</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <table class="kv-table">
                <tr><td class="kv-key">Dữ liệu thô</td><td class="kv-val">{'Sẵn sàng' if has_data else 'Thiếu file'}</td></tr>
                <tr><td class="kv-key">Pipeline dự báo</td><td class="kv-val">{'Đã nạp' if model_ready else 'Chưa nạp'}</td></tr>
                <tr><td class="kv-key">Bảng đối chiếu</td><td class="kv-val">{'Đã lưu' if has_metrics else 'Chưa có'}</td></tr>
                <tr><td class="kv-key">Khảo sát tỷ lệ</td><td class="kv-val">{'Đã lưu' if has_ratio_study else 'Chưa chạy'}</td></tr>
                <tr><td class="kv-key">PR-AUC tốt nhất</td><td class="kv-val" style="color: var(--p-accent);">{best_pr_auc}</td></tr>
            </table>
            """,
            unsafe_allow_html=True,
        )


def render_pipeline_diagram():
    """Render technical HTML/CSS pipeline diagram with subtle 3.2s pulse."""
    render_html(
        """
        <div class="dg-card">
            <div class="dg-card-head">
                <span class="dg-card-title">Luồng xử lý mất cân bằng chống rò rỉ (In-Fold ImbPipeline)</span>
                <span class="dg-card-meta">Stratified K-Fold → RobustScaler → Imbalanced-learn → Fixed Classifier</span>
            </div>
            <div class="dg-flow">
                <div class="dg-node">
                    <div class="dg-node-title">Dữ liệu lệch 1:570</div>
                    <div class="dg-node-meta">35 Fraud / 19,965 Normal</div>
                </div>
                <div class="dg-conn"></div>
                <div class="dg-node">
                    <div class="dg-node-title">RobustScaler (In-Fold)</div>
                    <div class="dg-node-meta">Fit trên Train Fold</div>
                </div>
                <div class="dg-conn dg-conn--d2"></div>
                <div class="dg-node dg-node--accent">
                    <div class="dg-node-title">Imbalanced-learn</div>
                    <div class="dg-node-meta">RUS / SMOTE / ADASYN / Tomek</div>
                </div>
                <div class="dg-conn dg-conn--d3"></div>
                <div class="dg-node">
                    <div class="dg-node-title">Mô hình cố định</div>
                    <div class="dg-node-meta">Random Forest (100 trees)</div>
                </div>
            </div>
        </div>
        """
    )


def render_confusion_matrix_html(row: pd.Series):
    """Render native dark-theme 2x2 confusion matrix directly from metrics row."""
    tn = int(row["true_negatives"])
    fp = int(row["false_positives"])
    fn = int(row["false_negatives"])
    tp = int(row["true_positives"])

    render_html(
        f"""
        <div class="cm-grid">
            <div></div>
            <div class="cm-axis-head">Dự báo: Bình thường</div>
            <div class="cm-axis-head">Dự báo: Gian lận</div>
            <div class="cm-axis-row">Thực tế: Bình thường</div>
            <div class="cm-cell cm-cell--neutral">
                <div class="cm-val">{tn:,}</div>
                <div class="cm-tag">True Negative (TN)</div>
            </div>
            <div class="cm-cell cm-cell--bad">
                <div class="cm-val" style="color: var(--color-warn);">{fp:,}</div>
                <div class="cm-tag">False Positive (FP)</div>
            </div>
            <div class="cm-axis-row">Thực tế: Gian lận</div>
            <div class="cm-cell cm-cell--bad">
                <div class="cm-val" style="color: var(--color-fraud);">{fn:,}</div>
                <div class="cm-tag">False Negative (FN)</div>
            </div>
            <div class="cm-cell cm-cell--good">
                <div class="cm-val" style="color: var(--color-legit);">{tp:,}</div>
                <div class="cm-tag">True Positive (TP)</div>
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
        .sort_index()
        .rename_axis("Hour")
        .reset_index(name="Incidents")
    )

    scatter_sample = pd.concat([
        normal_df.sample(n=min(600, n_normal), random_state=42),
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


def _render_eda_inspector_fragment(previews: dict):
    """Render raw data inspector radio + dataframe inside a fragment to avoid full-tab reruns."""
    filter_choice = st.radio(
        "Lọc bản ghi:",
        ["Tất cả giao dịch", "Chỉ gian lận (Class 1)", "Chỉ hợp lệ (Class 0)"],
        horizontal=True,
        label_visibility="collapsed",
        key="eda_filter_choice",
    )
    st.dataframe(previews[filter_choice], use_container_width=True, height=250)


def render_eda_tab(df: pd.DataFrame):
    """Exploratory Data Analysis tab with horizontal KPI strip and styled charts."""
    st.markdown(
        """
        <div class="section-meta">
            <div class="section-label">Phân tích khám phá (EDA)</div>
            <h2 class="section-title">Phân bố giao dịch và độ lệch không gian đặc trưng</h2>
            <p class="section-desc">Định lượng mức độ mất cân bằng lớp giữa giao dịch hợp lệ và gian lận theo thời gian, giá trị và thành phần PCA.</p>
        </div>
        """,
        unsafe_allow_html=True,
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

    st.markdown(
        f"""
        <div class="kpi-strip">
            <div class="kpi-item">
                <div class="kpi-label">Tổng số giao dịch</div>
                <div class="kpi-value">{n_total:,}</div>
                <div class="kpi-sub">Bản ghi hợp nhất</div>
            </div>
            <div class="kpi-item">
                <div class="kpi-label">Tỷ lệ hợp lệ</div>
                <div class="kpi-value">{normal_pct:.2f}%</div>
                <div class="kpi-sub">{n_normal:,} giao dịch</div>
            </div>
            <div class="kpi-item">
                <div class="kpi-label">Số ca gian lận</div>
                <div class="kpi-value" style="color: var(--color-fraud);">{n_fraud:,}</div>
                <div class="kpi-sub" style="color: var(--color-fraud);">{fraud_pct:.3f}% tổng mẫu</div>
            </div>
            <div class="kpi-item">
                <div class="kpi-label">Độ lệch mất cân bằng</div>
                <div class="kpi-value">{imbalance_ratio}</div>
                <div class="kpi-sub">Tỷ số bình thường / gian lận</div>
            </div>
            <div class="kpi-item">
                <div class="kpi-label">Giá trị gian lận TB</div>
                <div class="kpi-value">${avg_fraud_amount:.2f}</div>
                <div class="kpi-sub">Hợp lệ TB: ${avg_normal_amount:.2f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        f"**Nghịch lý Accuracy trong bài toán mất cân bằng:** Với tỷ lệ **{imbalance_ratio}** "
        f"({fraud_pct:.3f}% gian lận), một bộ phân loại ngây thơ dự đoán *100% hợp lệ* vẫn đạt "
        f"**Accuracy = {normal_pct:.3f}%**, nhưng **Recall = 0.0000** và bỏ lọt toàn bộ {n_fraud} ca gian lận. "
        f"Vì vậy nghiên cứu sử dụng **Recall, F1-score, PR-AUC** và thẩm định bằng **Repeated Stratified {CV_N_SPLITS}x{CV_N_REPEATS}-Fold CV**."
    )

    # Row 1 Charts: Class Disparity & Amount Distribution
    c1, c2 = st.columns(2, gap="large")

    with c1:
        st.markdown(
            """
            <div class="chart-header">
                <span class="chart-title">Phân bố hai lớp (Thang Symlog)</span>
                <span class="chart-caption">So sánh số lượng bản ghi</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        bar_chart = (
            alt.Chart(eda["class_df"])
            .mark_bar(cornerRadius=4, size=26)
            .encode(
                x=alt.X("Count:Q", title="Số lượng giao dịch (symlog)", scale=alt.Scale(type="symlog")),
                y=alt.Y("Class:N", title="", sort="-x"),
                color=alt.Color("Color:N", scale=None),
                tooltip=["Class", alt.Tooltip("Count:Q", format=","), alt.Tooltip("Percentage:Q", format=".3f")],
            )
        )
        st.altair_chart(style_altair(bar_chart, height=220), use_container_width=True)

    with c2:
        st.markdown(
            """
            <div class="chart-header">
                <span class="chart-title">Phân tán giá trị giao dịch</span>
                <span class="chart-caption">Thang đo Symlog ($)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        box_chart = (
            alt.Chart(eda["sample_subset"])
            .mark_boxplot(extent="min-max", size=38)
            .encode(
                x=alt.X("Type:N", title="Nhóm giao dịch"),
                y=alt.Y("Amount:Q", title="Giá trị ($)", scale=alt.Scale(type="symlog")),
                color=alt.Color(
                    "Type:N",
                    scale=alt.Scale(domain=["Bình thường", "Gian lận"], range=["#34d399", "#f87171"]),
                    legend=None,
                ),
                tooltip=["Type", "Amount"],
            )
        )
        st.altair_chart(style_altair(box_chart, height=220), use_container_width=True)

    # Row 2 Charts: Temporal Pattern & PCA Feature Shift
    c3, c4 = st.columns(2, gap="large")

    with c3:
        st.markdown(
            """
            <div class="chart-header">
                <span class="chart-title">Tần suất gian lận theo chu kỳ 24 giờ</span>
                <span class="chart-caption">Tổng hợp theo giờ UTC</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        hour_chart = (
            alt.Chart(eda["hourly_fraud"])
            .mark_line(point=alt.OverlayMarkDef(color="#f87171", size=44), color="#f87171", strokeWidth=2)
            .encode(
                x=alt.X("Hour:Q", title="Khung giờ (0–23h)", scale=alt.Scale(domain=[0, 23])),
                y=alt.Y("Incidents:Q", title="Số ca gian lận"),
                tooltip=["Hour", "Incidents"],
            )
        )
        st.altair_chart(style_altair(hour_chart, height=220), use_container_width=True)

    with c4:
        st.markdown(
            """
            <div class="chart-header">
                <span class="chart-title">Biên phân tách không gian ẩn (V14 và V12)</span>
                <span class="chart-caption">Mẫu đối chiếu PCA</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        scatter_chart = (
            alt.Chart(eda["scatter_sample"])
            .mark_circle(size=32, opacity=0.72)
            .encode(
                x=alt.X("V14:Q", title="Thành phần PCA V14"),
                y=alt.Y("V12:Q", title="Thành phần PCA V12"),
                color=alt.Color(
                    "Status:N",
                    scale=alt.Scale(domain=["Bình thường", "Gian lận"], range=["#64748b", "#f87171"]),
                    legend=None,
                ),
                tooltip=["Status", "V14", "V12", "Amount"],
            )
        )
        st.altair_chart(style_altair(scatter_chart, height=220), use_container_width=True)

    # Raw Data Inspector
    st.markdown(
        """
        <div class="chart-header" style="margin-top: 18px;">
            <span class="chart-title">Kiểm tra bản ghi dữ liệu gốc</span>
            <span class="chart-caption">Hiển thị tối đa 50 dòng theo bộ lọc</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_eda_inspector_fragment(eda["previews"])


def _render_bench_metric_chart_fragment(metrics_df: pd.DataFrame):
    """Render metric comparison bar chart in a fragment for instant selectbox updates."""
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

    chart_data = metrics_df.sort_values(by=metric_choice, ascending=False)
    comp_chart = (
        alt.Chart(chart_data)
        .mark_bar(cornerRadius=3, height=22)
        .encode(
            x=alt.X(f"{metric_choice}:Q", title=f"Điểm {metric_choice.upper()}", scale=alt.Scale(domain=[0, 1.05])),
            y=alt.Y("model:N", title="", sort="-x"),
            color=alt.condition(
                alt.datum.resampler == "none",
                alt.value("#64748b"),
                alt.value("#5ab9fc"),
            ),
            tooltip=["model", "sampling_strategy", alt.Tooltip(f"{metric_choice}:Q", format=".4f")],
        )
    )
    st.altair_chart(style_altair(comp_chart, height=260), use_container_width=True)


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
            if curve_path.exists():
                st.image(str(curve_path), use_container_width=True)
            else:
                st.info("Chưa có biểu đồ đường cong cho pipeline này.")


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
    ].rename(
        columns={
            "method": "Phương pháp",
            "baseline_mean": "Baseline TB",
            "method_mean": "Phương pháp TB",
            "mean_diff": "Chênh lệch (Δ)",
            "win_tie_loss": "Thắng/Hòa/Thua (Folds)",
            "wilcoxon_p_value": "Wilcoxon p-value",
            "significant_p05": "Ý nghĩa (p < 0.05)",
        }
    )
    st.dataframe(sub_stat, use_container_width=True, height=260)


def render_benchmark_tab(df: pd.DataFrame):
    """Imbalanced-learn benchmark evaluation tab."""
    st.markdown(
        f"""
        <div class="section-meta">
            <div class="section-label">Thực nghiệm Imbalanced-learn (Benchmark)</div>
            <h2 class="section-title">So sánh Data-level, Hybrid Cleaning, Ensemble &amp; Post-processing</h2>
            <p class="section-desc">Cố định mô hình Random Forest, đánh giá bằng Repeated Stratified {CV_N_SPLITS}x{CV_N_REPEATS}-Fold CV, Nested Threshold Tuning không rò rỉ và phân tích chi phí theo Amount.</p>
        </div>
        """,
        unsafe_allow_html=True,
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
        st.info("Chưa có kết quả thực nghiệm. Nhấn nút 'Chạy thực nghiệm Imbalanced-learn' ở trên để bắt đầu.")
        return

    baseline_rows = metrics_df[metrics_df["resampler"] == "none"]
    baseline_pr = float(baseline_rows.iloc[0]["pr_auc"]) if not baseline_rows.empty else None
    baseline_rec = float(baseline_rows.iloc[0]["recall"]) if not baseline_rows.empty else None

    if best_row is not None:
        rec_delta = f" (+{(best_row['recall'] - baseline_rec)*100:.1f}% vs Baseline)" if baseline_rec is not None else ""
        pr_delta = f" ({best_row['pr_auc'] - baseline_pr:+.4f} vs Baseline)" if baseline_pr is not None else ""
        st.markdown(
            f"""
            <div class="kpi-strip" style="grid-template-columns: repeat(4, 1fr);">
                <div class="kpi-item">
                    <div class="kpi-label">Phương pháp dẫn đầu</div>
                    <div class="kpi-value" style="font-size: 16px; color: var(--p-accent);">{best_row['model']}</div>
                    <div class="kpi-sub">Tỷ lệ: {best_row.get('sampling_strategy', 'N/A')}</div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-label">Recall (Phát hiện gian lận)</div>
                    <div class="kpi-value">{best_row['recall']:.4f}</div>
                    <div class="kpi-sub">TP: {int(best_row['true_positives'])} / {int(best_row['true_positives']) + int(best_row['false_negatives'])}{rec_delta}</div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-label">F1-Score</div>
                    <div class="kpi-value">{best_row['f1_score']:.4f}</div>
                    <div class="kpi-sub">Precision: {best_row['precision']:.4f}</div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-label">PR-AUC</div>
                    <div class="kpi-value" style="color: var(--color-legit);">{best_row['pr_auc']:.4f}</div>
                    <div class="kpi-sub">FN: {int(best_row['false_negatives'])} | FP: {int(best_row['false_positives'])}{pr_delta}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="chart-header">
            <span class="chart-title">Bảng kết quả so sánh Recall, F1-score, PR-AUC</span>
            <span class="chart-caption">Ô nổi bật đánh dấu giá trị cao nhất từng cột</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    preferred_cols = [
        "resampler_display", "sampling_strategy",
        "recall", "recall_cv_std",
        "f1_score", "f1_cv_std",
        "pr_auc", "pr_auc_cv_std",
        "precision",
        "nested_opt_threshold_mean", "nested_opt_f1_score", "brier_score",
        "fraud_amount_caught", "total_financial_cost",
        "true_positives", "false_negatives", "false_positives",
    ]
    available_cols = [c for c in preferred_cols if c in metrics_df.columns]
    clean_metrics = metrics_df[available_cols].copy()

    fmt_map = {
        "recall": "{:.4f}",
        "recall_cv_std": "±{:.4f}",
        "f1_score": "{:.4f}",
        "f1_cv_std": "±{:.4f}",
        "pr_auc": "{:.4f}",
        "pr_auc_cv_std": "±{:.4f}",
        "precision": "{:.4f}",
        "nested_opt_threshold_mean": "{:.2f}",
        "nested_opt_f1_score": "{:.4f}",
        "brier_score": "{:.4f}",
        "fraud_amount_caught": "${:,.0f}",
        "total_financial_cost": "${:,.0f}",
        "true_positives": "{:d}",
        "false_negatives": "{:d}",
        "false_positives": "{:d}",
    }
    active_fmt = {k: v for k, v in fmt_map.items() if k in clean_metrics.columns}
    highlight_cols = [c for c in ["recall", "f1_score", "pr_auc", "precision", "nested_opt_f1_score"] if c in clean_metrics.columns]

    styled_df = clean_metrics.style.format(active_fmt).highlight_max(
        subset=highlight_cols,
        color="rgba(90, 185, 252, 0.22)",
        axis=0,
    )

    st.dataframe(styled_df, use_container_width=True, height=340)

    # Bar comparison chart (Recall, F1-Score, PR-AUC)
    st.markdown(
        """
        <div class="chart-header" style="margin-top: 20px;">
            <span class="chart-title">So sánh trực quan Recall, F1-score và PR-AUC</span>
            <span class="chart-caption">Sắp xếp giảm dần theo chỉ số đang chọn</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_bench_metric_chart_fragment(metrics_df)

    # Imbalanced-learn class distribution effect & combined PR curve
    if {"train_normal_before", "train_fraud_before", "train_normal_after", "train_fraud_after"}.issubset(metrics_df.columns):
        st.markdown(
            """
            <div class="chart-header" style="margin-top: 20px;">
                <span class="chart-title">Tác động lên phân bố lớp tập Train (Imbalanced-learn)</span>
                <span class="chart-caption">Số mẫu gốc, mẫu tổng hợp thêm, mẫu đa số cắt bỏ &amp; Tomek links</span>
            </div>
            """,
            unsafe_allow_html=True,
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
            st.dataframe(dist_df, use_container_width=True, height=245)
            with st.expander("Xem code mẫu Imbalanced-learn (chống rò rỉ dữ liệu)", expanded=False):
                st.code(
                    """from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler, TomekLinks, EditedNearestNeighbours
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN
from imblearn.combine import SMOTETomek, SMOTEENN
from imblearn.ensemble import BalancedRandomForestClassifier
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
            pr_comp_path = FIGURES_DIR / "pr_curves_comparison.png"
            if pr_comp_path.exists():
                st.image(str(pr_comp_path), use_container_width=True)

    # Detailed Confusion Matrix (Native Dark HTML) & PR/ROC Diagnostic Curves
    st.markdown(
        """
        <div class="chart-header" style="margin-top: 20px;">
            <span class="chart-title">Kiểm tra ma trận nhầm lẫn và đường cong chẩn đoán</span>
            <span class="chart-caption">Chọn từng pipeline để xem chi tiết</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_bench_cm_fragment(metrics_df)

    # Statistical significance testing (Wilcoxon Signed-Rank vs Baseline across CV folds)
    if STAT_TEST_FILE.exists():
        stat_df = _read_csv_cached(str(STAT_TEST_FILE), _file_mtime(STAT_TEST_FILE))
        if not stat_df.empty:
            st.markdown(
                """
                <div class="chart-header" style="margin-top: 22px;">
                    <span class="chart-title">Kiểm định Ý nghĩa Thống kê (Wilcoxon Signed-Rank Test vs Baseline)</span>
                    <span class="chart-caption">Kiểm chứng sự cải thiện trên các Fold CV có ý nghĩa thống kê (p &lt; 0.05) hay không</span>
                </div>
                """,
                unsafe_allow_html=True,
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

    st.markdown(
        f"""
        <div class="kpi-strip" style="grid-template-columns: repeat(4, 1fr);">
            <div class="kpi-item">
                <div class="kpi-label">Train Class 0 (Sau)</div>
                <div class="kpi-value">{counts['train_normal_after']:,}</div>
                <div class="kpi-sub">Trước: {counts['train_normal_before']:,} (Loại: {counts['majority_removed']:,})</div>
            </div>
            <div class="kpi-item">
                <div class="kpi-label">Train Class 1 (Sau)</div>
                <div class="kpi-value" style="color: var(--color-fraud);">{counts['train_fraud_after']:,}</div>
                <div class="kpi-sub">Trước: {counts['train_fraud_before']:,} (Tổng hợp: +{counts['synthetic_frauds_added']:,})</div>
            </div>
            <div class="kpi-item">
                <div class="kpi-label">Tỷ lệ sau Resample</div>
                <div class="kpi-value" style="color: var(--p-accent);">{counts['imbalance_ratio_after']}</div>
                <div class="kpi-sub">Gốc: 1 : {counts['train_normal_before'] // max(counts['train_fraud_before'], 1)}</div>
            </div>
            <div class="kpi-item">
                <div class="kpi-label">Làm sạch biên (Tomek / ENN)</div>
                <div class="kpi-value">{counts['tomek_links_removed'] + counts.get('enn_cleaned_total', 0)}</div>
                <div class="kpi-sub">C0 loại: {counts['majority_removed']:,} | C1 loại: {counts.get('minority_removed', 0):,}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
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
        .mark_circle(size=44, opacity=0.78)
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


def render_deep_dive_tab(df: pd.DataFrame):
    """Deep-dive tab specifically analyzing imbalance-handling mechanics, ratios, and thresholds."""
    st.markdown(
        """
        <div class="section-meta">
            <div class="section-label">Phân tích chuyên sâu Xử lý Mất cân bằng</div>
            <h2 class="section-title">Cơ chế Resampling, Độ nhạy Tỷ lệ &amp; Tối ưu Ngưỡng Quyết Định</h2>
            <p class="section-desc">Quan sát trực tiếp cách Imbalanced-learn biến đổi không gian mẫu Train, ảnh hưởng của sampling_strategy (0.05 → 1.0) và dịch chuyển ngưỡng sau resampling.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 1. Geometry Visualization: Original vs Synthetic / Retained samples
    st.markdown(
        """
        <div class="chart-header">
            <span class="chart-title">1. Không gian mẫu Train trước và sau Resampling (V14 vs V12)</span>
            <span class="chart-caption">Minh họa điểm hợp lệ gốc, gian lận gốc và gian lận tổng hợp (Synthetic)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_deep_dive_geometry_fragment(df)

    # 2. Sampling Ratio Sensitivity Study (0.05 -> 1.0)
    st.markdown(
        """
        <div class="chart-header" style="margin-top: 22px;">
            <span class="chart-title">2. Khảo sát độ nhạy tỷ lệ sampling_strategy (0.05 → 1.0)</span>
            <span class="chart-caption">Lý giải vì sao ép cân bằng 1:1 từ 28 ca gốc làm giảm PR-AUC &amp; Precision</span>
        </div>
        """,
        unsafe_allow_html=True,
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
        ratio_fig = FIGURES_DIR / "sampling_ratio_sensitivity.png"
        if ratio_fig.exists():
            st.image(str(ratio_fig), use_container_width=True)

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
        st.dataframe(display_ratio, use_container_width=True, height=260)
    else:
        st.info("Chưa có dữ liệu khảo sát tỷ lệ. Nhấn nút 'Chạy khảo sát tỷ lệ (5-Fold CV)' để tạo phân tích.")

    # 3. Decision Threshold Tuning after Resampling
    st.markdown(
        """
        <div class="chart-header" style="margin-top: 22px;">
            <span class="chart-title">3. Tối ưu ngưỡng quyết định (Threshold Tuning) sau Resampling</span>
            <span class="chart-caption">Resampling làm dịch chuyển xác suất tiên nghiệm — điều chỉnh ngưỡng giúp cân bằng Recall &amp; Precision</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if THRESHOLD_STUDY_FILE.exists():
        th_df = _read_csv_cached(str(THRESHOLD_STUDY_FILE), _file_mtime(THRESHOLD_STUDY_FILE))
        th_c1, th_c2 = st.columns(2, gap="large")
        with th_c1:
            f1_th_chart = (
                alt.Chart(th_df)
                .mark_line(point=True, strokeWidth=2)
                .encode(
                    x=alt.X("threshold:Q", title="Ngưỡng quyết định (Threshold)"),
                    y=alt.Y("f1_score:Q", title="F1-Score", scale=alt.Scale(domain=[0, 1.02])),
                    color=alt.Color("method:N", title="Phương pháp"),
                    tooltip=["method", "threshold", alt.Tooltip("f1_score:Q", format=".4f"), alt.Tooltip("recall:Q", format=".4f")],
                )
            )
            st.altair_chart(style_altair(f1_th_chart, height=250), use_container_width=True)
        with th_c2:
            rec_th_chart = (
                alt.Chart(th_df)
                .mark_line(point=True, strokeWidth=2)
                .encode(
                    x=alt.X("threshold:Q", title="Ngưỡng quyết định (Threshold)"),
                    y=alt.Y("recall:Q", title="Recall", scale=alt.Scale(domain=[0, 1.02])),
                    color=alt.Color("method:N", title="Phương pháp"),
                    tooltip=["method", "threshold", alt.Tooltip("recall:Q", format=".4f"), alt.Tooltip("precision:Q", format=".4f")],
                )
            )
            st.altair_chart(style_altair(rec_th_chart, height=250), use_container_width=True)
    else:
        st.info("Chạy Benchmark ở tab 'Thực nghiệm Imbalanced-learn' để sinh dữ liệu phân tích ngưỡng.")

    # 4. Prior Shift, Calibration & Cost-Sensitive (Amount)
    st.markdown(
        """
        <div class="chart-header" style="margin-top: 22px;">
            <span class="chart-title">4. Dịch chuyển Xác suất (Prior Shift), Calibration &amp; Chi phí Tiền (Amount)</span>
            <span class="chart-caption">Resampling đẩy P(Fraud) trung bình tăng mạnh (RUS/SMOTE) khiến ngưỡng tối ưu dịch lên &amp; ảnh hưởng thiệt hại thực tế ($)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cal_fig = FIGURES_DIR / "calibration_prior_shift.png"
    cost_fig = FIGURES_DIR / "cost_sensitive_comparison.png"
    if cal_fig.exists() or cost_fig.exists():
        cc1, cc2 = st.columns(2, gap="large")
        with cc1:
            if cal_fig.exists():
                st.image(str(cal_fig), use_container_width=True)
        with cc2:
            if cost_fig.exists():
                st.image(str(cost_fig), use_container_width=True)
    else:
        st.info("Chạy Benchmark để sinh biểu đồ Calibration & Chi phí tài chính theo Amount.")

    # 5. k_neighbors Sensitivity Study (3, 5, 7)
    st.markdown(
        """
        <div class="chart-header" style="margin-top: 22px;">
            <span class="chart-title">5. Khảo sát tham số k_neighbors (3, 5, 7) trên tập cực ít mẫu</span>
            <span class="chart-caption">Kiểm tra độ nhạy của SMOTE, Borderline-SMOTE và ADASYN khi mỗi fold chỉ có ~28 ca Fraud gốc</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Chạy khảo sát k_neighbors (3, 5, 7)", key="deep_run_k_btn"):
        with st.spinner("Đang chạy 5-Fold CV qua k_neighbors = 3, 5, 7..."):
            X_full = df.drop(columns=[TARGET_COL])
            y_full = df[TARGET_COL].astype(int)
            run_k_neighbors_study(X_full=X_full, y_full=y_full, classifier_name=DEFAULT_CLASSIFIER)
            st.rerun()

    k_fig = FIGURES_DIR / "k_neighbors_sensitivity.png"
    if K_NEIGHBORS_STUDY_FILE.exists():
        if k_fig.exists():
            st.image(str(k_fig), use_container_width=True)
        k_df = _read_csv_cached(str(K_NEIGHBORS_STUDY_FILE), _file_mtime(K_NEIGHBORS_STUDY_FILE))
        st.dataframe(k_df, use_container_width=True, height=240)
    else:
        st.info("Chưa có dữ liệu khảo sát k_neighbors. Nhấn nút trên hoặc chạy `python main.py --k-study`.")

    # 6. Error Analysis of Missed Frauds (FN)
    st.markdown(
        """
        <div class="chart-header" style="margin-top: 22px;">
            <span class="chart-title">6. Phân tích Lỗi các ca Gian lận bị bỏ sót (FN Error Analysis)</span>
            <span class="chart-caption">Lý giải vì sao ~4 ca Fraud khó không thể bắt được nếu không đánh đổi Precision (Overlap với Class 0 vs Outlier)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    fn_fig = FIGURES_DIR / "fn_error_analysis.png"
    if FN_ERROR_ANALYSIS_FILE.exists():
        if fn_fig.exists():
            st.image(str(fn_fig), use_container_width=True)
        fn_df = _read_csv_cached(str(FN_ERROR_ANALYSIS_FILE), _file_mtime(FN_ERROR_ANALYSIS_FILE))
        st.dataframe(fn_df, use_container_width=True, height=280)
    else:
        st.info("Chạy Benchmark ở chế độ CV để tạo phân tích chi tiết các ca False Negative.")

    # 7. Feature Importance Before vs After Resampling
    st.markdown(
        """
        <div class="chart-header" style="margin-top: 22px;">
            <span class="chart-title">7. Ảnh hưởng của Resampling lên Độ quan trọng Đặc trưng (Feature Importance)</span>
            <span class="chart-caption">So sánh thứ hạng đặc trưng của Random Forest và độ tương quan Spearman ρ so với Baseline</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    fi_fig = FIGURES_DIR / "feature_importance_comparison.png"
    if FEATURE_IMPORTANCE_FILE.exists():
        if fi_fig.exists():
            st.image(str(fi_fig), use_container_width=True)
        fi_df = _read_csv_cached(str(FEATURE_IMPORTANCE_FILE), _file_mtime(FEATURE_IMPORTANCE_FILE))
        rho_summary = (
            fi_df[["resampler_display", "spearman_vs_baseline"]]
            .drop_duplicates()
            .rename(columns={"resampler_display": "Phương pháp", "spearman_vs_baseline": "Tương quan Spearman (ρ vs Baseline)"})
        )
        top_table = (
            fi_df[fi_df["rank"] <= 5]
            .pivot(index="feature", columns="resampler_display", values="importance")
            .fillna(0.0)
        )
        fi_c1, fi_c2 = st.columns([0.9, 1.4], gap="large")
        with fi_c1:
            st.dataframe(rho_summary, use_container_width=True, height=220)
        with fi_c2:
            st.dataframe(top_table.style.format("{:.4f}"), use_container_width=True, height=220)
    else:
        st.info("Chạy Benchmark (`--run-all`) để sinh phân tích độ quan trọng đặc trưng trước/sau Resampling.")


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


def _render_live_inference_fragment(df: pd.DataFrame, preprocessor, model, rec_th: float):
    """Render live single-transaction inference inputs and verdict inside a fragment."""
    presets = _get_inference_presets(df)

    if "inf_amount" not in st.session_state:
        _apply_inference_preset(presets["default"])

    left_col, right_col = st.columns([1.1, 1.0], gap="large")

    with left_col:
        st.markdown(
            """
            <div class="chart-header">
                <span class="chart-title">Tham số giao dịch đầu vào</span>
                <span class="chart-caption">Kịch bản mẫu &amp; thông số</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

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

        st.markdown(
            """
            <div class="chart-header" style="margin-top: 8px;">
                <span class="chart-title">Tín hiệu ẩn trọng yếu (PCA)</span>
                <span class="chart-caption">Các thành phần nhạy cảm nhất</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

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
        st.markdown(
            """
            <div class="chart-header">
                <span class="chart-title">Kết quả thẩm định rủi ro</span>
                <span class="chart-caption">Phản hồi từ mô hình đang nạp</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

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
            status_badge = '<span class="badge-status badge-fraud"><span style="width:7px;height:7px;border-radius:50%;background-color:#f87171;"></span>CHẶN GIAO DỊCH (GIAN LẬN)</span>'
            status_text_color = "var(--color-fraud)"
            bar_color = "#f87171"
            directive = "Phát hiện độ lệch nghiêm trọng tại các thành phần PCA đặc trưng. Khuyến nghị chặn tức thời và yêu cầu xác thực sinh trắc học."
        elif prob >= max(0.25, threshold * 0.6):
            status_badge = '<span class="badge-status badge-warn"><span style="width:7px;height:7px;border-radius:50%;background-color:#fbbf24;"></span>XEM XÉT (NGHI NGỜ)</span>'
            status_text_color = "var(--color-warn)"
            bar_color = "#fbbf24"
            directive = "Xác suất tiệm cận ngưỡng cảnh báo. Khuyến nghị kích hoạt bước xác thực bổ sung 3D-Secure 2.0 (OTP)."
        else:
            status_badge = '<span class="badge-status badge-legit"><span style="width:7px;height:7px;border-radius:50%;background-color:#34d399;"></span>PHÊ DUYỆT (HỢP LỆ)</span>'
            status_text_color = "var(--color-legit)"
            bar_color = "#34d399"
            directive = "Giao dịch nằm trong vùng phân bố thông thường. Cho phép thông qua tự động."

        st.markdown(
            f"""
            <div class="verdict-panel">
                <div class="verdict-header">
                    {status_badge}
                    <span class="mono-num" style="font-size:12.5px; color:var(--p-muted);">Độ trễ: {latency_ms:.2f} ms</span>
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
                    <tr><td class="kv-key">Độ lệch tín hiệu V14 / V12</td><td class="kv-val">{pca_inputs['V14']:.3f} / {pca_inputs['V12']:.3f}</td></tr>
                </table>
                <div class="verdict-directive">{directive}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        drivers_df = _compute_local_risk_drivers(df, preprocessor, model, tx_scaled)
        if not drivers_df.empty:
            st.markdown(
                """
                <div class="chart-header" style="margin-top: 14px;">
                    <span class="chart-title">Giải thích tín hiệu rủi ro cục bộ (Local Risk Drivers)</span>
                    <span class="chart-caption">Top-8 đặc trưng đóng góp (|Z-score vs Class 0| × Feature Importance)</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            driver_chart = (
                alt.Chart(drivers_df)
                .mark_bar(cornerRadius=3, height=16)
                .encode(
                    x=alt.X("ContributionPct:Q", title="Tỷ trọng đóng góp (%)"),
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
            st.altair_chart(style_altair(driver_chart, height=220), use_container_width=True)


def render_inference_tab(df: pd.DataFrame):
    """Live inference tab with persistent session_state presets and real latency measurement."""
    st.markdown(
        """
        <div class="section-meta">
            <div class="section-label">Giám sát trực tiếp (Live Inference)</div>
            <h2 class="section-title">Chấm điểm rủi ro giao dịch theo thời gian thực</h2>
            <p class="section-desc">Nạp nhanh kịch bản mẫu hoặc hiệu chỉnh vector PCA để quan sát phản hồi xác suất và ngưỡng ra quyết định.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    preprocessor, model = load_artifacts()

    if preprocessor is None or model is None:
        st.warning("Chưa tìm thấy pipeline đã huấn luyện. Hệ thống sẽ khởi tạo nhanh baseline...")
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


def _render_batch_scanner_fragment(df: pd.DataFrame, preprocessor, model, rec_batch_th: float):
    """Render batch upload, cached scoring, threshold slicing, and CSV export inside a fragment."""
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
        results_df["Risk (%)"] = np.round(probs * 100, 2)
        results_df["Status"] = np.where(preds == 1, "Gian lận", "Hợp lệ")

        n_flagged = int(preds.sum())
        total_vol = results_df["Amount"].sum()
        risk_vol = results_df.loc[preds == 1, "Amount"].sum()

        st.markdown(
            f"""
            <div class="kpi-strip" style="grid-template-columns: repeat(4, 1fr); margin-top: 14px;">
                <div class="kpi-item">
                    <div class="kpi-label">Tổng giao dịch quét</div>
                    <div class="kpi-value">{len(batch_df):,}</div>
                    <div class="kpi-sub">Ngưỡng: {batch_threshold:.2f}</div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-label">Giao dịch bị gắn cờ</div>
                    <div class="kpi-value" style="color: var(--color-fraud);">{n_flagged:,}</div>
                    <div class="kpi-sub">{n_flagged/max(len(batch_df), 1)*100:.2f}% tổng lô</div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-label">Giá trị rủi ro chặn được</div>
                    <div class="kpi-value" style="color: var(--color-warn);">${risk_vol:,.2f}</div>
                    <div class="kpi-sub">Tổng tiền gắn cờ</div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-label">Tổng giá trị lô</div>
                    <div class="kpi-value">${total_vol:,.2f}</div>
                    <div class="kpi-sub">Quy mô giao dịch</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="chart-header">
                <span class="chart-title">Danh sách kết quả kiểm toán</span>
                <span class="chart-caption">Lọc theo phân loại rủi ro</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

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

        st.dataframe(filtered_df, use_container_width=True, height=260)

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
    st.markdown(
        """
        <div class="section-meta">
            <div class="section-label">Kiểm toán theo lô (Batch Audit)</div>
            <h2 class="section-title">Quét rủi ro hàng loạt từ tệp giao dịch CSV</h2>
            <p class="section-desc">Tải lên danh sách giao dịch để tính xác suất gian lận đồng loạt, lọc các ca vượt ngưỡng và xuất báo cáo kiểm toán.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    preprocessor, model = load_artifacts()
    if preprocessor is None or model is None:
        st.warning("Vui lòng hoàn tất huấn luyện mô hình trước khi quét theo lô.")
        return

    rec_batch_th = get_recommended_threshold()
    _render_batch_scanner_fragment(df, preprocessor, model, rec_batch_th)


def render_inference_combined_tab(df: pd.DataFrame):
    """Combined tab for testing the imbalance-handled champion model on single/batch records."""
    mode = st.radio(
        "Chế độ kiểm thử mô hình sau xử lý mất cân bằng:",
        ["Chấm điểm giao dịch đơn lẻ (Live)", "Quét lô giao dịch CSV (Batch Audit)"],
        horizontal=True,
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
        "Khám phá mất cân bằng (EDA)",
        "Thực nghiệm Imbalanced-learn",
        "Phân tích sâu Resampling",
        "Kiểm thử suy luận (Live & Batch)",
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
