"""Credit Card Fraud Detection Benchmark and Real-time Inference Engine.

Midnight Cobalt Executive Fintech UI (taste-skill cool-grey-cobalt + ui-ux-pro-max):
Deep Midnight Navy navigation rail (#0b1326) paired with a Cool Porcelain daylight
workspace (#f3f5f9), pure-white floating cards, Royal Cobalt (#2563eb) + Sky Azure
(#0ea5e9) accents, native Vietnamese Be Vietnam Pro + JetBrains Mono typography,
SVG radial risk gauge, and @st.fragment responsiveness.
"""

import json
import math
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
    page_title="Imbalance Lab — Fraud Risk Intelligence",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Violet-free Midnight Cobalt Fintech Chart Palette (high legibility on cool porcelain)
COBALT_PALETTE = [
    "#2563eb",  # Royal Cobalt
    "#0ea5e9",  # Sky Azure
    "#f59e0b",  # Warm Amber
    "#e11d48",  # Crimson Rose
    "#10b981",  # Emerald
    "#f97316",  # Vivid Orange
    "#475569",  # Cool Slate
    "#0284c7",  # Deep Cerulean
    "#84cc16",  # Olive Lime
    "#be123c",  # Deep Rose
]

# Crisp Inline Monochrome SVG Icons
ICON_SHIELD = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>'
ICON_ACTIVITY = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>'
ICON_LAYERS = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>'
ICON_ALERT = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
ICON_CHECK = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>'
ICON_TARGET = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>'
ICON_SLIDERS = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/></svg>'
ICON_DATABASE = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>'

# Vietnamese-Native Typography: Be Vietnam Pro (all prose & UI) + JetBrains Mono (pure numbers/code)
FONT_LINKS = """
<meta name="google" content="notranslate">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap">
"""

CUSTOM_CSS = """
<style>
:root {
    /* Midnight Cobalt & Cool Porcelain Palette (Zero Green Chrome, Zero Violet) */
    --bg-canvas: #f3f5f9;
    --bg-surface: #ffffff;
    --bg-inset: #ebeff6;
    --bg-rail: #0b1326;
    --bg-rail-elev: #13203d;
    --bg-rail-hover: rgba(255, 255, 255, 0.065);

    --ink: #0f172a;
    --ink-soft: #334155;
    --ink-muted: #64748b;
    --rail-ink: #f8fafc;
    --rail-soft: #cbd5e1;
    --rail-muted: #8295b0;

    --accent: #2563eb;
    --accent-hover: #1d4ed8;
    --accent-bright: #3b82f6;
    --accent-sky: #38bdf8;
    --accent-soft: #eff6ff;
    --accent-border: #bfdbfe;

    --cobalt: #0284c7;
    --cobalt-soft: #f0f9ff;

    --fraud: #e11d48;
    --fraud-bg: #fff1f2;
    --fraud-border: #fecdd3;

    --legit: #2563eb;
    --legit-bg: #eff6ff;
    --legit-border: #bfdbfe;

    --warn: #d97706;
    --warn-bg: #fffbeb;
    --warn-border: #fde68a;

    --line: rgba(15, 23, 42, 0.08);
    --line-strong: rgba(15, 23, 42, 0.14);
    --rail-line: rgba(248, 250, 252, 0.10);
    --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04);
    --shadow-card: 0 1px 3px rgba(15, 23, 42, 0.04), 0 10px 26px rgba(15, 23, 42, 0.035);
    --shadow-hover: 0 6px 20px rgba(37, 99, 235, 0.09);

    --font-sans: 'Be Vietnam Pro', system-ui, -apple-system, sans-serif;
    --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;

    --r-sm: 8px;
    --r-md: 10px;
    --r-lg: 14px;
    --r-pill: 999px;

    --m-out: 140ms;
    --m-press: 90ms;
    --m-ease: cubic-bezier(0.2, 0.8, 0.2, 1);
    --m-enter: cubic-bezier(0.22, 1, 0.36, 1);
}

/* Global Canvas & Typography */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    font-family: var(--font-sans) !important;
    color: var(--ink) !important;
    background-color: var(--bg-canvas) !important;
}

.mono-num, code, pre {
    font-family: var(--font-mono) !important;
    font-variant-numeric: tabular-nums !important;
}

/* Scrollbar */
::-webkit-scrollbar { width: 7px; height: 7px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(15, 23, 42, 0.18); border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: rgba(15, 23, 42, 0.34); }

/* Keep sidebar collapse control accessible while removing Streamlit chrome */
header[data-testid="stHeader"] {
    background: transparent !important;
    border-bottom: none !important;
}
#MainMenu, footer, .stDeployButton, [data-testid="stToolbar"], [data-testid="stDecoration"] {
    display: none !important;
}
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="collapsedControl"] button {
    background-color: var(--bg-rail) !important;
    color: var(--rail-ink) !important;
    border: 1px solid rgba(255, 255, 255, 0.15) !important;
    border-radius: var(--r-sm) !important;
    box-shadow: var(--shadow-card) !important;
}

/* Main Workspace Container */
[data-testid="stMain"] .block-container {
    max-width: 1320px !important;
    padding-top: 0.75rem !important;
    padding-bottom: 3rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
}

@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}

/* ================================================================
   DEEP MIDNIGHT NAVY SIDEBAR NAVIGATION RAIL
   ================================================================ */
section[data-testid="stSidebar"] {
    background: radial-gradient(120% 55% at 0% 0%, rgba(37, 99, 235, 0.16) 0%, transparent 60%),
                linear-gradient(180deg, #0b1326 0%, #0f1a33 55%, #091020 100%) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
    color: var(--rail-ink) !important;
}

section[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1.2rem !important;
    padding-left: 1.05rem !important;
    padding-right: 1.05rem !important;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div {
    font-family: var(--font-sans);
}

.rail-brand {
    display: flex;
    align-items: center;
    gap: 11px;
    padding-bottom: 16px;
    border-bottom: 1px solid var(--rail-line);
    margin-bottom: 14px;
}

.rail-logo {
    width: 34px;
    height: 34px;
    border-radius: 9px;
    background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #ffffff;
    box-shadow: 0 3px 12px rgba(37, 99, 235, 0.42);
    flex-shrink: 0;
}

.rail-title {
    font-size: 15px;
    font-weight: 700;
    color: var(--rail-ink);
    letter-spacing: -0.015em;
    line-height: 1.2;
}

.rail-sub {
    font-size: 11.5px;
    color: var(--rail-muted);
    margin-top: 2px;
}

.rail-heading {
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--rail-muted);
    margin-top: 14px;
    margin-bottom: 7px;
}

/* Sidebar Workspace Navigation Radio */
.st-key-main_nav_tab [data-testid="stRadio"] > div {
    display: flex !important;
    flex-direction: column !important;
    gap: 5px !important;
}

.st-key-main_nav_tab [data-testid="stRadio"] label {
    width: 100% !important;
    background-color: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 9px !important;
    padding: 9px 12px !important;
    margin: 0 !important;
    cursor: pointer !important;
    transition: background-color var(--m-out) var(--m-ease), border-color var(--m-out) var(--m-ease) !important;
}

.st-key-main_nav_tab [data-testid="stRadio"] label > div:first-child {
    display: none !important;
}

.st-key-main_nav_tab [data-testid="stRadio"] label p {
    font-family: var(--font-sans) !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    color: var(--rail-soft) !important;
    margin: 0 !important;
}

.st-key-main_nav_tab [data-testid="stRadio"] label:hover {
    background-color: var(--bg-rail-hover) !important;
}

.st-key-main_nav_tab [data-testid="stRadio"] label:hover p {
    color: var(--rail-ink) !important;
}

.st-key-main_nav_tab [data-testid="stRadio"] label:has(input:checked) {
    background: linear-gradient(90deg, rgba(59, 130, 246, 0.24) 0%, rgba(56, 189, 248, 0.08) 100%) !important;
    border: 1px solid rgba(96, 165, 250, 0.38) !important;
}

.st-key-main_nav_tab [data-testid="stRadio"] label:has(input:checked) p {
    color: #ffffff !important;
    font-weight: 600 !important;
}

/* Sidebar Champion Card */
.rail-champ {
    background-color: rgba(255, 255, 255, 0.045);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 11px;
    padding: 13px;
    margin-top: 16px;
    margin-bottom: 12px;
}

.rail-champ-eyebrow {
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.07em;
    color: var(--accent-sky);
    margin-bottom: 4px;
}

.rail-champ-name {
    font-size: 14px;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 10px;
}

.rail-champ-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 6px;
    border-top: 1px solid var(--rail-line);
    padding-top: 9px;
}

.rcg-lbl {
    font-size: 10.5px;
    color: var(--rail-muted);
}

.rcg-val {
    font-family: var(--font-mono) !important;
    font-size: 12.5px;
    font-weight: 600;
    color: #ffffff;
    margin-top: 2px;
}

/* Sidebar Spec List (Vietnamese-safe font, numeric-only mono) */
.rail-kv {
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
    margin-bottom: 6px;
    border: none !important;
}
.rail-kv tr {
    border-bottom: 1px solid var(--rail-line) !important;
}
.rail-kv tr:last-child { border-bottom: none !important; }
.rail-kv td {
    padding: 6.5px 0 !important;
    border: none !important;
}
.rail-kv-k { color: var(--rail-muted); }
.rail-kv-v {
    color: var(--rail-ink);
    text-align: right;
    font-weight: 500;
    white-space: nowrap;
}
.rail-kv-num {
    font-family: var(--font-mono) !important;
    font-variant-numeric: tabular-nums;
    font-size: 12px;
}

.dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    margin-right: 6px;
    vertical-align: middle;
}
.dot--ok { background-color: #38bdf8; }
.dot--warn { background-color: #fbbf24; }
.dot--fraud { background-color: #e11d48; }
.dot--legit { background-color: #2563eb; }

/* ================================================================
   COMPACT TOP COMMAND BAR (SINGLE 52px STRIP — ZERO BLOAT)
   ================================================================ */
.cmd-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    padding-bottom: 12px;
    margin-bottom: 16px;
    border-bottom: 1px solid var(--line-strong);
}

.cmd-crumb {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 13px;
    color: var(--ink-muted);
}

.cmd-crumb-brand {
    font-weight: 700;
    color: var(--ink);
}

.cmd-crumb-page {
    font-weight: 600;
    color: var(--accent);
}

.cmd-pills {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}

.pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    font-weight: 600;
    padding: 5px 11px;
    border-radius: var(--r-pill);
    background-color: var(--bg-surface);
    border: 1px solid var(--line-strong);
    color: var(--ink-soft);
    box-shadow: var(--shadow-sm);
}

.pill--accent {
    background-color: var(--accent-soft);
    border-color: var(--accent-border);
    color: var(--accent);
}

.pill--live {
    background-color: var(--accent-soft);
    border-color: var(--accent-border);
    color: var(--accent);
}

.dot--pulse {
    position: relative;
}
.dot--pulse::after {
    content: "";
    position: absolute;
    inset: -3px;
    border-radius: 50%;
    border: 1.5px solid #3b82f6;
    animation: liveRing 2.4s ease-out infinite;
}
@keyframes liveRing {
    0% { transform: scale(0.8); opacity: 0.75; }
    100% { transform: scale(1.9); opacity: 0; }
}

.pill--warn {
    background-color: var(--warn-bg);
    border-color: var(--warn-border);
    color: var(--warn);
}

/* ================================================================
   EXECUTIVE HERO BANNER (MIDNIGHT NAVY & AZURE MESH)
   ================================================================ */
.hero-banner {
    background: radial-gradient(75% 150% at 94% 0%, rgba(56, 189, 248, 0.28) 0%, transparent 56%),
                radial-gradient(50% 120% at 10% 100%, rgba(37, 99, 235, 0.22) 0%, transparent 55%),
                linear-gradient(125deg, #0b1326 0%, #111f3f 56%, #162b57 100%);
    border: 1px solid rgba(147, 197, 253, 0.16);
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 18px;
    color: #f8fafc;
    display: grid;
    grid-template-columns: 1.55fr 1fr;
    gap: 24px;
    align-items: center;
    box-shadow: 0 12px 32px rgba(11, 19, 38, 0.16);
    animation: fadeSlideUp 520ms var(--m-enter) both;
}

.hero-tag {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.06em;
    color: #7dd3fc;
    background-color: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(125, 211, 252, 0.30);
    padding: 4px 10px;
    border-radius: var(--r-pill);
    margin-bottom: 10px;
}

.hero-title {
    font-size: clamp(20px, 1.35vw + 13px, 26px) !important;
    font-weight: 700 !important;
    letter-spacing: -0.025em !important;
    line-height: 1.26 !important;
    color: #ffffff !important;
    margin: 0 0 8px 0 !important;
}

.hero-desc {
    font-size: 13.5px;
    line-height: 1.6;
    color: #cbd5e1;
    max-width: 64ch;
    margin: 0;
}

.paradox-glass {
    background-color: rgba(255, 255, 255, 0.065);
    border: 1px solid rgba(148, 163, 184, 0.20);
    border-radius: 12px;
    padding: 15px 17px;
}

.pg-head {
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 12.5px;
    font-weight: 600;
    color: #fda4af;
    margin-bottom: 10px;
}

.pg-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-bottom: 10px;
}

.pg-box {
    background-color: rgba(8, 15, 32, 0.52);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 8px;
    padding: 9px 11px;
}

.pg-lbl {
    font-size: 11px;
    color: #94a3b8;
}

.pg-val {
    font-family: var(--font-mono) !important;
    font-size: 19px;
    font-weight: 700;
    margin-top: 2px;
}

.pg-note {
    font-size: 12px;
    line-height: 1.5;
    color: #cbd5e1;
}

/* ================================================================
   PAGE HEADERS & KPI CARD GRID
   ================================================================ */
.page-head {
    margin-bottom: 16px;
    animation: fadeSlideUp 420ms var(--m-enter) both;
}

.page-eyebrow {
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: var(--accent);
    margin-bottom: 3px;
}

.page-title {
    font-size: 22px !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em !important;
    color: var(--ink) !important;
    margin: 0 !important;
    line-height: 1.28 !important;
}

.page-desc {
    font-size: 13.5px;
    color: var(--ink-soft);
    line-height: 1.55;
    margin-top: 4px;
    margin-bottom: 0;
    max-width: 72ch;
}

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-bottom: 18px;
}

.kpi-card {
    background-color: var(--bg-surface);
    border: 1px solid var(--line);
    border-radius: var(--r-lg);
    padding: 16px 18px;
    box-shadow: var(--shadow-card);
    transition: transform var(--m-out) var(--m-ease), box-shadow var(--m-out) var(--m-ease), border-color var(--m-out) var(--m-ease);
}

.kpi-card:hover {
    transform: translateY(-2px);
    box-shadow: var(--shadow-hover);
    border-color: var(--accent-border);
}

.kpi-card--featured {
    background: linear-gradient(135deg, #0b1326 0%, #162b57 100%);
    border-color: #1e3a73;
    color: #ffffff;
}

.kpi-card--featured .kpi-lbl { color: #94a3b8; }
.kpi-card--featured .kpi-sub { color: #cbd5e1; }

.kpi-card--alert {
    border-color: var(--fraud-border);
    background: linear-gradient(180deg, #ffffff 0%, #fff7f8 100%);
}

.kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
}

.kpi-lbl {
    font-size: 12.5px;
    font-weight: 600;
    color: var(--ink-muted);
}

.kpi-icon {
    width: 30px;
    height: 30px;
    border-radius: 8px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background-color: var(--accent-soft);
    color: var(--accent);
}

.kpi-icon--legit { background-color: var(--legit-bg); color: var(--legit); }
.kpi-icon--fraud { background-color: var(--fraud-bg); color: var(--fraud); }
.kpi-icon--warn { background-color: var(--warn-bg); color: var(--warn); }
.kpi-icon--cobalt { background-color: var(--cobalt-soft); color: var(--cobalt); }
.kpi-icon--dark { background-color: rgba(56, 189, 248, 0.18); color: #7dd3fc; }

.kpi-val {
    font-family: var(--font-mono) !important;
    font-variant-numeric: tabular-nums;
    font-size: 25px;
    font-weight: 700;
    color: var(--ink);
    line-height: 1.15;
    letter-spacing: -0.025em;
}

.kpi-sub {
    font-size: 12px;
    color: var(--ink-muted);
    margin-top: 6px;
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 5px;
}

.delta-pill {
    display: inline-flex;
    align-items: center;
    font-family: var(--font-mono) !important;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: var(--r-pill);
    background-color: var(--legit-bg);
    color: var(--legit);
    border: 1px solid var(--legit-border);
}

/* ================================================================
   MAIN WORKSPACE CARDS (EXPLICIT st-key-card_* ONLY — ZERO DOUBLE BOXES!)
   ================================================================ */
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stMainBlockContainer"],
[data-testid="stMainBlockContainer"] > div {
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

[data-testid="stMain"] [class*="st-key-card_"] {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--line) !important;
    border-radius: var(--r-lg) !important;
    box-shadow: var(--shadow-card) !important;
    padding: 18px 20px !important;
    transition: border-color var(--m-out) var(--m-ease), box-shadow var(--m-out) var(--m-ease);
}

[data-testid="stMain"] [class*="st-key-card_"]:hover {
    border-color: var(--line-strong) !important;
}

.card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    padding-bottom: 10px;
    margin-bottom: 12px;
    border-bottom: 1px solid var(--line);
}

.card-title {
    font-size: 14px;
    font-weight: 700;
    color: var(--ink);
    white-space: nowrap;
}

.card-sub {
    font-size: 11.5px;
    color: var(--ink-muted);
    text-align: right;
    white-space: nowrap;
}

/* Callout Banner */
.callout {
    display: flex;
    align-items: flex-start;
    gap: 11px;
    background-color: var(--bg-surface);
    border: 1px solid var(--line-strong);
    border-left: 3.5px solid var(--accent);
    border-radius: var(--r-md);
    padding: 12px 15px;
    margin-bottom: 14px;
    box-shadow: var(--shadow-sm);
}
.callout--warn { border-left-color: var(--warn); background-color: var(--warn-bg); }
.callout-ic { color: var(--accent); margin-top: 2px; flex-shrink: 0; }
.callout--warn .callout-ic { color: var(--warn); }
.callout-t { font-size: 13.5px; font-weight: 700; color: var(--ink); margin-bottom: 2px; }
.callout-b { font-size: 13px; color: var(--ink-soft); line-height: 1.5; }

/* ================================================================
   PIPELINE STEPPER DIAGRAM
   ================================================================ */
.pipe-card {
    background-color: var(--bg-surface);
    background-image: radial-gradient(circle at 1px 1px, rgba(15, 23, 42, 0.065) 1px, transparent 0);
    background-size: 18px 18px;
    border: 1px solid var(--line);
    border-radius: var(--r-lg);
    box-shadow: var(--shadow-card);
    padding: 16px 20px;
    margin-bottom: 18px;
}

.pipe-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-bottom: 13px;
    flex-wrap: wrap;
}

.pipe-title { font-size: 14px; font-weight: 700; color: var(--ink); }
.pipe-meta { font-family: var(--font-mono) !important; font-size: 11.5px; color: var(--ink-muted); }

.pipe-flow {
    display: grid;
    grid-template-columns: 1fr 38px 1fr 38px 1fr 38px 1fr;
    align-items: center;
}

.pipe-node {
    background-color: var(--bg-surface);
    border: 1px solid var(--line-strong);
    border-radius: var(--r-md);
    padding: 12px 14px;
    box-shadow: var(--shadow-sm);
    transition: transform var(--m-out) var(--m-ease), border-color var(--m-out) var(--m-ease);
}

.pipe-node:hover {
    transform: translateY(-2px);
    border-color: var(--accent);
}

.pipe-node--hi {
    background: linear-gradient(135deg, #0b1326 0%, #162b57 100%);
    border-color: #3b82f6;
    color: #ffffff;
}

.pipe-node-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 6px;
}

.pipe-step {
    font-family: var(--font-mono) !important;
    font-size: 10.5px;
    font-weight: 700;
    color: var(--accent);
    background-color: var(--accent-soft);
    border: 1px solid var(--accent-border);
    border-radius: 5px;
    padding: 1px 6px;
}

.pipe-node--hi .pipe-step {
    color: #0b1326;
    background-color: #7dd3fc;
    border-color: #7dd3fc;
}

.pipe-ic { color: var(--ink-muted); }
.pipe-node--hi .pipe-ic { color: #7dd3fc; }

.pipe-n-title { font-size: 13.5px; font-weight: 700; color: var(--ink); margin-bottom: 2px; }
.pipe-node--hi .pipe-n-title { color: #ffffff; }

.pipe-n-meta { font-family: var(--font-mono) !important; font-size: 11px; color: var(--ink-muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pipe-node--hi .pipe-n-meta { color: #cbd5e1; }

.pipe-conn {
    position: relative;
    height: 2px;
    background-color: var(--line-strong);
    overflow: hidden;
}

.pipe-conn::after {
    content: "";
    position: absolute;
    inset: 0 auto 0 -40%;
    width: 46%;
    background: linear-gradient(90deg, transparent, #2563eb, transparent);
    animation: pipePulse 3.2s linear infinite;
}
.pipe-conn--2::after { animation-delay: 0.45s; }
.pipe-conn--3::after { animation-delay: 0.9s; }

@keyframes pipePulse {
    from { transform: translateX(0); }
    to { transform: translateX(320%); }
}

/* ================================================================
   SEGMENTED CONTROLS & SUB-TABS
   ================================================================ */
.st-key-inf_submode [data-testid="stRadio"] > div,
.st-key-eda_filter_choice [data-testid="stRadio"] > div,
.st-key-batch_filter_status [data-testid="stRadio"] > div {
    display: inline-flex !important;
    flex-direction: row !important;
    flex-wrap: wrap !important;
    gap: 4px !important;
    background-color: var(--bg-inset) !important;
    border: 1px solid var(--line-strong) !important;
    border-radius: 10px !important;
    padding: 4px !important;
    margin-bottom: 12px !important;
}

.st-key-inf_submode [data-testid="stRadio"] label,
.st-key-eda_filter_choice [data-testid="stRadio"] label,
.st-key-batch_filter_status [data-testid="stRadio"] label {
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 7px !important;
    padding: 6px 14px !important;
    margin: 0 !important;
    cursor: pointer !important;
    transition: all var(--m-out) var(--m-ease) !important;
}

.st-key-inf_submode [data-testid="stRadio"] label > div:first-child,
.st-key-eda_filter_choice [data-testid="stRadio"] label > div:first-child,
.st-key-batch_filter_status [data-testid="stRadio"] label > div:first-child {
    display: none !important;
}

.st-key-inf_submode [data-testid="stRadio"] label p,
.st-key-eda_filter_choice [data-testid="stRadio"] label p,
.st-key-batch_filter_status [data-testid="stRadio"] label p {
    font-family: var(--font-sans) !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    color: var(--ink-muted) !important;
    margin: 0 !important;
}

.st-key-inf_submode [data-testid="stRadio"] label:has(input:checked),
.st-key-eda_filter_choice [data-testid="stRadio"] label:has(input:checked),
.st-key-batch_filter_status [data-testid="stRadio"] label:has(input:checked) {
    background-color: var(--bg-surface) !important;
    border-color: var(--line-strong) !important;
    box-shadow: var(--shadow-sm) !important;
}

.st-key-inf_submode [data-testid="stRadio"] label:has(input:checked) p,
.st-key-eda_filter_choice [data-testid="stRadio"] label:has(input:checked) p,
.st-key-batch_filter_status [data-testid="stRadio"] label:has(input:checked) p {
    color: var(--accent) !important;
    font-weight: 700 !important;
}

/* Sub-Tabs (st.tabs) */
.stTabs [data-baseweb="tab-list"] {
    background-color: var(--bg-inset) !important;
    border: 1px solid var(--line) !important;
    border-radius: 11px !important;
    padding: 4px !important;
    gap: 6px !important;
    margin-bottom: 18px !important;
}

.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 8px !important;
    color: var(--ink-muted) !important;
    font-family: var(--font-sans) !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    padding: 8px 14px !important;
    transition: all var(--m-out) var(--m-ease) !important;
}

.stTabs [data-baseweb="tab"]:hover { color: var(--ink) !important; }

.stTabs [aria-selected="true"] {
    background-color: var(--bg-surface) !important;
    color: var(--accent) !important;
    border-color: var(--line-strong) !important;
    box-shadow: var(--shadow-sm) !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    display: none !important;
}

/* ================================================================
   CONFUSION MATRIX & RISK ASSESSMENT GAUGE CARD
   ================================================================ */
.cm-grid {
    display: grid;
    grid-template-columns: 96px 1fr 1fr;
    gap: 8px;
    background-color: var(--bg-inset);
    border: 1px solid var(--line);
    border-radius: var(--r-md);
    padding: 14px;
}

.cm-axis-h {
    font-size: 12px;
    font-weight: 600;
    color: var(--ink-muted);
    text-align: center;
    padding: 4px;
}

.cm-axis-r {
    font-size: 12px;
    font-weight: 600;
    color: var(--ink-muted);
    display: flex;
    align-items: center;
    justify-content: flex-end;
    text-align: right;
    padding-right: 8px;
}

.cm-cell {
    border-radius: 9px;
    padding: 14px 10px;
    border: 1px solid var(--line);
    text-align: center;
    background-color: var(--bg-surface);
    transition: transform var(--m-out) var(--m-ease);
}
.cm-cell:hover { transform: translateY(-2px); }
.cm-cell--good { background-color: var(--legit-bg); border-color: var(--legit-border); }
.cm-cell--bad { background-color: var(--fraud-bg); border-color: var(--fraud-border); }
.cm-cell--warn { background-color: var(--warn-bg); border-color: var(--warn-border); }

.cm-val { font-family: var(--font-mono) !important; font-size: 22px; font-weight: 700; color: var(--ink); }
.cm-rate { font-family: var(--font-mono) !important; font-size: 11.5px; color: var(--ink-soft); margin-top: 2px; }
.cm-tag { font-size: 11.5px; color: var(--ink-muted); margin-top: 3px; }

.cm-mini-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-top: 10px;
}
.cm-mini {
    background-color: var(--bg-inset);
    border: 1px solid var(--line);
    border-radius: var(--r-sm);
    padding: 8px 10px;
}
.cm-mini-l { font-size: 11px; font-weight: 600; color: var(--ink-muted); }
.cm-mini-v { font-family: var(--font-mono) !important; font-size: 14px; font-weight: 700; color: var(--ink); margin-top: 2px; }

/* Live Inference Verdict Card with SVG Semicircular Gauge */
.verdict-card {
    background-color: var(--bg-surface);
    border: 1px solid var(--line);
    border-radius: var(--r-lg);
    box-shadow: var(--shadow-card);
    padding: 20px 22px;
    margin-bottom: 14px;
}

.verdict-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 12px;
    margin-bottom: 12px;
    border-bottom: 1px solid var(--line);
}

.v-badge {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 12px;
    font-weight: 700;
    padding: 5px 12px;
    border-radius: var(--r-pill);
}
.v-badge--fraud { background-color: var(--fraud-bg); color: var(--fraud); border: 1px solid var(--fraud-border); }
.v-badge--warn { background-color: var(--warn-bg); color: var(--warn); border: 1px solid var(--warn-border); }
.v-badge--legit { background-color: var(--legit-bg); color: var(--legit); border: 1px solid var(--legit-border); }

.gauge-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    margin: 4px 0 12px 0;
}

.v-kv {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    margin-bottom: 10px;
    border: none !important;
}
.v-kv tr { border-bottom: 1px solid var(--line) !important; }
.v-kv tr:last-child { border-bottom: none !important; }
.v-kv td { padding: 7px 0 !important; border: none !important; }
.v-kv-k { color: var(--ink-muted); }
.v-kv-v { text-align: right; font-family: var(--font-mono) !important; font-weight: 600; color: var(--ink); }

.v-directive {
    background-color: var(--bg-inset);
    border-radius: var(--r-sm);
    padding: 11px 13px;
    font-size: 13px;
    line-height: 1.55;
    color: var(--ink-soft);
}

/* Figure Frame */
.fig-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background-color: var(--bg-inset);
    border: 1px solid var(--line);
    border-bottom: none;
    border-radius: var(--r-sm) var(--r-sm) 0 0;
    padding: 7px 12px;
}
.fig-bar-t { font-size: 12.5px; font-weight: 600; color: var(--ink); }
.fig-bar-m { font-family: var(--font-mono) !important; font-size: 11px; color: var(--ink-muted); }
.fig-body {
    background-color: #ffffff;
    border: 1px solid var(--line);
    border-radius: 0 0 var(--r-sm) var(--r-sm);
    padding: 8px;
}

/* Altair Tooltips */
#vg-tooltip-element {
    background-color: #0b1326 !important;
    color: #f8fafc !important;
    border: 1px solid rgba(125, 211, 252, 0.28) !important;
    border-radius: 8px !important;
    font-family: var(--font-sans) !important;
    box-shadow: 0 10px 26px rgba(11, 19, 38, 0.25) !important;
}
#vg-tooltip-element table td.key { color: #94a3b8 !important; }
#vg-tooltip-element table td.value { color: #ffffff !important; font-family: var(--font-mono) !important; font-weight: 600 !important; }

/* Native Streamlit Controls */
.stButton > button, .stDownloadButton > button {
    background-color: var(--bg-surface) !important;
    color: var(--ink) !important;
    border: 1px solid var(--line-strong) !important;
    border-radius: var(--r-sm) !important;
    font-family: var(--font-sans) !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    min-height: 40px !important;
    padding: 8px 14px !important;
    box-shadow: var(--shadow-sm) !important;
    transition: all var(--m-out) var(--m-ease) !important;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    background-color: var(--bg-inset) !important;
    border-color: var(--accent) !important;
    color: var(--accent) !important;
    transform: translateY(-1px);
}

.stButton > button:active, .stDownloadButton > button:active {
    transform: translateY(1px) scale(0.985) !important;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%) !important;
    color: #ffffff !important;
    border: 1px solid #2563eb !important;
    box-shadow: 0 2px 10px rgba(37, 99, 235, 0.28) !important;
}

.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #1d4ed8 0%, #1e40af 100%) !important;
    color: #ffffff !important;
    border-color: #1d4ed8 !important;
}

.stNumberInput input, .stTextInput input, .stSelectbox [data-baseweb="select"] > div {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--line-strong) !important;
    border-radius: var(--r-sm) !important;
    color: var(--ink) !important;
    font-family: var(--font-mono) !important;
    font-size: 13px !important;
}

.stNumberInput input:focus, .stTextInput input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.16) !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--line) !important;
    border-radius: var(--r-md) !important;
    overflow: hidden !important;
}

[data-testid="stExpander"] {
    border: 1px solid var(--line) !important;
    border-radius: var(--r-md) !important;
    background-color: var(--bg-surface) !important;
}

[data-testid="stFileUploader"] {
    border: 1.5px dashed var(--line-strong) !important;
    border-radius: var(--r-md) !important;
    padding: 12px !important;
    background-color: var(--bg-inset) !important;
}

/* Responsive */
@media (max-width: 1024px) {
    .hero-banner { grid-template-columns: 1fr; }
    .kpi-grid { grid-template-columns: repeat(2, 1fr); }
    .pipe-flow { grid-template-columns: 1fr; gap: 8px; }
    .pipe-conn { width: 2px; height: 16px; margin: 0 auto; }
    .pipe-conn::after { display: none; }
}

@media (max-width: 640px) {
    .kpi-grid, .cm-mini-row { grid-template-columns: 1fr; }
}

@media (prefers-reduced-motion: reduce) {
    .hero-banner, .page-head, .pipe-conn::after, .dot--pulse::after { animation: none !important; }
    .kpi-card:hover, .pipe-node:hover, .cm-cell:hover, .stButton > button:hover { transform: none !important; }
}
</style>
"""

st.html(FONT_LINKS)
st.html(CUSTOM_CSS)


def render_html(markup: str) -> None:
    """Render HTML cleanly with notranslate protection and zero CommonMark code-block pitfalls."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(f'<div class="notranslate" translate="no">{compact}</div>', unsafe_allow_html=True)


def card_box(key: str):
    """Create a pure-white elevated Cobalt Fintech card without nested double borders."""
    return st.container(border=False, key=f"card_{key}")


def render_page_head(eyebrow: str, title: str, desc: str) -> None:
    """Render compact page section heading."""
    render_html(
        f"""
        <div class="page-head">
            <div class="page-eyebrow">{eyebrow}</div>
            <h2 class="page-title">{title}</h2>
            <p class="page-desc">{desc}</p>
        </div>
        """
    )


def render_card_head(title: str, sub: str = "") -> None:
    """Render crisp card header row."""
    render_html(
        f"""
        <div class="card-head">
            <span class="card-title">{title}</span>
            <span class="card-sub">{sub}</span>
        </div>
        """
    )


def render_callout(title: str, body: str, variant: str = "info", icon_svg: str = ICON_ACTIVITY) -> None:
    """Render clean callout banner."""
    cls = "callout callout--warn" if variant == "warn" else "callout"
    render_html(
        f"""
        <div class="{cls}">
            <div class="callout-ic">{icon_svg}</div>
            <div>
                <div class="callout-t">{title}</div>
                <div class="callout-b">{body}</div>
            </div>
        </div>
        """
    )


def render_figure_stage(img_path: Path, title: str, caption: str = "") -> None:
    """Render high-DPI thesis PNG cleanly inside a framed daylight stage."""
    if not img_path.exists():
        render_callout("Chưa có hình ảnh tĩnh", f"Không tìm thấy tệp `{img_path.name}`.", variant="warn", icon_svg=ICON_ALERT)
        return
    render_html(
        f"""
        <div class="fig-bar">
            <span class="fig-bar-t">{title}</span>
            <span class="fig-bar-m">{caption}</span>
        </div>
        """
    )
    st.markdown('<div class="fig-body">', unsafe_allow_html=True)
    st.image(str(img_path), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


def style_altair(chart: alt.Chart, height: int = 240) -> alt.Chart:
    """Apply consistent Midnight Cobalt Daylight styling with clean padding and horizontal labels."""
    return (
        chart.properties(height=height, padding={"top": 12, "right": 18, "bottom": 6, "left": 6})
        .configure(background="transparent")
        .configure_axis(
            gridColor="#e2e8f0",
            labelColor="#475569",
            titleColor="#0f172a",
            labelFont="Be Vietnam Pro, sans-serif",
            titleFont="Be Vietnam Pro, sans-serif",
            labelFontSize=11.5,
            titleFontSize=12,
            labelLimit=195,
            titlePadding=10,
            labelPadding=6,
            domainColor="#cbd5e1",
            tickColor="#cbd5e1",
        )
        .configure_legend(
            labelColor="#334155",
            titleColor="#0f172a",
            labelFont="Be Vietnam Pro, sans-serif",
            titleFont="Be Vietnam Pro, sans-serif",
            labelFontSize=11,
            titleFontSize=11.5,
            labelLimit=165,
            orient="top",
            padding=4,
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
    return pd.read_csv(path_str)


@st.cache_data
def _read_json_cached(path_str: str, mtime: float) -> dict:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


@st.cache_data
def get_dataset() -> pd.DataFrame:
    return load_raw_data(n_samples=DATASET_SAMPLE_SIZE, auto_generate_mock=True)


@st.cache_resource
def load_artifacts():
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
    if not METRICS_SUMMARY_FILE.exists():
        return None, None
    try:
        return _get_best_model_summary_cached(
            str(METRICS_SUMMARY_FILE), _file_mtime(METRICS_SUMMARY_FILE)
        )
    except Exception:
        return None, None


def get_recommended_threshold() -> float:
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
    normal_df = _df[_df[TARGET_COL] == 0].drop(columns=[TARGET_COL])
    scaled_norm = _preprocessor.transform(normal_df)
    return scaled_norm.mean(axis=0), scaled_norm.std(axis=0).replace(0.0, 1.0)


def _compute_local_risk_drivers(df: pd.DataFrame, preprocessor, model, tx_scaled: pd.DataFrame) -> pd.DataFrame:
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


def render_command_bar(active_tab: str, model_ready: bool, best_row, n_total: int, fraud_pct: float):
    """Render single compact 52px top command bar on all pages."""
    champ_name = str(best_row.get("resampler_display", best_row["model"])) if best_row is not None else "Chưa huấn luyện"
    best_pr = f"{best_row['pr_auc']:.4f}" if best_row is not None else "—"
    status_cls = "pill--live" if model_ready else "pill--warn"
    status_dot = "dot--ok dot--pulse" if model_ready else "dot--warn"
    status_txt = "Mô hình sẵn sàng" if model_ready else "Chưa nạp mô hình"

    render_html(
        f"""
        <div class="cmd-bar">
            <div class="cmd-crumb">
                <span class="cmd-crumb-brand">Imbalance Lab</span>
                <span>/</span>
                <span class="cmd-crumb-page">{active_tab}</span>
            </div>
            <div class="cmd-pills">
                <span class="pill"><span class="mono-num">{n_total:,}</span> giao dịch · <span class="mono-num" style="color: var(--fraud);">{fraud_pct:.3f}%</span> Fraud</span>
                <span class="pill pill--accent">Champion: {champ_name} · PR-AUC <span class="mono-num">{best_pr}</span></span>
                <span class="pill {status_cls}"><span class="dot {status_dot}"></span>{status_txt}</span>
            </div>
        </div>
        """
    )


def render_sidebar_navigation(df: pd.DataFrame, model_ready: bool, best_row) -> str:
    """Render Deep Pine-Obsidian left navigation rail with live champion telemetry."""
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

    def _st_html(ok: bool, ok_text: str, miss_text: str) -> str:
        dot = "dot--ok" if ok else "dot--warn"
        txt = ok_text if ok else miss_text
        return f'<span class="dot {dot}"></span>{txt}'

    tab_options = [
        "01 · Tổng quan & EDA",
        "02 · Benchmark Imbalanced-learn",
        "03 · Phân tích chuyên sâu",
        "04 · Chấm điểm Live & Batch",
    ]

    with st.sidebar:
        render_html(
            f"""
            <div class="rail-brand">
                <div class="rail-logo">{ICON_SHIELD}</div>
                <div>
                    <div class="rail-title">Imbalance Lab</div>
                    <div class="rail-sub">Fraud Risk Intelligence</div>
                </div>
            </div>
            <div class="rail-heading">Điều hướng Workspace</div>
            """
        )

        active_tab = st.radio(
            "Điều hướng:",
            tab_options,
            label_visibility="collapsed",
            key="main_nav_tab",
        )

        render_html(
            f"""
            <div class="rail-champ">
                <div class="rail-champ-eyebrow">CHAMPION PIPELINE · {eval_mode_label.upper()}</div>
                <div class="rail-champ-name">{champ_name}</div>
                <div class="rail-champ-grid">
                    <div>
                        <div class="rcg-lbl">PR-AUC</div>
                        <div class="rcg-val" style="color: #60a5fa;">{best_pr_auc}</div>
                    </div>
                    <div>
                        <div class="rcg-lbl">F1-Score</div>
                        <div class="rcg-val">{best_f1}</div>
                    </div>
                    <div>
                        <div class="rcg-lbl">Ngưỡng</div>
                        <div class="rcg-val" style="color: #7dd3fc;">{rec_th:.2f}</div>
                    </div>
                </div>
            </div>
            <div class="rail-heading">Đặc trưng dữ liệu</div>
            <table class="rail-kv">
                <tr><td class="rail-kv-k">Tổng giao dịch</td><td class="rail-kv-v rail-kv-num">{n_total:,}</td></tr>
                <tr><td class="rail-kv-k">Gian lận (Class 1)</td><td class="rail-kv-v rail-kv-num" style="color: #fca5a5;">{n_fraud:,} ({fraud_pct:.3f}%)</td></tr>
                <tr><td class="rail-kv-k">Mô hình cố định</td><td class="rail-kv-v">Random Forest</td></tr>
                <tr><td class="rail-kv-k">Chống rò rỉ</td><td class="rail-kv-v">In-Fold Fit Only</td></tr>
            </table>
            <div class="rail-heading">Trạng thái Artifacts</div>
            <table class="rail-kv">
                <tr><td class="rail-kv-k">Dữ liệu thô</td><td class="rail-kv-v">{_st_html(has_data, "Sẵn sàng", "Thiếu file")}</td></tr>
                <tr><td class="rail-kv-k">Pipeline dự báo</td><td class="rail-kv-v">{_st_html(model_ready, "Đã nạp", "Chưa nạp")}</td></tr>
                <tr><td class="rail-kv-k">Bảng đối chiếu</td><td class="rail-kv-v">{_st_html(has_metrics, "Đã lưu", "Chưa có")}</td></tr>
                <tr><td class="rail-kv-k">Khảo sát tỷ lệ</td><td class="rail-kv-v">{_st_html(has_ratio_study, "Đã lưu", "Chưa chạy")}</td></tr>
            </table>
            """
        )

    return active_tab


def render_pipeline_diagram():
    """Render horizontal 4-step pipeline stepper with subtle teal comet pulses."""
    render_html(
        f"""
        <div class="pipe-card">
            <div class="pipe-head">
                <span class="pipe-title">Luồng xử lý mất cân bằng chống rò rỉ (In-Fold ImbPipeline)</span>
                <span class="pipe-meta">Stratified K-Fold → RobustScaler → Imbalanced-learn → Fixed Random Forest</span>
            </div>
            <div class="pipe-flow">
                <div class="pipe-node">
                    <div class="pipe-node-top">
                        <span class="pipe-step">01</span>
                        <span class="pipe-ic">{ICON_DATABASE}</span>
                    </div>
                    <div class="pipe-n-title">Dữ liệu lệch 1:570</div>
                    <div class="pipe-n-meta">35 Fraud / 19,965 Normal</div>
                </div>
                <div class="pipe-conn"></div>
                <div class="pipe-node">
                    <div class="pipe-node-top">
                        <span class="pipe-step">02</span>
                        <span class="pipe-ic">{ICON_SLIDERS}</span>
                    </div>
                    <div class="pipe-n-title">RobustScaler (In-Fold)</div>
                    <div class="pipe-n-meta">Fit riêng trên Train Fold</div>
                </div>
                <div class="pipe-conn pipe-conn--2"></div>
                <div class="pipe-node pipe-node--hi">
                    <div class="pipe-node-top">
                        <span class="pipe-step">03</span>
                        <span class="pipe-ic">{ICON_LAYERS}</span>
                    </div>
                    <div class="pipe-n-title">Imbalanced-learn</div>
                    <div class="pipe-n-meta">RUS / SMOTE / ADASYN / Tomek</div>
                </div>
                <div class="pipe-conn pipe-conn--3"></div>
                <div class="pipe-node">
                    <div class="pipe-node-top">
                        <span class="pipe-step">04</span>
                        <span class="pipe-ic">{ICON_TARGET}</span>
                    </div>
                    <div class="pipe-n-title">Mô hình cố định</div>
                    <div class="pipe-n-meta">Random Forest (100 trees)</div>
                </div>
            </div>
        </div>
        """
    )


def render_confusion_matrix_html(row: pd.Series):
    """Render crisp daylight 2x2 confusion matrix with rates and mini-metrics strip."""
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
            <div class="cm-axis-h">Dự báo: Bình thường</div>
            <div class="cm-axis-h">Dự báo: Gian lận</div>
            <div class="cm-axis-r">Thực tế:<br>Bình thường</div>
            <div class="cm-cell">
                <div class="cm-val">{tn:,}</div>
                <div class="cm-rate">TNR {tnr_pct:.2f}%</div>
                <div class="cm-tag">True Negative (TN)</div>
            </div>
            <div class="cm-cell cm-cell--warn">
                <div class="cm-val" style="color: var(--warn);">{fp:,}</div>
                <div class="cm-rate">FPR {fpr_pct:.2f}%</div>
                <div class="cm-tag">False Positive (FP)</div>
            </div>
            <div class="cm-axis-r">Thực tế:<br>Gian lận</div>
            <div class="cm-cell cm-cell--bad">
                <div class="cm-val" style="color: var(--fraud);">{fn:,}</div>
                <div class="cm-rate">FNR {fnr_pct:.1f}%</div>
                <div class="cm-tag">False Negative (FN)</div>
            </div>
            <div class="cm-cell cm-cell--good">
                <div class="cm-val" style="color: var(--legit);">{tp:,}</div>
                <div class="cm-rate">Recall {tpr_pct:.1f}%</div>
                <div class="cm-tag">True Positive (TP)</div>
            </div>
        </div>
        <div class="cm-mini-row">
            <div class="cm-mini">
                <div class="cm-mini-l">Recall</div>
                <div class="cm-mini-v">{float(row['recall']):.4f}</div>
            </div>
            <div class="cm-mini">
                <div class="cm-mini-l">Precision</div>
                <div class="cm-mini-v">{float(row['precision']):.4f}</div>
            </div>
            <div class="cm-mini">
                <div class="cm-mini-l">F1-Score</div>
                <div class="cm-mini-v" style="color: var(--cobalt);">{float(row['f1_score']):.4f}</div>
            </div>
            <div class="cm-mini">
                <div class="cm-mini-l">PR-AUC</div>
                <div class="cm-mini-v" style="color: var(--accent);">{float(row['pr_auc']):.4f}</div>
            </div>
        </div>
        """
    )


def _build_svg_risk_gauge(prob_pct: float, threshold_pct: float, stroke_color: str) -> str:
    """Build crisp inline SVG semicircular risk gauge (0–100%) with threshold pointer and clean 0% state."""
    r = 86.0
    cx, cy = 120.0, 108.0
    circ = math.pi * r
    clamped_p = min(max(prob_pct, 0.0), 100.0)
    clamped_th = min(max(threshold_pct, 0.0), 100.0)
    dash_len = (clamped_p / 100.0) * circ

    th_rad = math.radians(180.0 - (clamped_th / 100.0) * 180.0)
    x_in = cx + (r - 12.0) * math.cos(th_rad)
    y_in = cy - (r - 12.0) * math.sin(th_rad)
    x_out = cx + (r + 12.0) * math.cos(th_rad)
    y_out = cy - (r + 12.0) * math.sin(th_rad)
    x_mid = cx + r * math.cos(th_rad)
    y_mid = cy - r * math.sin(th_rad)

    active_arc = (
        f'<path d="M {cx - r:.1f} {cy:.1f} A {r:.1f} {r:.1f} 0 0 1 {cx + r:.1f} {cy:.1f}" '
        f'fill="none" stroke="{stroke_color}" stroke-width="14" stroke-linecap="round" '
        f'stroke-dasharray="{dash_len:.2f} {circ:.2f}" />'
        if clamped_p >= 0.4
        else ""
    )

    ticks = []
    for pct in (0, 25, 50, 75, 100):
        ang = math.radians(180.0 - (pct / 100.0) * 180.0)
        tx1 = cx + (r - 17.0) * math.cos(ang)
        ty1 = cy - (r - 17.0) * math.sin(ang)
        tx2 = cx + (r - 12.0) * math.cos(ang)
        ty2 = cy - (r - 12.0) * math.sin(ang)
        ticks.append(f'<line x1="{tx1:.1f}" y1="{ty1:.1f}" x2="{tx2:.1f}" y2="{ty2:.1f}" stroke="#cbd5d1" stroke-width="1.5" stroke-linecap="round" />')
    ticks_svg = "".join(ticks)

    return f"""
    <svg width="240" height="134" viewBox="0 0 240 134" role="img" aria-label="Xác suất rủi ro {prob_pct:.2f}%">
        <path d="M {cx - r:.1f} {cy:.1f} A {r:.1f} {r:.1f} 0 0 1 {cx + r:.1f} {cy:.1f}"
              fill="none" stroke="#e2e8f0" stroke-width="14" stroke-linecap="round" />
        {ticks_svg}
        {active_arc}
        <line x1="{x_in:.1f}" y1="{y_in:.1f}" x2="{x_out:.1f}" y2="{y_out:.1f}"
              stroke="#0f172a" stroke-width="2.6" stroke-linecap="round" />
        <circle cx="{x_mid:.1f}" cy="{y_mid:.1f}" r="3.2" fill="#ffffff" stroke="#0f172a" stroke-width="2" />
        <text x="{cx:.1f}" y="{cy - 22:.1f}" text-anchor="middle"
              font-family="JetBrains Mono, monospace" font-size="30" font-weight="700" fill="{stroke_color}">{prob_pct:.2f}%</text>
        <text x="{cx:.1f}" y="{cy - 2:.1f}" text-anchor="middle"
              font-family="Be Vietnam Pro, sans-serif" font-size="11.5" font-weight="600" fill="#64748b">Ngưỡng chặn: {threshold_pct:.0f}%</text>
        <text x="{cx - r:.1f}" y="128" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#64748b">0%</text>
        <text x="{cx:.1f}" y="128" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#94a3b8">50%</text>
        <text x="{cx + r:.1f}" y="128" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#64748b">100%</text>
    </svg>
    """


@st.cache_data
def _prepare_eda_data(df: pd.DataFrame) -> dict:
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
        "Color": ["#2563eb", "#e11d48"],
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
    """Page 01: Executive Hero Banner (with integrated Accuracy Paradox) + 4 KPIs + 2x2 Charts."""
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
        <div class="hero-banner">
            <div>
                <div class="hero-tag">{ICON_SHIELD}<span>NGHIÊN CỨU MẤT CÂN BẰNG DỮ LIỆU · IMBALANCED-LEARN</span></div>
                <h1 class="hero-title">Nghiên cứu so sánh các phương pháp xử lý mất cân bằng dữ liệu trong phát hiện gian lận thẻ tín dụng</h1>
                <p class="hero-desc">
                    Khảo sát {n_total:,} giao dịch thực tế (mlg-ulb/creditcardfraud, tỷ lệ {imbalance_ratio}), cố định mô hình Random Forest và đối chiếu Random Undersampling, SMOTE, ADASYN, SMOTE-Tomek theo Recall, F1-score và PR-AUC.
                </p>
            </div>
            <div class="paradox-glass">
                <div class="pg-head">{ICON_ALERT}<span>Nghịch lý Accuracy trên dữ liệu lệch {imbalance_ratio}</span></div>
                <div class="pg-row">
                    <div class="pg-box">
                        <div class="pg-lbl">Accuracy ngây thơ</div>
                        <div class="pg-val" style="color: #ffffff;">{normal_pct:.3f}%</div>
                    </div>
                    <div class="pg-box">
                        <div class="pg-lbl">Fraud Recall</div>
                        <div class="pg-val" style="color: #fca5a5;">0.0000</div>
                    </div>
                </div>
                <div class="pg-note">
                    Dự đoán 100% hợp lệ vẫn đạt Accuracy {normal_pct:.3f}% nhưng bỏ sót toàn bộ {n_fraud} ca gian lận → bắt buộc dùng <b>Recall, F1-score & PR-AUC</b> trên <b>{CV_N_SPLITS}×{CV_N_REPEATS} CV</b>.
                </div>
            </div>
        </div>

        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-top">
                    <span class="kpi-lbl">Tổng giao dịch</span>
                    <span class="kpi-icon">{ICON_DATABASE}</span>
                </div>
                <div class="kpi-val">{n_total:,}</div>
                <div class="kpi-sub">Mẫu phân tầng · 28 đặc trưng PCA</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-top">
                    <span class="kpi-lbl">Hợp lệ (Class 0)</span>
                    <span class="kpi-icon kpi-icon--legit">{ICON_CHECK}</span>
                </div>
                <div class="kpi-val" style="color: var(--legit);">{normal_pct:.2f}%</div>
                <div class="kpi-sub">{n_normal:,} giao dịch · TB ${avg_normal_amount:.2f}</div>
            </div>
            <div class="kpi-card kpi-card--alert">
                <div class="kpi-top">
                    <span class="kpi-lbl">Gian lận (Class 1)</span>
                    <span class="kpi-icon kpi-icon--fraud">{ICON_ALERT}</span>
                </div>
                <div class="kpi-val" style="color: var(--fraud);">{n_fraud:,}</div>
                <div class="kpi-sub" style="color: var(--fraud);">{fraud_pct:.3f}% tổng mẫu · Lệch {imbalance_ratio}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-top">
                    <span class="kpi-lbl">Giá trị gian lận TB</span>
                    <span class="kpi-icon kpi-icon--cobalt">{ICON_ACTIVITY}</span>
                </div>
                <div class="kpi-val" style="color: var(--cobalt);">${avg_fraud_amount:.2f}</div>
                <div class="kpi-sub">Cao hơn hợp lệ +${max(avg_fraud_amount - avg_normal_amount, 0.0):.2f}</div>
            </div>
        </div>
        """
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with card_box("eda_class_dist"):
            render_card_head("Phân bố hai lớp (Thang Symlog)", "Chênh lệch quy mô mẫu")
            bars = (
                alt.Chart(eda["class_df"])
                .mark_bar(cornerRadius=5, size=30)
                .encode(
                    x=alt.X(
                        "Count:Q",
                        title="Số lượng giao dịch (symlog)",
                        scale=alt.Scale(type="symlog", domain=[0, 520000]),
                        axis=alt.Axis(values=[0, 100, 1000, 20000], labelAngle=0),
                    ),
                    y=alt.Y("Class:N", title="", sort="-x"),
                    color=alt.Color("Color:N", scale=None),
                    tooltip=["Class", alt.Tooltip("Count:Q", format=","), alt.Tooltip("Percentage:Q", format=".3f", title="Tỷ lệ (%)")],
                )
            )
            bar_labels = (
                alt.Chart(eda["class_df"])
                .mark_text(align="left", dx=9, color="#0f172a", font="JetBrains Mono, monospace", fontSize=11.5, fontWeight=600)
                .encode(
                    x=alt.X("Count:Q"),
                    y=alt.Y("Class:N", sort="-x"),
                    text="LabelText:N",
                )
            )
            st.altair_chart(style_altair(bars + bar_labels, height=235), use_container_width=True)

    with c2:
        with card_box("eda_amount_box"):
            render_card_head("Phân tán giá trị giao dịch", "Thang đo Symlog ($)")
            box_chart = (
                alt.Chart(eda["sample_subset"])
                .mark_boxplot(extent="min-max", size=46)
                .encode(
                    x=alt.X("Type:N", title="Nhóm giao dịch", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Amount:Q", title="Giá trị ($)", scale=alt.Scale(type="symlog", nice=True)),
                    color=alt.Color(
                        "Type:N",
                        scale=alt.Scale(domain=["Bình thường", "Gian lận"], range=["#2563eb", "#e11d48"]),
                        legend=None,
                    ),
                    tooltip=["Type", alt.Tooltip("Amount:Q", format="$.2f")],
                )
            )
            st.altair_chart(style_altair(box_chart, height=235), use_container_width=True)

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        with card_box("eda_hourly"):
            render_card_head("Tần suất gian lận theo chu kỳ 24 giờ", "Tổng hợp theo giờ UTC")
            base_hr = alt.Chart(eda["hourly_fraud"]).encode(
                x=alt.X("Hour:Q", title="Khung giờ (0–23h)", scale=alt.Scale(domain=[0, 23]), axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Incidents:Q", title="Số ca gian lận"),
                tooltip=[alt.Tooltip("Hour:Q", title="Giờ UTC"), alt.Tooltip("Incidents:Q", title="Số ca gian lận")],
            )
            hr_area = base_hr.mark_area(color="#e11d48", opacity=0.11)
            hr_line = base_hr.mark_line(color="#e11d48", strokeWidth=2.3)
            hr_pts = base_hr.mark_point(color="#e11d48", filled=True, size=50)
            st.altair_chart(style_altair(hr_area + hr_line + hr_pts, height=235), use_container_width=True)

    with c4:
        with card_box("eda_pca_scatter"):
            render_card_head("Biên phân tách không gian ẩn (V14 & V12)", "Mẫu đối chiếu PCA")
            scatter_chart = (
                alt.Chart(eda["scatter_sample"])
                .mark_circle(size=38, opacity=0.78)
                .encode(
                    x=alt.X("V14:Q", title="Thành phần PCA V14"),
                    y=alt.Y("V12:Q", title="Thành phần PCA V12"),
                    color=alt.Color(
                        "Status:N",
                        scale=alt.Scale(domain=["Bình thường", "Gian lận"], range=["#94a3b8", "#e11d48"]),
                        title="Phân loại",
                    ),
                    tooltip=["Status", alt.Tooltip("V14:Q", format=".3f"), alt.Tooltip("V12:Q", format=".3f"), alt.Tooltip("Amount:Q", format="$.2f")],
                )
            )
            st.altair_chart(style_altair(scatter_chart, height=235), use_container_width=True)

    with card_box("eda_inspector"):
        render_card_head("Kiểm tra bản ghi dữ liệu gốc", "Hiển thị tối đa 50 dòng theo bộ lọc")
        _render_eda_inspector_fragment(eda["previews"])


@st.fragment
def _render_bench_metric_chart_fragment(metrics_df: pd.DataFrame):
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
        .mark_bar(cornerRadius=4, height=21)
        .encode(
            x=alt.X(f"{metric_choice}:Q", title=f"Điểm {metric_choice.upper()}", scale=alt.Scale(domain=[0, 1.15])),
            y=alt.Y(f"{label_col}:N", title="", sort="-x"),
            color=alt.Color(
                "_tier:N",
                scale=alt.Scale(
                    domain=["Dẫn đầu", "Resampling", "Baseline"],
                    range=["#2563eb", "#0ea5e9", "#94a3b8"],
                ),
                legend=None,
            ),
            tooltip=["model", "sampling_strategy", alt.Tooltip(f"{metric_choice}:Q", format=".4f")],
        )
    )
    labels = (
        alt.Chart(chart_data)
        .mark_text(align="left", dx=7, color="#0f172a", font="JetBrains Mono, monospace", fontSize=11, fontWeight=600)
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
            .mark_rule(strokeDash=[4, 4], color="#e11d48", strokeWidth=1.5)
            .encode(x="x:Q")
        )
        layered = layered + base_rule

    st.altair_chart(style_altair(layered, height=300), use_container_width=True)


@st.fragment
def _render_bench_cm_fragment(metrics_df: pd.DataFrame):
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

        col_art1, col_art2 = st.columns([1.0, 1.1], gap="medium")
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
    """Page 02: Pipeline Stepper, Experiment Dock, Featured Champion Podium & Leaderboard."""
    render_page_head(
        "02 · THỰC NGHIỆM IMBALANCED-LEARN (BENCHMARK)",
        "So sánh Data-level, Hybrid Cleaning, Ensemble & Post-processing",
        f"Cố định Random Forest, thẩm định Repeated Stratified {CV_N_SPLITS}x{CV_N_REPEATS}-Fold CV, Nested Threshold Tuning không rò rỉ và chi phí tài chính theo Amount.",
    )

    render_pipeline_diagram()

    with card_box("bench_controls"):
        ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([1.15, 1.25, 1.1, 0.9], gap="medium")
        with ctrl_col1:
            st.text_input("Mô hình cố định:", value="Random Forest (scikit-learn)", disabled=True)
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
            run_btn = st.button("Chạy Benchmark", type="primary", use_container_width=True, key="bench_run_btn")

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
        rec_badge = f'<span class="delta-pill">{rec_diff:+.1f}% vs Base</span>' if baseline_rec is not None else ""
        pr_badge = f'<span class="delta-pill">{pr_diff:+.4f} vs Base</span>' if baseline_pr is not None else ""
        f1_badge = f'<span class="delta-pill">{f1_diff:+.4f} vs Base</span>' if baseline_f1 is not None else ""

        champ_display = best_row.get("resampler_display", best_row["model"])
        render_html(
            f"""
            <div class="kpi-grid">
                <div class="kpi-card kpi-card--featured">
                    <div class="kpi-top">
                        <span class="kpi-lbl">Phương pháp dẫn đầu</span>
                        <span class="kpi-icon kpi-icon--dark">{ICON_SHIELD}</span>
                    </div>
                    <div class="kpi-val" style="font-size: 20px; color: #7dd3fc;">{champ_display}</div>
                    <div class="kpi-sub">Tỷ lệ: {best_row.get('sampling_strategy', 'N/A')}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-top">
                        <span class="kpi-lbl">Recall (Bắt gian lận)</span>
                        <span class="kpi-icon">{ICON_TARGET}</span>
                    </div>
                    <div class="kpi-val">{best_row['recall']:.4f}</div>
                    <div class="kpi-sub">TP {int(best_row['true_positives'])}/{int(best_row['true_positives']) + int(best_row['false_negatives'])} {rec_badge}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-top">
                        <span class="kpi-lbl">F1-Score</span>
                        <span class="kpi-icon kpi-icon--cobalt">{ICON_ACTIVITY}</span>
                    </div>
                    <div class="kpi-val">{best_row['f1_score']:.4f}</div>
                    <div class="kpi-sub">Prec {best_row['precision']:.4f} {f1_badge}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-top">
                        <span class="kpi-lbl">PR-AUC</span>
                        <span class="kpi-icon kpi-icon--legit">{ICON_CHECK}</span>
                    </div>
                    <div class="kpi-val" style="color: var(--legit);">{best_row['pr_auc']:.4f}</div>
                    <div class="kpi-sub">FN {int(best_row['false_negatives'])} · FP {int(best_row['false_positives'])} {pr_badge}</div>
                </div>
            </div>
            """
        )

    with card_box("bench_leaderboard"):
        render_card_head("Bảng tổng hợp hiệu năng các phương pháp Imbalanced-learn", "Thanh tiến độ trực quan tỷ lệ hiệu năng")
        col_map = [
            ("resampler_display", "Phương pháp"),
            ("sampling_strategy", "Tỷ lệ"),
            ("recall", "Recall"),
            ("f1_score", "F1-Score"),
            ("pr_auc", "PR-AUC"),
            ("precision", "Precision"),
            ("nested_opt_threshold_mean", "Ngưỡng"),
            ("total_financial_cost", "Chi phí ($)"),
            ("true_positives", "TP"),
            ("false_negatives", "FN"),
            ("false_positives", "FP"),
            ("brier_score", "Brier"),
            ("fraud_amount_caught", "Thu hồi ($)"),
        ]
        avail_pairs = [(src, dst) for src, dst in col_map if src in metrics_df.columns]
        leader_df = metrics_df[[src for src, _ in avail_pairs]].rename(columns=dict(avail_pairs)).copy()

        col_cfg = {
            "Phương pháp": st.column_config.TextColumn("Phương pháp", width="medium"),
            "Tỷ lệ": st.column_config.TextColumn("Tỷ lệ", width="small"),
            "Recall": st.column_config.ProgressColumn("Recall", min_value=0.0, max_value=1.0, format="%.4f", width="small"),
            "F1-Score": st.column_config.ProgressColumn("F1-Score", min_value=0.0, max_value=1.0, format="%.4f", width="small"),
            "PR-AUC": st.column_config.ProgressColumn("PR-AUC", min_value=0.0, max_value=1.0, format="%.4f", width="small"),
            "Precision": st.column_config.ProgressColumn("Precision", min_value=0.0, max_value=1.0, format="%.4f", width="small"),
            "Ngưỡng": st.column_config.NumberColumn("Ngưỡng", format="%.2f", width="small"),
            "Chi phí ($)": st.column_config.NumberColumn("Chi phí ($)", format="$%.0f", width="small"),
            "TP": st.column_config.NumberColumn("TP", format="%d", width="small"),
            "FN": st.column_config.NumberColumn("FN", format="%d", width="small"),
            "FP": st.column_config.NumberColumn("FP", format="%d", width="small"),
            "Brier": st.column_config.NumberColumn("Brier", format="%.4f", width="small"),
            "Thu hồi ($)": st.column_config.NumberColumn("Thu hồi ($)", format="$%.0f", width="small"),
        }
        active_col_cfg = {k: v for k, v in col_cfg.items() if k in leader_df.columns}
        st.dataframe(leader_df, use_container_width=True, height=355, hide_index=True, column_config=active_col_cfg)

    with card_box("bench_metric_bar"):
        render_card_head("So sánh trực quan Recall, F1-score và PR-AUC", "Đường đỏ đứt nét đánh dấu mức Baseline (None)")
        _render_bench_metric_chart_fragment(metrics_df)

    if {"train_normal_before", "train_fraud_before", "train_normal_after", "train_fraud_after"}.issubset(metrics_df.columns):
        dist_col, pr_col = st.columns([1.05, 1.1], gap="medium")
        with dist_col:
            with card_box("bench_train_dist"):
                render_card_head("Tác động lên phân bố lớp tập Train", "Mẫu gốc, tổng hợp & làm sạch biên")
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
            with card_box("bench_pareto"):
                render_card_head("Đường biên đánh đổi Precision vs Recall", "Kích thước điểm tương ứng F1-Score")
                pareto_df = metrics_df.copy()
                label_field = "resampler_display" if "resampler_display" in pareto_df.columns else "model"
                key_labels = {
                    "Baseline (None)",
                    "Random Undersampling",
                    "Balanced Random Forest",
                    "SMOTE-Tomek",
                }
                pareto_df["_short_lbl"] = np.where(
                    pareto_df[label_field].isin(key_labels),
                    pareto_df[label_field].replace({
                        "Baseline (None)": "Baseline",
                        "Random Undersampling": "RUS",
                        "Balanced Random Forest": "Balanced RF",
                    }),
                    "",
                )
                pareto_pts = (
                    alt.Chart(pareto_df)
                    .mark_circle(opacity=0.92, stroke="#ffffff", strokeWidth=1.5)
                    .encode(
                        x=alt.X("recall:Q", title="Recall", scale=alt.Scale(domain=[0.66, 0.98])),
                        y=alt.Y("precision:Q", title="Precision", scale=alt.Scale(domain=[0.20, 1.04])),
                        size=alt.Size("f1_score:Q", title="F1-Score", scale=alt.Scale(range=[100, 340]), legend=None),
                        color=alt.Color(
                            f"{label_field}:N",
                            title="Phương pháp",
                            scale=alt.Scale(range=COBALT_PALETTE),
                            legend=alt.Legend(columns=2, symbolSize=65),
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
                    alt.Chart(pareto_df[pareto_df["_short_lbl"] != ""])
                    .mark_text(align="left", dx=9, dy=3, color="#0f172a", font="Be Vietnam Pro, sans-serif", fontSize=10.5, fontWeight=600)
                    .encode(x="recall:Q", y="precision:Q", text="_short_lbl:N")
                )
                st.altair_chart(style_altair(pareto_pts + pareto_txt, height=290), use_container_width=True)

                pr_comp_path = FIGURES_DIR / "pr_curves_comparison.png"
                if pr_comp_path.exists():
                    with st.expander("Xem biểu đồ đường cong PR gốc (High-DPI Thesis Figure)", expanded=False):
                        render_figure_stage(pr_comp_path, "Precision–Recall Curves Comparison", "pr_curves_comparison.png")

    with card_box("bench_cm"):
        render_card_head("Kiểm tra ma trận nhầm lẫn và đường cong chẩn đoán", "Chọn từng pipeline để xem chi tiết TNR / FPR / FNR / Recall")
        _render_bench_cm_fragment(metrics_df)

    if STAT_TEST_FILE.exists():
        stat_df = _read_csv_cached(str(STAT_TEST_FILE), _file_mtime(STAT_TEST_FILE))
        if not stat_df.empty:
            with card_box("bench_wilcoxon"):
                render_card_head(
                    "Kiểm định Ý nghĩa Thống kê (Wilcoxon Signed-Rank Test vs Baseline)",
                    "Kiểm chứng sự cải thiện trên các Fold CV có ý nghĩa thống kê (p < 0.05)",
                )
                _render_bench_stat_fragment(stat_df)


@st.cache_data
def _get_cached_train_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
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

    X_res_df = pd.DataFrame(X_res, columns=X_arr.columns).reset_index(drop=True)
    y_res_s = pd.Series(y_res).reset_index(drop=True)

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
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-top"><span class="kpi-lbl">Train Class 0 (Sau)</span><span class="kpi-icon">{ICON_DATABASE}</span></div>
                <div class="kpi-val">{counts['train_normal_after']:,}</div>
                <div class="kpi-sub">Trước: {counts['train_normal_before']:,} · Loại: {counts['majority_removed']:,}</div>
            </div>
            <div class="kpi-card kpi-card--alert">
                <div class="kpi-top"><span class="kpi-lbl">Train Class 1 (Sau)</span><span class="kpi-icon kpi-icon--fraud">{ICON_ALERT}</span></div>
                <div class="kpi-val" style="color: var(--fraud);">{counts['train_fraud_after']:,}</div>
                <div class="kpi-sub">Trước: {counts['train_fraud_before']:,} · Thêm: +{counts['synthetic_frauds_added']:,}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-top"><span class="kpi-lbl">Tỷ lệ sau Resample</span><span class="kpi-icon kpi-icon--cobalt">{ICON_TARGET}</span></div>
                <div class="kpi-val" style="color: var(--accent);">{counts['imbalance_ratio_after']}</div>
                <div class="kpi-sub">Gốc: 1 : {counts['train_normal_before'] // max(counts['train_fraud_before'], 1)}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-top"><span class="kpi-lbl">Làm sạch biên</span><span class="kpi-icon kpi-icon--warn">{ICON_LAYERS}</span></div>
                <div class="kpi-val">{counts['tomek_links_removed'] + counts.get('enn_cleaned_total', 0)}</div>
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
    color_range = ["#94a3b8", "#2563eb", "#f59e0b", "#e11d48"]
    geo_plot = geo_df.copy()
    order_map = {
        "Hợp lệ gốc (Class 0)": 0,
        "Hợp lệ giữ lại (RUS)": 1,
        "Gian lận tổng hợp (Synthetic)": 2,
        "Gian lận gốc (Class 1)": 3,
    }
    size_map = {
        "Hợp lệ gốc (Class 0)": 30,
        "Hợp lệ giữ lại (RUS)": 36,
        "Gian lận tổng hợp (Synthetic)": 36,
        "Gian lận gốc (Class 1)": 88,
    }
    geo_plot["DrawOrder"] = geo_plot["SampleType"].map(order_map).fillna(0)
    geo_plot["DotSize"] = geo_plot["SampleType"].map(size_map).fillna(36)
    geo_chart = (
        alt.Chart(geo_plot)
        .mark_circle(opacity=0.84, stroke="#ffffff", strokeWidth=0.6)
        .encode(
            x=alt.X("V14:Q", title="Thành phần PCA V14"),
            y=alt.Y("V12:Q", title="Thành phần PCA V12"),
            color=alt.Color("SampleType:N", scale=alt.Scale(domain=color_domain, range=color_range), title="Loại mẫu"),
            size=alt.Size("DotSize:Q", scale=None, legend=None),
            order=alt.Order("DrawOrder:Q", sort="ascending"),
            tooltip=["SampleType", alt.Tooltip("V14:Q", format=".3f"), alt.Tooltip("V12:Q", format=".3f")],
        )
    )
    st.altair_chart(style_altair(geo_chart, height=300), use_container_width=True)


def _render_deep_subtab_geometry_and_ratio(df: pd.DataFrame):
    with card_box("deep_geo"):
        render_card_head("Không gian mẫu Train trước và sau Resampling (V14 vs V12)", "Điểm hợp lệ gốc, gian lận gốc & tổng hợp")
        _render_deep_dive_geometry_fragment(df)

    with card_box("deep_ratio"):
        render_card_head("Khảo sát độ nhạy tỷ lệ sampling_strategy (0.05 → 1.0)", "Lý giải vì sao ép 1:1 từ 28 ca gốc làm giảm PR-AUC")
        r_col1, r_col2 = st.columns([1.3, 1.0], gap="medium")
        with r_col1:
            st.text_input("Mô hình cố định cho khảo sát tỷ lệ:", value="Random Forest (scikit-learn)", disabled=True, key="ratio_study_clf_label")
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
                        x=alt.X("sampling_ratio:O", title="Tỷ lệ sampling_strategy", axis=alt.Axis(labelAngle=0)),
                        y=alt.Y(f"{ratio_metric}:Q", title=ratio_metric.upper(), scale=alt.Scale(zero=False)),
                        color=alt.Color("resampler_display:N", title="Phương pháp", scale=alt.Scale(range=COBALT_PALETTE), legend=alt.Legend(columns=3)),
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
                    base_line = alt.Chart(pd.DataFrame({"y": [base_val]})).mark_rule(strokeDash=[5, 4], color="#e11d48", strokeWidth=1.5).encode(y="y:Q")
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
    with card_box("deep_threshold"):
        render_card_head("Tối ưu ngưỡng quyết định (Threshold Tuning) sau Resampling", "Đường đứt nét đánh dấu ngưỡng mặc định 0.50")
        if THRESHOLD_STUDY_FILE.exists():
            th_df = _read_csv_cached(str(THRESHOLD_STUDY_FILE), _file_mtime(THRESHOLD_STUDY_FILE))
            default_rule = alt.Chart(pd.DataFrame({"x": [0.50]})).mark_rule(strokeDash=[4, 4], color="#64748b", strokeWidth=1.4).encode(x="x:Q")

            th_c1, th_c2 = st.columns(2, gap="medium")
            with th_c1:
                f1_th_chart = (
                    alt.Chart(th_df)
                    .mark_line(point=True, strokeWidth=2)
                    .encode(
                        x=alt.X("threshold:Q", title="Ngưỡng quyết định (Threshold)"),
                        y=alt.Y("f1_score:Q", title="F1-Score", scale=alt.Scale(domain=[0, 1.02])),
                        color=alt.Color("method:N", title="Phương pháp", scale=alt.Scale(range=COBALT_PALETTE), legend=alt.Legend(columns=2, symbolSize=65)),
                        tooltip=["method", "threshold", alt.Tooltip("f1_score:Q", format=".4f"), alt.Tooltip("recall:Q", format=".4f")],
                    )
                )
                st.altair_chart(style_altair(f1_th_chart + default_rule, height=270), use_container_width=True)
            with th_c2:
                rec_th_chart = (
                    alt.Chart(th_df)
                    .mark_line(point=True, strokeWidth=2)
                    .encode(
                        x=alt.X("threshold:Q", title="Ngưỡng quyết định (Threshold)"),
                        y=alt.Y("recall:Q", title="Recall", scale=alt.Scale(domain=[0, 1.02])),
                        color=alt.Color("method:N", title="Phương pháp", scale=alt.Scale(range=COBALT_PALETTE), legend=alt.Legend(columns=2, symbolSize=65)),
                        tooltip=["method", "threshold", alt.Tooltip("recall:Q", format=".4f"), alt.Tooltip("precision:Q", format=".4f")],
                    )
                )
                st.altair_chart(style_altair(rec_th_chart + default_rule, height=270), use_container_width=True)
        else:
            render_callout("Chưa có dữ liệu Threshold Tuning", "Chạy Benchmark ở mục <b>02 · Benchmark Imbalanced-learn</b> để sinh dữ liệu phân tích ngưỡng.", variant="info")

    metrics_df, _ = get_best_model_summary()
    if metrics_df is not None and {"fraud_amount_missed", "fp_verification_cost", "total_financial_cost", "prior_shift_ratio"}.issubset(metrics_df.columns):
        label_col = "resampler_display" if "resampler_display" in metrics_df.columns else "model"
        cc1, cc2 = st.columns(2, gap="medium")
        with cc1:
            with card_box("deep_cost"):
                render_card_head("Chi phí Tài chính theo Amount ($)", "Thiệt hại bỏ sót FN + Xác minh FP ($10/ca)")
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
                    .mark_bar(cornerRadius=3, height=20)
                    .encode(
                        x=alt.X("sum(AmountUSD):Q", title="Tổng chi phí tài chính ($)"),
                        y=alt.Y(f"{label_col}:N", title="", sort=alt.EncodingSortField(field="total_financial_cost", order="ascending")),
                        color=alt.Color(
                            "CostLabel:N",
                            title="Loại chi phí",
                            scale=alt.Scale(domain=["Thiệt hại bỏ sót (FN)", "Chi phí xác minh (FP)"], range=["#e11d48", "#d97706"]),
                        ),
                        tooltip=[
                            alt.Tooltip(f"{label_col}:N", title="Phương pháp"),
                            alt.Tooltip("CostLabel:N", title="Thành phần"),
                            alt.Tooltip("AmountUSD:Q", format="$.2f", title="Chi phí"),
                            alt.Tooltip("total_financial_cost:Q", format="$.2f", title="Tổng chi phí"),
                        ],
                    )
                )
                st.altair_chart(style_altair(cost_chart, height=290), use_container_width=True)

        with cc2:
            with card_box("deep_shift"):
                render_card_head("Dịch chuyển Xác suất (Prior Shift)", "Đường đứt nét tại mức gốc 1.0x")
                shift_df = metrics_df[[label_col, "prior_shift_ratio", "mean_pred_prob", "brier_score"]].copy()
                shift_df["_severity"] = np.where(
                    shift_df["prior_shift_ratio"] >= 5.0,
                    "Lệch mạnh (>= 5x)",
                    np.where(shift_df["prior_shift_ratio"] >= 1.5, "Lệch vừa (1.5–5x)", "Ổn định (~1x)"),
                )
                shift_bars = (
                    alt.Chart(shift_df)
                    .mark_bar(cornerRadius=3, height=20)
                    .encode(
                        x=alt.X("prior_shift_ratio:Q", title="Hệ số dịch chuyển Prior Shift (symlog)", scale=alt.Scale(type="symlog")),
                        y=alt.Y(f"{label_col}:N", title="", sort="-x"),
                        color=alt.Color(
                            "_severity:N",
                            title="Mức độ lệch",
                            scale=alt.Scale(
                                domain=["Lệch mạnh (>= 5x)", "Lệch vừa (1.5–5x)", "Ổn định (~1x)"],
                                range=["#e11d48", "#d97706", "#2563eb"],
                            ),
                            legend=alt.Legend(columns=2, labelLimit=180),
                        ),
                        tooltip=[
                            alt.Tooltip(f"{label_col}:N", title="Phương pháp"),
                            alt.Tooltip("prior_shift_ratio:Q", format=".2f", title="Prior Shift (x)"),
                            alt.Tooltip("mean_pred_prob:Q", format=".5f", title="Mean P(Fraud)"),
                            alt.Tooltip("brier_score:Q", format=".5f", title="Brier Score"),
                        ],
                    )
                )
                shift_rule = alt.Chart(pd.DataFrame({"x": [1.0]})).mark_rule(strokeDash=[4, 4], color="#475569").encode(x="x:Q")
                st.altair_chart(style_altair(shift_bars + shift_rule, height=290), use_container_width=True)

    cal_fig = FIGURES_DIR / "calibration_prior_shift.png"
    cost_fig = FIGURES_DIR / "cost_sensitive_comparison.png"
    if cal_fig.exists() or cost_fig.exists():
        with st.expander("Xem biểu đồ tĩnh Calibration & Cost-Sensitive (High-DPI Thesis Figures)", expanded=False):
            fc1, fc2 = st.columns(2, gap="medium")
            with fc1:
                if cal_fig.exists():
                    render_figure_stage(cal_fig, "Calibration & Prior Shift", "calibration_prior_shift.png")
            with fc2:
                if cost_fig.exists():
                    render_figure_stage(cost_fig, "Cost-Sensitive Comparison", "cost_sensitive_comparison.png")


def _render_deep_subtab_k_and_features(df: pd.DataFrame):
    with card_box("deep_k"):
        render_card_head("Khảo sát tham số k_neighbors (3, 5, 7)", "Độ nhạy SMOTE, Borderline-SMOTE & ADASYN trên tập cực ít mẫu")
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
                .mark_line(point=alt.OverlayMarkDef(size=78), strokeWidth=2.3)
                .encode(
                    x=alt.X("k_neighbors:O", title="Tham số k_neighbors", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y(f"{k_metric}:Q", title=k_metric.upper(), scale=alt.Scale(zero=False)),
                    color=alt.Color("resampler_display:N", title="Phương pháp", scale=alt.Scale(range=COBALT_PALETTE)),
                    tooltip=[
                        alt.Tooltip("resampler_display:N", title="Phương pháp"),
                        alt.Tooltip("k_neighbors:O", title="k_neighbors"),
                        alt.Tooltip("pr_auc:Q", format=".4f", title="PR-AUC"),
                        alt.Tooltip("f1_score:Q", format=".4f", title="F1-Score"),
                        alt.Tooltip("recall:Q", format=".4f", title="Recall"),
                    ],
                )
            )
            st.altair_chart(style_altair(k_chart, height=250), use_container_width=True)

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

    with card_box("deep_feat_imp"):
        render_card_head("Ảnh hưởng của Resampling lên Feature Importance", "Tương quan Spearman ρ so với Baseline & Heatmap Top-10")
        if FEATURE_IMPORTANCE_FILE.exists():
            fi_df = _read_csv_cached(str(FEATURE_IMPORTANCE_FILE), _file_mtime(FEATURE_IMPORTANCE_FILE))
            rho_summary = fi_df[["resampler_display", "spearman_vs_baseline"]].drop_duplicates()

            rho_cards = []
            for _, r_row in rho_summary.iterrows():
                rho_val = float(r_row["spearman_vs_baseline"])
                val_color = "var(--legit)" if rho_val >= 0.85 else ("var(--accent)" if rho_val >= 0.80 else "var(--warn)")
                rho_cards.append(
                    f'<div class="kpi-card" style="padding:12px 14px;">'
                    f'<div class="kpi-lbl">{r_row["resampler_display"]}</div>'
                    f'<div class="kpi-val" style="font-size: 18px; color: {val_color}; margin-top:4px;">ρ = {rho_val:.4f}</div>'
                    f'<div class="kpi-sub">Spearman vs Base</div>'
                    f'</div>'
                )
            n_cols_rho = min(max(len(rho_cards), 1), 6)
            render_html(
                f'<div class="kpi-grid" style="grid-template-columns: repeat({n_cols_rho}, 1fr); margin-bottom:14px;">{"".join(rho_cards)}</div>'
            )

            base_fi = fi_df[fi_df["resampler"] == "none"].sort_values("importance", ascending=False)
            top_feats = base_fi["feature"].head(10).tolist() if not base_fi.empty else fi_df["feature"].unique()[:10].tolist()
            heat_df = fi_df[fi_df["feature"].isin(top_feats)].copy()
            heat_df["imp_txt"] = heat_df["importance"].map(lambda v: f"{v:.3f}")

            heat_rect = (
                alt.Chart(heat_df)
                .mark_rect(cornerRadius=4)
                .encode(
                    x=alt.X("resampler_display:N", title="Phương pháp Resampling", axis=alt.Axis(labelAngle=-15)),
                    y=alt.Y("feature:N", title="Đặc trưng PCA", sort=top_feats),
                    color=alt.Color("importance:Q", title="Importance", scale=alt.Scale(scheme="blues")),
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
                .mark_text(font="JetBrains Mono, monospace", fontSize=10.5, fontWeight=600)
                .encode(
                    x="resampler_display:N",
                    y=alt.Y("feature:N", sort=top_feats),
                    text="imp_txt:N",
                    color=alt.condition(alt.datum.importance > 0.11, alt.value("#ffffff"), alt.value("#0f172a")),
                )
            )
            st.altair_chart(style_altair(heat_rect + heat_txt, height=330), use_container_width=True)

            fi_fig = FIGURES_DIR / "feature_importance_comparison.png"
            if fi_fig.exists():
                with st.expander("Xem biểu đồ tĩnh Feature Importance (High-DPI Thesis Figure)", expanded=False):
                    render_figure_stage(fi_fig, "Feature Importance Comparison", "feature_importance_comparison.png")
        else:
            render_callout("Chưa có dữ liệu Feature Importance", "Chạy Benchmark (<code>--run-all</code>) để sinh phân tích độ quan trọng đặc trưng.", variant="info")


def _render_deep_subtab_fn_errors():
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
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-top"><span class="kpi-lbl">Tổng ca Fraud phân tích</span><span class="kpi-icon">{ICON_DATABASE}</span></div>
                <div class="kpi-val">{n_cases}</div>
                <div class="kpi-sub">Toàn bộ ca Fraud trong tập mẫu</div>
            </div>
            <div class="kpi-card kpi-card--alert">
                <div class="kpi-top"><span class="kpi-lbl">Hard Overlap (≥ 8/9 PP)</span><span class="kpi-icon kpi-icon--fraud">{ICON_ALERT}</span></div>
                <div class="kpi-val" style="color: var(--fraud);">{n_hard_overlap}</div>
                <div class="kpi-sub">Lẫn sâu vào cụm Class 0</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-top"><span class="kpi-lbl">Vùng biên (Borderline)</span><span class="kpi-icon kpi-icon--warn">{ICON_ACTIVITY}</span></div>
                <div class="kpi-val" style="color: var(--warn);">{n_borderline}</div>
                <div class="kpi-sub">Nằm sát ranh giới hai lớp</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-top"><span class="kpi-lbl">Outlier / Cô lập</span><span class="kpi-icon kpi-icon--cobalt">{ICON_TARGET}</span></div>
                <div class="kpi-val" style="color: var(--cobalt);">{n_outlier}</div>
                <div class="kpi-sub">Xa cả cụm Fraud lẫn Normal</div>
            </div>
        </div>
        """
    )

    with card_box("deep_fn"):
        render_card_head("Phân tích Lỗi các ca Gian lận bị bỏ sót (FN Error Analysis)", "Đường chéo y = x phân định vùng gần Class 0 vs gần Fraud")
        if {"nearest_normal_dist", "nearest_fraud_dist", "error_diagnosis", "missed_count"}.issubset(fn_df.columns):
            plot_fn = fn_df.copy()
            plot_fn["_size"] = plot_fn["missed_count"] + 1
            max_d = float(max(plot_fn["nearest_normal_dist"].max(), plot_fn["nearest_fraud_dist"].max(), 10.0))
            min_d = float(max(min(plot_fn["nearest_normal_dist"].min(), plot_fn["nearest_fraud_dist"].min(), 0.5), 0.2))
            diag_line = (
                alt.Chart(pd.DataFrame({"x": [min_d, max_d], "y": [min_d, max_d]}))
                .mark_line(strokeDash=[5, 4], color="#64748b", strokeWidth=1.5)
                .encode(x="x:Q", y="y:Q")
            )
            fn_scatter = (
                alt.Chart(plot_fn)
                .mark_circle(opacity=0.88, stroke="#ffffff", strokeWidth=1.4)
                .encode(
                    x=alt.X("nearest_normal_dist:Q", title="Khoảng cách tới Normal gần nhất (symlog)", scale=alt.Scale(type="symlog")),
                    y=alt.Y("nearest_fraud_dist:Q", title="Khoảng cách tới Fraud gần nhất (symlog)", scale=alt.Scale(type="symlog")),
                    color=alt.Color("error_diagnosis:N", title="Chẩn đoán lỗi", scale=alt.Scale(range=COBALT_PALETTE), legend=alt.Legend(columns=2, labelLimit=240)),
                    size=alt.Size("_size:Q", title="Số PP bỏ sót", scale=alt.Scale(range=[60, 350]), legend=None),
                    tooltip=[
                        alt.Tooltip("tx_index:Q", title="Index"),
                        alt.Tooltip("Amount:Q", format="$.2f", title="Amount"),
                        alt.Tooltip("mean_fraud_prob:Q", format=".4f", title="Mean P(Fraud)"),
                        alt.Tooltip("missed_count:Q", title="Số PP bỏ sót"),
                        alt.Tooltip("error_diagnosis:N", title="Chẩn đoán"),
                    ],
                )
            )
            st.altair_chart(style_altair(diag_line + fn_scatter, height=315), use_container_width=True)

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


def _render_deep_subtab_diagnostics():
    """Render the 4 anti-leakage diagnostic figures from src/diagnostics.py plus optional Notebook gallery."""
    corr_fig = FIGURES_DIR / "correlation_matrix_comparison.png"
    dim_fig = FIGURES_DIR / "dimensionality_reduction_tsne_pca_svd.png"
    box_fig = FIGURES_DIR / "feature_boxplots_top_pca.png"
    lc_fig = FIGURES_DIR / "learning_curves_rf.png"

    if not any(p.exists() for p in (corr_fig, dim_fig, box_fig, lc_fig)):
        render_callout(
            "Chưa có biểu đồ chẩn đoán",
            "Chạy lệnh <code>python -m src.diagnostics</code> để xuất 4 biểu đồ chẩn đoán chống rò rỉ vào <code>results/figures/</code>.",
            variant="info",
            icon_svg=ICON_LAYERS,
        )
        return

    with card_box("diag_corr"):
        render_card_head(
            "Ma trận tương quan trước & sau SMOTE (Tập Train)",
            "Tập gốc bị pha loãng bởi lớp âm 1:570 · sau SMOTE hiện rõ V14 (-0.78), V12 (-0.75), V17 (-0.72)",
        )
        render_figure_stage(corr_fig, "Correlation Matrix Comparison", "correlation_matrix_comparison.png")

    with card_box("diag_dim"):
        render_card_head(
            "Giảm chiều 2D không gian đặc trưng (t-SNE · PCA · TruncatedSVD)",
            "Định vị nhóm Fraud tách cụm và các ca FN khó (dấu X cam) nằm lẫn gần cụm Normal",
        )
        render_figure_stage(dim_fig, "2D Dimensionality Reduction", "dimensionality_reduction_tsne_pca_svd.png")

    d_col1, d_col2 = st.columns(2, gap="medium")
    with d_col1:
        with card_box("diag_box"):
            render_card_head(
                "Phân phối Top-6 đặc trưng PCA",
                "Lệch âm ở V17, V12, V14, V10 · lệch dương ở V11, V4",
            )
            render_figure_stage(box_fig, "Top PCA Feature Boxplots", "feature_boxplots_top_pca.png")
    with d_col2:
        with card_box("diag_lc"):
            render_card_head(
                "Đường cong học tập PR-AUC",
                "In-fold resample · 5-Fold CV",
            )
            render_figure_stage(lc_fig, "Leakage-Free Learning Curves", "learning_curves_rf.png")

    nb_dir = Path(__file__).resolve().parent / "docs" / "notebook_figures"
    nb_items = [
        (nb_dir / "05_ratio_01_vs_10_comparison.png", "So sánh tỷ lệ 0.10 vs 1.00 (có NearMiss v1)", "05_ratio_01_vs_10_comparison.png"),
        (nb_dir / "06_pr_curves_5fold_cv.png", "Đường cong PR 5-Fold CV (Notebook)", "06_pr_curves_5fold_cv.png"),
        (nb_dir / "07_confusion_matrices_grid.png", "Lưới ma trận nhầm lẫn (Notebook)", "07_confusion_matrices_grid.png"),
    ]
    avail_nb = [item for item in nb_items if item[0].exists()]
    if avail_nb:
        with card_box("diag_nb"):
            render_card_head(
                "Biểu đồ đối chiếu riêng từ Notebook (.ipynb)",
                "Thực nghiệm 7 phương pháp gồm cả NearMiss (v1) tại tỷ lệ 0.10 vs 1.00 trên 5-Fold CV",
            )
            with st.expander("Mở thư viện biểu đồ Notebook (NearMiss v1 & so sánh 0.1 vs 1.0)", expanded=False):
                nb_c1, nb_c2 = st.columns(2, gap="medium")
                with nb_c1:
                    if nb_items[0][0].exists():
                        render_figure_stage(nb_items[0][0], nb_items[0][1], nb_items[0][2])
                with nb_c2:
                    if nb_items[1][0].exists():
                        render_figure_stage(nb_items[1][0], nb_items[1][1], nb_items[1][2])
                if nb_items[2][0].exists():
                    render_figure_stage(nb_items[2][0], nb_items[2][1], nb_items[2][2])


def render_deep_dive_tab(df: pd.DataFrame):
    """Page 03: Deep-dive analysis structured into 5 clean pill sub-tabs."""
    render_page_head(
        "03 · PHÂN TÍCH CHUYÊN SÂU XỬ LÝ MẤT CÂN BẰNG",
        "Cơ chế Resampling, Độ nhạy Tỷ lệ & Phân tích Lỗi chuyên sâu",
        "Quan sát trực tiếp cách Imbalanced-learn biến đổi không gian mẫu Train, ảnh hưởng tỷ lệ, chi phí tài chính, k_neighbors, lỗi FN và 4 biểu đồ chẩn đoán chống rò rỉ.",
    )

    sub_t1, sub_t2, sub_t3, sub_t4, sub_t5 = st.tabs([
        "01 · Không gian mẫu & Tỷ lệ",
        "02 · Ngưỡng & Chi phí",
        "03 · k_neighbors & Đặc trưng",
        "04 · Lỗi bỏ sót (FN)",
        "05 · Chẩn đoán & Học tập",
    ])

    with sub_t1:
        _render_deep_subtab_geometry_and_ratio(df)
    with sub_t2:
        _render_deep_subtab_threshold_and_cost()
    with sub_t3:
        _render_deep_subtab_k_and_features(df)
    with sub_t4:
        _render_deep_subtab_fn_errors()
    with sub_t5:
        _render_deep_subtab_diagnostics()


def _apply_inference_preset(row_dict: dict, amount_override: float | None = None, time_override: float | None = None):
    st.session_state["inf_amount"] = float(amount_override if amount_override is not None else row_dict.get("Amount", 42.50))
    st.session_state["inf_time"] = float(time_override if time_override is not None else row_dict.get("Time", 35400.0))
    for col_name in PCA_COLS:
        st.session_state[f"inf_{col_name}"] = float(row_dict.get(col_name, 0.0))


def _reset_threshold_state(key: str, value: float):
    st.session_state[key] = float(value)


@st.cache_data
def _get_inference_presets(df: pd.DataFrame) -> dict:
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
    presets = _get_inference_presets(df)

    if "inf_amount" not in st.session_state:
        _apply_inference_preset(presets["default"])

    left_col, right_col = st.columns([1.15, 1.0], gap="medium")

    with left_col:
        with card_box("inf_inputs"):
            render_card_head("Tham số giao dịch đầu vào", "Nạp kịch bản mẫu hoặc chỉnh PCA")

            p_col1, p_col2, p_col3 = st.columns(3, gap="small")
            with p_col1:
                st.button(
                    "Hợp lệ · $42.5",
                    use_container_width=True,
                    key="inf_preset_legit",
                    on_click=_apply_inference_preset,
                    args=(presets["legit"], 42.50, 35400.0),
                )
            with p_col2:
                st.button(
                    "Đêm · $750",
                    use_container_width=True,
                    key="inf_preset_night",
                    on_click=_apply_inference_preset,
                    args=(presets["night"], 750.00, 14200.0),
                )
            with p_col3:
                st.button(
                    "Thử thẻ · $2.99",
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

            th_col1, th_col2 = st.columns([2.2, 0.95], gap="small")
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
                    f"Tối ưu ({rec_th:.2f})",
                    use_container_width=True,
                    key="inf_reset_opt_th",
                    on_click=_reset_threshold_state,
                    args=("inf_threshold_slider", rec_th),
                )

            render_card_head("Tín hiệu ẩn trọng yếu (PCA)", "Các thành phần nhạy cảm nhất")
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
                            pca_inputs[col_name] = st.number_input(col_name, format="%.3f", key=f"inf_{col_name}")
                        sec_idx += 1

            st.button("Đánh giá lại giao dịch", type="primary", use_container_width=True, key="inf_re_eval_btn")

    with right_col:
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
            status_badge = '<span class="v-badge v-badge--fraud"><span class="dot dot--fraud" style="margin:0;"></span>CHẶN GIAO DỊCH (GIAN LẬN)</span>'
            bar_color = "#e11d48"
            directive = "Phát hiện độ lệch nghiêm trọng tại các thành phần PCA đặc trưng. Khuyến nghị chặn tức thời và yêu cầu xác thực sinh trắc học."
        elif prob >= max(0.25, threshold * 0.6):
            status_badge = '<span class="v-badge v-badge--warn"><span class="dot dot--warn" style="margin:0;"></span>XEM XÉT (NGHI NGỜ)</span>'
            bar_color = "#d97706"
            directive = "Xác suất tiệm cận ngưỡng cảnh báo. Khuyến nghị kích hoạt bước xác thực bổ sung 3D-Secure 2.0 (OTP)."
        else:
            status_badge = '<span class="v-badge v-badge--legit"><span class="dot dot--legit" style="margin:0;"></span>PHÊ DUYỆT (HỢP LỆ)</span>'
            bar_color = "#2563eb"
            directive = "Giao dịch nằm trong vùng phân bố thông thường. Cho phép thông qua tự động."

        gauge_svg = _build_svg_risk_gauge(prob_pct, threshold_pct, bar_color)
        render_html(
            f"""
            <div class="verdict-card" style="border-top: 3px solid {bar_color};">
                <div class="verdict-top">
                    {status_badge}
                    <span class="mono-num" style="font-size:12px; color:var(--ink-muted);">Độ trễ: {latency_ms:.2f} ms</span>
                </div>
                <div class="gauge-wrap">{gauge_svg}</div>
                <table class="v-kv">
                    <tr><td class="v-kv-k">Ngưỡng quyết định</td><td class="v-kv-v">{threshold:.2f}</td></tr>
                    <tr><td class="v-kv-k">Giá trị giao dịch</td><td class="v-kv-v">${tx_amount:,.2f}</td></tr>
                    <tr><td class="v-kv-k">Tín hiệu V14 / V12</td><td class="v-kv-v">{pca_inputs['V14']:.3f} / {pca_inputs['V12']:.3f}</td></tr>
                </table>
                <div class="v-directive" style="border-left: 3px solid {bar_color};">{directive}</div>
            </div>
            """
        )

        drivers_df = _compute_local_risk_drivers(df, preprocessor, model, tx_scaled)
        if not drivers_df.empty:
            with card_box("inf_drivers"):
                render_card_head("Tín hiệu rủi ro cục bộ", "Top-8 · |Z-score| × Importance")
                drivers_plot = drivers_df.copy()
                drivers_plot["_pct_lbl"] = drivers_plot["ContributionPct"].map(lambda v: f"{v:.1f}%")
                max_contrib = float(drivers_plot["ContributionPct"].max()) if not drivers_plot.empty else 50.0
                driver_bars = (
                    alt.Chart(drivers_plot)
                    .mark_bar(cornerRadius=4, height=17)
                    .encode(
                        x=alt.X("ContributionPct:Q", title="Tỷ trọng đóng góp (%)", scale=alt.Scale(domain=[0, max(max_contrib * 1.24, 12.0)])),
                        y=alt.Y("Feature:N", title="", sort="-x"),
                        color=alt.Color(
                            "Direction:N",
                            scale=alt.Scale(domain=["Đẩy tăng rủi ro", "Gần mức bình thường"], range=["#e11d48", "#2563eb"]),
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
                    .mark_text(align="left", dx=6, color="#0f172a", font="JetBrains Mono, monospace", fontSize=11, fontWeight=600)
                    .encode(x="ContributionPct:Q", y=alt.Y("Feature:N", sort="-x"), text="_pct_lbl:N")
                )
                st.altair_chart(style_altair(driver_bars + driver_txt, height=230), use_container_width=True)


def render_inference_tab(df: pd.DataFrame):
    render_page_head(
        "04A · GIÁM SÁT TRỰC TIẾP (LIVE INFERENCE)",
        "Chấm điểm rủi ro giao dịch theo thời gian thực",
        "Nạp nhanh kịch bản mẫu hoặc hiệu chỉnh vector PCA để quan sát đồng hồ xác suất rủi ro và tín hiệu đóng góp cục bộ.",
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
    batch_df = _df.head(30).copy()
    feature_cols = [c for c in batch_df.columns if c != TARGET_COL]
    tx_scaled = _preprocessor.transform(batch_df[feature_cols])
    probs = _model.predict_proba(tx_scaled)[:, 1]
    return batch_df, probs


@st.fragment
def _render_batch_scanner_fragment(df: pd.DataFrame, preprocessor, model, rec_batch_th: float):
    with card_box("batch_upload"):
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
        batch_df, probs, err_msg = _score_batch_csv(uploaded_file.getvalue(), preprocessor, model, model_mtime)
        if err_msg:
            st.error(err_msg)
            return
    elif st.session_state.get("batch_use_sample", False):
        if SAMPLE_DATA_FILE.exists():
            sample_bytes = SAMPLE_DATA_FILE.read_bytes()
            batch_df, probs, err_msg = _score_batch_csv(sample_bytes, preprocessor, model, model_mtime)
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
            <div class="kpi-grid" style="margin-top: 14px;">
                <div class="kpi-card">
                    <div class="kpi-top"><span class="kpi-lbl">Tổng giao dịch quét</span><span class="kpi-icon">{ICON_DATABASE}</span></div>
                    <div class="kpi-val">{len(batch_df):,}</div>
                    <div class="kpi-sub">Ngưỡng: {batch_threshold:.2f}</div>
                </div>
                <div class="kpi-card kpi-card--alert">
                    <div class="kpi-top"><span class="kpi-lbl">Giao dịch bị gắn cờ</span><span class="kpi-icon kpi-icon--fraud">{ICON_ALERT}</span></div>
                    <div class="kpi-val" style="color: var(--fraud);">{n_flagged:,}</div>
                    <div class="kpi-sub">{n_flagged/max(len(batch_df), 1)*100:.2f}% tổng lô</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-top"><span class="kpi-lbl">Giá trị rủi ro chặn được</span><span class="kpi-icon kpi-icon--warn">{ICON_SHIELD}</span></div>
                    <div class="kpi-val" style="color: var(--warn);">${risk_vol:,.2f}</div>
                    <div class="kpi-sub">Tổng tiền gắn cờ</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-top"><span class="kpi-lbl">Tổng giá trị lô</span><span class="kpi-icon kpi-icon--cobalt">{ICON_ACTIVITY}</span></div>
                    <div class="kpi-val">${total_vol:,.2f}</div>
                    <div class="kpi-sub">Quy mô giao dịch</div>
                </div>
            </div>
            """
        )

        with card_box("batch_hist"):
            render_card_head("Phân bố xác suất rủi ro toàn lô (%)", f"Đường đứt nét tại ngưỡng cắt {batch_threshold * 100:.0f}%")
            hist_df = pd.DataFrame({
                "RiskPct": probs * 100.0,
                "Segment": np.where(preds == 1, "Bị gắn cờ (Gian lận)", "Hợp lệ"),
            })
            hist_bars = (
                alt.Chart(hist_df)
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, opacity=0.90)
                .encode(
                    x=alt.X("RiskPct:Q", bin=alt.Bin(step=5, extent=[0, 100]), title="Xác suất rủi ro (%)"),
                    y=alt.Y("count():Q", title="Số giao dịch"),
                    color=alt.Color(
                        "Segment:N",
                        title="Phân loại",
                        scale=alt.Scale(domain=["Hợp lệ", "Bị gắn cờ (Gian lận)"], range=["#2563eb", "#e11d48"]),
                    ),
                    tooltip=[alt.Tooltip("count():Q", title="Số giao dịch"), "Segment"],
                )
            )
            th_rule = alt.Chart(pd.DataFrame({"x": [batch_threshold * 100.0]})).mark_rule(strokeDash=[5, 4], color="#0f172a", strokeWidth=1.8).encode(x="x:Q")
            st.altair_chart(style_altair(hist_bars + th_rule, height=205), use_container_width=True)

        with card_box("batch_table"):
            render_card_head("Danh sách kết quả kiểm toán", "Lọc theo phân loại rủi ro")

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
    render_page_head(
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

    active_tab = render_sidebar_navigation(df=df, model_ready=model_ready, best_row=best_row)
    render_command_bar(
        active_tab=active_tab,
        model_ready=model_ready,
        best_row=best_row,
        n_total=n_total,
        fraud_pct=fraud_pct,
    )

    if active_tab == "01 · Tổng quan & EDA":
        render_eda_tab(df)
    elif active_tab == "02 · Benchmark Imbalanced-learn":
        render_benchmark_tab(df)
    elif active_tab == "03 · Phân tích chuyên sâu":
        render_deep_dive_tab(df)
    else:
        render_inference_combined_tab(df)


if __name__ == "__main__":
    main()
