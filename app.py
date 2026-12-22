import html
import os
from pathlib import Path
import re
from typing import Dict, List, Literal, Optional, Tuple

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langsmith import traceable
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
import numpy as np
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue
from sentence_transformers import CrossEncoder
import streamlit as st

# ==================================================
# 1. PAGE CONFIGURATION & PATHS
# ==================================================

st.set_page_config(
    page_title="Tenant–Landlord Query Resolution Assistant",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Support either GOOGLE_API_KEY (primary) or GEMINI_API_KEY in .env
if not os.getenv("GOOGLE_API_KEY") and os.getenv("GEMINI_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY", "")

API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

# Auto-detect whether Tenancy_qdrant.db sits inside Data/ or project root
if (BASE_DIR / "Data" / "Tenancy_qdrant.db").exists():
    QDRANT_PATH = BASE_DIR / "Data" / "Tenancy_qdrant.db"
else:
    QDRANT_PATH = BASE_DIR / "Tenancy_qdrant.db"

IMAGE_PATH = BASE_DIR / "assets" / "tenancy_banner.png"
COLLECTION_NAME = "tenancy_act_hybrid"


# ==================================================
# 2. DESIGN SYSTEM — LIQUID GLASS (DARK DEFAULT + LIGHT)
# ==================================================

APP_CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap');

/* ---- DARK MODE TOKENS (DEFAULT — Deep Spruce Slate & Burnished Brass) ---- */
:root,
:root[data-theme="dark"] {
    color-scheme: dark;

    --canvas-base: #091214;
    --canvas-image:
        radial-gradient(ellipse 70% 56% at 90% 2%, rgba(206, 156, 78, 0.22) 0%, rgba(168, 121, 52, 0.08) 42%, transparent 74%),
        radial-gradient(ellipse 76% 68% at 6% 32%, rgba(36, 114, 102, 0.36) 0%, rgba(20, 68, 64, 0.14) 48%, transparent 78%),
        radial-gradient(ellipse 62% 52% at 62% 96%, rgba(42, 92, 84, 0.24) 0%, transparent 70%),
        linear-gradient(154deg, #0e1c1f 0%, #091316 46%, #0b191a 78%, #131915 100%);

    --dock-fade: linear-gradient(
        180deg,
        rgba(9, 18, 20, 0) 0%,
        rgba(9, 18, 20, 0.72) 45%,
        rgba(9, 18, 20, 0.90) 100%
    );

    --ink: #f2eee6;
    --ink-secondary: #c1cec9;
    --ink-muted: #8a9e97;

    --accent: #d8ac5e;
    --accent-hover: #e5bd73;
    --accent-ink: #101715;
    --accent-soft: rgba(216, 172, 94, 0.13);
    --accent-border: rgba(216, 172, 94, 0.36);

    --secondary: #62b8a2;
    --secondary-soft: rgba(98, 184, 162, 0.12);
    --secondary-border: rgba(98, 184, 162, 0.30);

    --glass-bg: rgba(18, 31, 33, 0.62);
    --glass-bg-strong: rgba(22, 37, 39, 0.74);
    --glass-bg-recessed: rgba(10, 19, 21, 0.56);
    --glass-bg-hover: rgba(30, 49, 51, 0.76);
    --glass-sheen-a: rgba(255, 250, 238, 0.08);
    --glass-sheen-b: rgba(12, 24, 26, 0.24);
    --glass-border: rgba(224, 236, 231, 0.14);
    --glass-edge-top: rgba(255, 247, 228, 0.24);
    --glass-edge-left: rgba(255, 252, 245, 0.10);
    --glass-edge-bottom: rgba(88, 174, 154, 0.16);
    --glass-divider: rgba(224, 236, 231, 0.10);
    --glass-divider-strong: rgba(224, 236, 231, 0.18);

    --shadow-drop: rgba(0, 0, 0, 0.54);
    --shadow-ambient: rgba(0, 0, 0, 0.28);

    --avatar-assistant-bg: #d8ac5e;
    --avatar-assistant-fg: #101715;
    --avatar-user-bg: rgba(224, 236, 231, 0.14);
    --avatar-user-fg: #f2eee6;

    --code-bg: rgba(242, 238, 230, 0.09);
    --code-fg: #edd8ad;

    --skeleton-base: rgba(242, 238, 230, 0.07);
    --skeleton-sheen: rgba(255, 248, 230, 0.19);

    --alert-error-bg: rgba(132, 46, 42, 0.34);
    --alert-error-border: rgba(228, 122, 114, 0.42);
    --alert-info-bg: rgba(24, 62, 56, 0.44);
    --alert-info-border: rgba(98, 184, 162, 0.38);

    --scrollbar-thumb: rgba(224, 236, 231, 0.22);
    --scrollbar-thumb-hover: rgba(216, 172, 94, 0.46);
    --popover-bg: rgba(17, 29, 31, 0.94);

    --r-lg: 18px;
    --r-md: 11px;
    --r-sm: 7px;
    --r-pill: 999px;

    --font-serif: 'Source Serif 4', Georgia, serif;
    --font-sans: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    --font-mono: 'IBM Plex Mono', ui-monospace, SFMono-Regular, monospace;
}

/* ---- LIGHT MODE TOKENS (Warm Alabaster, Deep Forest & Aged Brass) ---- */
:root[data-theme="light"] {
    color-scheme: light;

    --canvas-base: #e7e1d5;
    --canvas-image:
        radial-gradient(ellipse 72% 58% at 90% 2%, rgba(216, 171, 98, 0.34) 0%, rgba(216, 171, 98, 0.10) 44%, transparent 74%),
        radial-gradient(ellipse 78% 68% at 6% 32%, rgba(92, 152, 138, 0.32) 0%, rgba(112, 164, 150, 0.11) 50%, transparent 78%),
        radial-gradient(ellipse 64% 52% at 62% 96%, rgba(168, 142, 102, 0.18) 0%, transparent 70%),
        linear-gradient(154deg, #f2ede2 0%, #e1e9e3 48%, #ebe3d3 100%);

    --dock-fade: linear-gradient(
        180deg,
        rgba(231, 225, 213, 0) 0%,
        rgba(231, 225, 213, 0.78) 45%,
        rgba(227, 221, 209, 0.94) 100%
    );

    --ink: #12211d;
    --ink-secondary: #374d47;
    --ink-muted: #566b65;

    --accent: #164b3d;
    --accent-hover: #0f382e;
    --accent-ink: #f8f5ee;
    --accent-soft: rgba(22, 75, 61, 0.08);
    --accent-border: rgba(22, 75, 61, 0.28);

    --secondary: #8c6322;
    --secondary-soft: rgba(140, 99, 34, 0.10);
    --secondary-border: rgba(140, 99, 34, 0.30);

    --glass-bg: rgba(255, 253, 248, 0.62);
    --glass-bg-strong: rgba(255, 254, 251, 0.78);
    --glass-bg-recessed: rgba(224, 232, 227, 0.56);
    --glass-bg-hover: rgba(255, 255, 255, 0.86);
    --glass-sheen-a: rgba(255, 255, 255, 0.54);
    --glass-sheen-b: rgba(232, 238, 234, 0.26);
    --glass-border: rgba(18, 33, 29, 0.11);
    --glass-edge-top: rgba(255, 255, 255, 0.96);
    --glass-edge-left: rgba(255, 255, 255, 0.74);
    --glass-edge-bottom: rgba(22, 75, 61, 0.09);
    --glass-divider: rgba(18, 33, 29, 0.10);
    --glass-divider-strong: rgba(18, 33, 29, 0.18);

    --shadow-drop: rgba(18, 33, 29, 0.14);
    --shadow-ambient: rgba(18, 33, 29, 0.06);

    --avatar-assistant-bg: #164b3d;
    --avatar-assistant-fg: #f8f5ee;
    --avatar-user-bg: rgba(18, 33, 29, 0.11);
    --avatar-user-fg: #12211d;

    --code-bg: rgba(18, 33, 29, 0.07);
    --code-fg: #164b3d;

    --skeleton-base: rgba(18, 33, 29, 0.07);
    --skeleton-sheen: rgba(255, 255, 255, 0.80);

    --alert-error-bg: rgba(180, 56, 48, 0.11);
    --alert-error-border: rgba(180, 56, 48, 0.34);
    --alert-info-bg: rgba(22, 75, 61, 0.08);
    --alert-info-border: rgba(22, 75, 61, 0.26);

    --scrollbar-thumb: rgba(18, 33, 29, 0.20);
    --scrollbar-thumb-hover: rgba(22, 75, 61, 0.44);
    --popover-bg: rgba(252, 250, 244, 0.96);
}

/* ---- View Transition API: Circular reveal emanating from toggle button ---- */
::view-transition-old(root),
::view-transition-new(root) {
    animation: none;
    mix-blend-mode: normal;
}

::view-transition-old(root) {
    z-index: 1;
}

::view-transition-new(root) {
    z-index: 9999;
}

html.mta-vt-active *,
html.mta-vt-active *::before,
html.mta-vt-active *::after {
    transition: none !important;
}

div[data-testid="stElementContainer"]:has(style),
div[data-testid="stElementContainer"]:has(#mta-script-anchor) {
    display: none !important;
    margin: 0 !important;
    padding: 0 !important;
    height: 0 !important;
}

#mta-script-anchor {
    display: none;
}

section[data-testid="stSidebar"],
button[data-testid="collapsedControl"],
div[data-testid="stSidebarCollapsedControl"],
div[data-testid="stDecoration"],
.stAppDeployButton,
[data-testid="stAppDeployButton"] {
    display: none !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
    pointer-events: none;
}

[data-testid="stToolbar"] {
    pointer-events: auto;
    right: 124px !important;
    top: 15px !important;
    opacity: 0.42;
    transition: opacity 160ms ease;
}

[data-testid="stToolbar"]:hover,
[data-testid="stToolbar"]:focus-within {
    opacity: 1;
}

[data-testid="stToolbar"] button {
    color: var(--ink-secondary) !important;
}

html,
body,
[data-testid="stApp"],
[data-testid="stAppViewContainer"] {
    background-color: var(--canvas-base) !important;
    background-image: var(--canvas-image) !important;
    background-attachment: fixed !important;
    background-size: cover !important;
    color: var(--ink) !important;
    font-family: var(--font-sans);
}

[data-testid="stMain"],
[data-testid="stMainBlockContainer"],
.block-container {
    background: transparent !important;
}

[data-testid="stMainBlockContainer"],
.block-container {
    max-width: 1080px;
    padding-top: 3.1rem;
    padding-bottom: 3.5rem;
}

::-webkit-scrollbar {
    width: 9px;
    height: 9px;
}

::-webkit-scrollbar-track {
    background: transparent;
}

::-webkit-scrollbar-thumb {
    background: var(--scrollbar-thumb);
    border-radius: var(--r-pill);
    border: 2px solid transparent;
    background-clip: padding-box;
}

::-webkit-scrollbar-thumb:hover {
    background: var(--scrollbar-thumb-hover);
    border: 2px solid transparent;
    background-clip: padding-box;
}

/* ---- Persistent Top-Right Liquid-Glass Theme Toggle ---- */
#mta-theme-toggle {
    position: fixed;
    top: 15px;
    right: 22px;
    z-index: 99998;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    height: 36px;
    padding: 0 14px 0 11px;
    border-radius: var(--r-pill);
    border: 1px solid var(--glass-border);
    background: linear-gradient(155deg, var(--glass-sheen-a) 0%, var(--glass-bg-strong) 60%, var(--glass-sheen-b) 100%);
    backdrop-filter: blur(24px) saturate(165%);
    -webkit-backdrop-filter: blur(24px) saturate(165%);
    box-shadow:
        inset 0 1px 0 var(--glass-edge-top),
        inset 1px 0 0 var(--glass-edge-left),
        inset 0 -1px 0 var(--glass-edge-bottom),
        0 10px 24px -8px var(--shadow-drop),
        0 2px 6px var(--shadow-ambient);
    color: var(--ink);
    font-family: var(--font-sans);
    font-size: 0.82rem;
    font-weight: 500;
    letter-spacing: 0.01em;
    cursor: pointer;
    user-select: none;
    transition: transform 160ms ease, border-color 160ms ease, background-color 160ms ease;
}

#mta-theme-toggle:hover {
    transform: translateY(-1px);
    border-color: var(--accent-border);
}

#mta-theme-toggle:active {
    transform: translateY(0) scale(0.97);
}

#mta-theme-toggle:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 3px;
}

#mta-theme-toggle .mta-toggle-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 16px;
    height: 16px;
    color: var(--accent);
    transition: transform 320ms cubic-bezier(0.22, 1, 0.36, 1);
}

#mta-theme-toggle.is-spinning .mta-toggle-icon {
    transform: rotate(180deg) scale(0.9);
}

#mta-vt-fallback {
    position: fixed;
    inset: 0;
    z-index: 99997;
    pointer-events: none;
    opacity: 0;
}

/* ---- Targeted Typography ---- */
h1, h2, h3 {
    font-family: var(--font-serif);
    color: var(--ink);
    letter-spacing: -0.02em;
}

p, li, label, textarea, input {
    font-family: var(--font-sans);
    color: var(--ink);
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: var(--ink-muted) !important;
    font-size: 0.82rem !important;
}

hr,
[data-testid="stDivider"] hr {
    border: none !important;
    border-top: 1px solid var(--glass-divider) !important;
}

code {
    font-family: var(--font-mono);
    font-size: 0.84em;
    background: var(--code-bg);
    color: var(--code-fg);
    padding: 0.14rem 0.42rem;
    border-radius: 6px;
}

/* ---- Masthead ---- */
.masthead {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 28px;
    padding-bottom: 22px;
    border-bottom: 1px solid var(--glass-divider-strong);
}

.masthead-title {
    font-family: var(--font-serif);
    font-size: clamp(1.95rem, 3.3vw, 2.58rem);
    font-weight: 600;
    line-height: 1.09;
    letter-spacing: -0.028em;
    color: var(--ink);
    margin: 0;
}

.masthead-sub {
    font-family: var(--font-sans);
    font-size: 0.96rem;
    line-height: 1.54;
    color: var(--ink-secondary);
    margin: 10px 0 0 0;
    max-width: 62ch;
}

.masthead-meta {
    font-family: var(--font-mono);
    font-size: 0.77rem;
    line-height: 1.72;
    color: var(--ink-muted);
    text-align: right;
    white-space: nowrap;
    flex-shrink: 0;
    padding-left: 18px;
    border-left: 1px solid var(--glass-divider);
}

.masthead-meta-primary {
    color: var(--accent);
    font-weight: 500;
}

/* ---- Unified Liquid-Glass Ledger ---- */
.ledger-surface {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    background: linear-gradient(155deg, var(--glass-sheen-a) 0%, var(--glass-bg) 52%, var(--glass-sheen-b) 100%);
    backdrop-filter: blur(28px) saturate(168%);
    -webkit-backdrop-filter: blur(28px) saturate(168%);
    border: 1px solid var(--glass-border);
    border-radius: var(--r-lg);
    box-shadow:
        inset 0 1px 0 var(--glass-edge-top),
        inset 1px 0 0 var(--glass-edge-left),
        inset 0 -1px 0 var(--glass-edge-bottom),
        0 18px 44px -16px var(--shadow-drop),
        0 4px 12px -2px var(--shadow-ambient);
    margin: 22px 0 26px 0;
    overflow: hidden;
}

.ledger-cell {
    padding: 20px 24px;
    text-align: left;
}

.ledger-cell + .ledger-cell {
    border-left: 1px solid var(--glass-divider);
}

.ledger-key {
    font-family: var(--font-sans);
    font-size: 0.80rem;
    font-weight: 500;
    color: var(--ink-muted);
    margin-bottom: 7px;
}

.ledger-figure {
    font-family: var(--font-mono);
    font-size: 1.09rem;
    font-weight: 500;
    color: var(--accent);
    font-variant-numeric: tabular-nums;
    margin-bottom: 6px;
    letter-spacing: -0.01em;
}

.ledger-note {
    font-family: var(--font-sans);
    font-size: 0.85rem;
    line-height: 1.48;
    color: var(--ink-secondary);
}

/* ---- Editorial Hairline Tabs ---- */
div[data-baseweb="tab-list"] {
    gap: 28px;
    border-bottom: 1px solid var(--glass-divider) !important;
    padding-bottom: 0;
    margin-bottom: 22px;
    background: transparent !important;
}

button[data-baseweb="tab"] {
    font-family: var(--font-sans) !important;
    font-size: 0.92rem !important;
    font-weight: 500 !important;
    color: var(--ink-muted) !important;
    padding: 10px 2px 13px 2px !important;
    background: transparent !important;
    border: none !important;
}

button[data-baseweb="tab"]:hover {
    color: var(--ink-secondary) !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--ink) !important;
    font-weight: 600 !important;
}

button[data-baseweb="tab"]:focus-visible {
    outline: 2px solid var(--accent) !important;
    outline-offset: 2px !important;
    border-radius: 4px;
}

div[data-baseweb="tab-highlight"] {
    background-color: var(--accent) !important;
    height: 2px !important;
}

div[data-baseweb="tab-border"] {
    background-color: var(--glass-divider) !important;
}

/* ---- Section Headings ---- */
.workspace-head {
    font-family: var(--font-serif);
    font-size: 1.34rem;
    font-weight: 600;
    color: var(--ink);
    margin: 0;
    line-height: 1.24;
}

.workspace-lead {
    font-family: var(--font-sans);
    font-size: 0.92rem;
    line-height: 1.52;
    color: var(--ink-secondary);
    margin: 5px 0 0 0;
    width: 100%;
    max-width: none;
}

/* ---- Frosted Buttons ---- */
div.stButton > button {
    background: linear-gradient(155deg, var(--glass-sheen-a) 0%, var(--glass-bg) 56%, var(--glass-sheen-b) 100%) !important;
    backdrop-filter: blur(22px) saturate(160%) !important;
    -webkit-backdrop-filter: blur(22px) saturate(160%) !important;
    color: var(--ink) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: var(--r-md) !important;
    box-shadow:
        inset 0 1px 0 var(--glass-edge-top),
        inset 1px 0 0 var(--glass-edge-left),
        inset 0 -1px 0 var(--glass-edge-bottom),
        0 8px 20px -10px var(--shadow-drop),
        0 2px 5px var(--shadow-ambient) !important;
    padding: 12px 16px !important;
    min-height: 52px;
    text-align: left !important;
    justify-content: flex-start !important;
    line-height: 1.44 !important;
    transition: transform 160ms ease, border-color 160ms ease, background-color 160ms ease !important;
}

div.stButton > button p {
    font-family: var(--font-sans) !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    color: var(--ink) !important;
    text-align: left !important;
    margin: 0 !important;
}

div.stButton > button:hover {
    background: linear-gradient(155deg, var(--glass-sheen-a) 0%, var(--glass-bg-hover) 100%) !important;
    border-color: var(--accent-border) !important;
    transform: translateY(-2px);
}

div.stButton > button:active {
    transform: translateY(0);
}

div.stButton > button:focus-visible {
    outline: 2px solid var(--accent) !important;
    outline-offset: 2px !important;
}

.st-key-lookup_fetch_btn button {
    background: var(--accent) !important;
    border-color: var(--accent) !important;
    backdrop-filter: none !important;
    min-height: 42px;
    padding: 9px 20px !important;
    justify-content: center !important;
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.24),
        0 10px 22px -10px var(--shadow-drop) !important;
}

.st-key-lookup_fetch_btn button p {
    color: var(--accent-ink) !important;
    text-align: center !important;
    font-weight: 600 !important;
}

.st-key-lookup_fetch_btn button:hover {
    background: var(--accent-hover) !important;
    border-color: var(--accent-hover) !important;
    transform: translateY(-1px);
}

.st-key-clear_thread_btn button {
    background: var(--glass-bg-recessed) !important;
    box-shadow: inset 0 1px 0 var(--glass-edge-left) !important;
    border: 1px solid var(--glass-divider-strong) !important;
    min-height: 36px;
    padding: 6px 14px !important;
    justify-content: center !important;
    white-space: nowrap;
}

.st-key-clear_thread_btn button p {
    font-size: 0.82rem !important;
    color: var(--ink-secondary) !important;
    text-align: center !important;
}

.st-key-clear_thread_btn button:hover {
    background: var(--glass-bg-hover) !important;
    border-color: var(--accent-border) !important;
}

.st-key-clear_thread_btn button:hover p {
    color: var(--ink) !important;
}

/* ---- Matched Statutory Note Strip ---- */
.provision-strip {
    background: var(--secondary-soft);
    border-left: 3px solid var(--secondary);
    border-radius: 0 var(--r-sm) var(--r-sm) 0;
    padding: 11px 15px;
    margin: 0 0 14px 0;
    font-family: var(--font-sans);
    font-size: 0.86rem;
    line-height: 1.52;
    color: var(--ink);
}

.provision-strip-label {
    font-weight: 600;
    color: var(--secondary);
    display: block;
    margin-bottom: 4px;
}

/* ---- Chat Messages ---- */
[data-testid="stChatMessage"] {
    background: linear-gradient(155deg, var(--glass-sheen-a) 0%, var(--glass-bg-strong) 54%, var(--glass-sheen-b) 100%) !important;
    backdrop-filter: blur(28px) saturate(165%) !important;
    -webkit-backdrop-filter: blur(28px) saturate(165%) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: var(--r-lg) !important;
    box-shadow:
        inset 0 1px 0 var(--glass-edge-top),
        inset 1px 0 0 var(--glass-edge-left),
        inset 0 -1px 0 var(--glass-edge-bottom),
        0 16px 38px -14px var(--shadow-drop),
        0 4px 12px -2px var(--shadow-ambient) !important;
    padding: 20px 24px !important;
    margin-bottom: 16px !important;
    max-width: 100%;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: var(--glass-bg-recessed) !important;
    border-color: var(--glass-divider-strong) !important;
    box-shadow:
        inset 0 1px 0 var(--glass-edge-left),
        0 6px 18px -10px var(--shadow-ambient) !important;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    align-items: center !important;
}

[data-testid="stChatMessage"] [data-testid="stChatMessageContent"] {
    width: 100%;
    min-width: 0;
    padding-top: 0 !important;
    margin-top: 0 !important;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
[data-testid="stExpanderDetails"] [data-testid="stMarkdownContainer"] {
    width: 100%;
    max-width: none;
    font-size: 0.94rem;
    line-height: 1.64;
    color: var(--ink) !important;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p:first-child {
    margin-top: 0 !important;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p:last-child {
    margin-bottom: 0 !important;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ul,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ol {
    margin: 0.45rem 0 0.25rem 1.2rem !important;
    padding-left: 0.35rem !important;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li {
    margin-bottom: 0.42rem !important;
    line-height: 1.56 !important;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li:last-child {
    margin-bottom: 0 !important;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] strong {
    color: var(--ink) !important;
    font-weight: 600;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] a {
    color: var(--accent) !important;
    text-decoration-color: var(--accent-border);
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] blockquote {
    border-left: 3px solid var(--accent-border);
    padding-left: 14px;
    color: var(--ink-secondary);
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] table {
    border-collapse: collapse;
    width: 100%;
    font-size: 0.88rem;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] th,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] td {
    border: 1px solid var(--glass-divider);
    padding: 8px 10px;
    text-align: left;
    color: var(--ink);
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] th {
    background: var(--glass-bg-recessed);
    font-weight: 600;
}

[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"] {
    width: 28px !important;
    height: 28px !important;
    min-width: 28px !important;
    border-radius: var(--r-sm) !important;
}

[data-testid="stChatMessageAvatarAssistant"] {
    background: var(--avatar-assistant-bg) !important;
    color: var(--avatar-assistant-fg) !important;
}

[data-testid="stChatMessageAvatarUser"] {
    background: var(--avatar-user-bg) !important;
    color: var(--avatar-user-fg) !important;
}

/* ---- Bottom Floating Liquid-Glass Composer ---- */
[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {
    background: var(--dock-fade) !important;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
}

[data-testid="stChatInput"] {
    max-width: 1080px;
    margin: 0 auto;
    background: linear-gradient(155deg, var(--glass-sheen-a) 0%, var(--glass-bg-strong) 62%, var(--glass-sheen-b) 100%) !important;
    backdrop-filter: blur(28px) saturate(172%) !important;
    -webkit-backdrop-filter: blur(28px) saturate(172%) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: var(--r-lg) !important;
    box-shadow:
        inset 0 1px 0 var(--glass-edge-top),
        inset 1px 0 0 var(--glass-edge-left),
        inset 0 -1px 0 var(--glass-edge-bottom),
        0 18px 42px -12px var(--shadow-drop) !important;
}

[data-testid="stChatInput"]:focus-within {
    border-color: var(--accent) !important;
    box-shadow:
        inset 0 1px 0 var(--glass-edge-top),
        0 0 0 2px var(--accent-soft),
        0 18px 42px -12px var(--shadow-drop) !important;
}

[data-testid="stChatInput"] textarea {
    font-family: var(--font-sans) !important;
    font-size: 0.94rem !important;
    color: var(--ink) !important;
    background: transparent !important;
    caret-color: var(--accent) !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: var(--ink-muted) !important;
}

[data-testid="stChatInputSubmitButton"] {
    color: var(--accent) !important;
}

/* ---- Selectbox & BaseWeb Dropdown Portal ---- */
div[data-baseweb="select"] > div {
    background: linear-gradient(155deg, var(--glass-sheen-a) 0%, var(--glass-bg-strong) 60%, var(--glass-sheen-b) 100%) !important;
    backdrop-filter: blur(24px) saturate(160%) !important;
    -webkit-backdrop-filter: blur(24px) saturate(160%) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: var(--r-md) !important;
    color: var(--ink) !important;
    box-shadow:
        inset 0 1px 0 var(--glass-edge-top),
        0 6px 18px -10px var(--shadow-drop) !important;
}

div[data-baseweb="select"] span,
div[data-baseweb="select"] input,
div[data-baseweb="select"] svg {
    color: var(--ink) !important;
    fill: var(--ink-secondary) !important;
}

div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
ul[role="listbox"] {
    background: var(--popover-bg) !important;
    backdrop-filter: blur(28px) saturate(170%) !important;
    -webkit-backdrop-filter: blur(28px) saturate(170%) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: var(--r-md) !important;
    box-shadow: 0 22px 48px -14px var(--shadow-drop) !important;
}

li[role="option"] {
    color: var(--ink) !important;
    font-family: var(--font-sans) !important;
    font-size: 0.89rem !important;
    background: transparent !important;
}

li[role="option"]:hover,
li[role="option"][aria-selected="true"] {
    background: var(--accent-soft) !important;
    color: var(--ink) !important;
}

/* ---- Expanders ---- */
[data-testid="stExpander"] {
    width: 100%;
    background: var(--glass-bg-recessed) !important;
    border: 1px solid var(--glass-divider) !important;
    border-radius: var(--r-md) !important;
    margin-top: 4px !important;
    overflow: hidden;
    box-shadow: inset 0 1px 0 var(--glass-edge-left) !important;
}

[data-testid="stExpander"] details {
    background: transparent !important;
}

[data-testid="stExpander"] summary {
    font-family: var(--font-sans) !important;
    font-size: 0.86rem !important;
    font-weight: 500 !important;
    color: var(--ink-secondary) !important;
    background: transparent !important;
    padding: 11px 15px !important;
}

[data-testid="stExpander"] summary:hover {
    color: var(--ink) !important;
}

[data-testid="stExpander"] details[open] > summary {
    border-bottom: 1px solid var(--glass-divider);
    color: var(--ink) !important;
}

[data-testid="stExpanderDetails"] {
    background: transparent !important;
    padding: 14px 16px !important;
}

[data-testid="stExpander"] [data-testid="stExpanderToggleIcon"] svg {
    fill: var(--ink-muted) !important;
    color: var(--ink-muted) !important;
}

/* ---- Section Lookup Frosted Panel ---- */
.lookup-panel {
    background: linear-gradient(155deg, var(--glass-sheen-a) 0%, var(--glass-bg-strong) 52%, var(--glass-sheen-b) 100%);
    backdrop-filter: blur(28px) saturate(168%);
    -webkit-backdrop-filter: blur(28px) saturate(168%);
    border: 1px solid var(--glass-border);
    border-radius: var(--r-lg);
    box-shadow:
        inset 0 1px 0 var(--glass-edge-top),
        inset 1px 0 0 var(--glass-edge-left),
        inset 0 -1px 0 var(--glass-edge-bottom),
        0 18px 42px -14px var(--shadow-drop),
        0 4px 12px -2px var(--shadow-ambient);
    padding: 24px 26px;
    margin: 14px 0 18px 0;
}

.lookup-meta {
    font-family: var(--font-mono);
    font-size: 0.79rem;
    color: var(--accent);
    margin-bottom: 8px;
}

.lookup-heading {
    font-family: var(--font-serif);
    font-size: 1.32rem;
    font-weight: 600;
    color: var(--ink);
    margin: 0 0 9px 0;
}

.lookup-body {
    font-family: var(--font-sans);
    font-size: 0.94rem;
    line-height: 1.58;
    color: var(--ink-secondary);
    width: 100%;
    max-width: none;
    margin: 0;
}

/* ---- Passage & Trace Typography ---- */
.passage-block {
    padding: 4px 0 16px 0;
}

.passage-block + .passage-block {
    border-top: 1px solid var(--glass-divider);
    padding-top: 16px;
}

.passage-block:last-child {
    padding-bottom: 2px;
}

.passage-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
    margin-bottom: 10px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--glass-divider);
}

.passage-head-main {
    min-width: 0;
    flex: 1 1 auto;
}

.passage-chapter {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    letter-spacing: 0.02em;
    color: var(--ink-muted);
    margin-top: 3px;
}

.passage-body {
    width: 100%;
    font-family: var(--font-sans);
    font-size: 0.90rem;
    line-height: 1.62;
    color: var(--ink-secondary);
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    margin: 0;
}

.passage-title {
    font-family: var(--font-sans);
    font-size: 0.87rem;
    font-weight: 600;
    color: var(--ink);
}

.passage-score {
    font-family: var(--font-mono);
    font-size: 0.76rem;
    color: var(--secondary);
    white-space: nowrap;
}

.trace-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
    padding: 4px 0 10px 0;
}

.trace-item-label {
    font-family: var(--font-sans);
    font-size: 0.76rem;
    color: var(--ink-muted);
    margin-bottom: 3px;
}

.trace-item-val {
    font-family: var(--font-mono);
    font-size: 0.83rem;
    color: var(--ink);
    font-variant-numeric: tabular-nums;
}

.trace-row {
    font-family: var(--font-sans);
    font-size: 0.82rem;
    color: var(--ink-secondary);
    padding: 7px 0;
    border-top: 1px solid var(--glass-divider);
}

.trace-row code {
    font-size: 0.80rem;
}

/* ---- Theme-Aware Alerts ---- */
[data-testid="stAlert"] {
    background: var(--alert-info-bg) !important;
    border: 1px solid var(--alert-info-border) !important;
    border-radius: var(--r-md) !important;
    backdrop-filter: blur(18px);
    color: var(--ink) !important;
}

[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {
    background: var(--alert-error-bg) !important;
    border-color: var(--alert-error-border) !important;
}

[data-testid="stAlert"] p {
    color: var(--ink) !important;
}

/* ---- Shimmer Skeleton Loading State ---- */
@keyframes glass-shimmer {
    0% { background-position: 180% 0; }
    100% { background-position: -180% 0; }
}

.skeleton-wrap {
    padding: 4px 0;
}

.skeleton-status {
    font-family: var(--font-mono);
    font-size: 0.78rem;
    color: var(--ink-muted);
    margin-bottom: 12px;
}

.skeleton-line {
    height: 11px;
    border-radius: 6px;
    margin-bottom: 10px;
    background: linear-gradient(
        90deg,
        var(--skeleton-base) 20%,
        var(--skeleton-sheen) 50%,
        var(--skeleton-base) 80%
    );
    background-size: 200% 100%;
    animation: glass-shimmer 1.6s ease-in-out infinite;
}

.skeleton-line.w92 { width: 92%; }
.skeleton-line.w78 { width: 78%; }
.skeleton-line.w54 { width: 54%; margin-bottom: 0; }

/* ---- Footer ---- */
.site-footer {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 24px;
    margin-top: 36px;
    padding-top: 18px;
    border-top: 1px solid var(--glass-divider);
    font-family: var(--font-sans);
    font-size: 0.80rem;
    line-height: 1.5;
    color: var(--ink-muted);
}

.site-footer-stack {
    font-family: var(--font-mono);
    font-size: 0.76rem;
    color: var(--ink-muted);
    white-space: nowrap;
}

@media (prefers-reduced-motion: reduce) {
    .skeleton-line {
        animation: none;
        background: var(--skeleton-base);
    }
    div.stButton > button,
    #mta-theme-toggle,
    #mta-theme-toggle .mta-toggle-icon {
        transition: none !important;
    }
}

@media (max-width: 820px) {
    .masthead,
    .site-footer {
        flex-direction: column;
        align-items: flex-start;
        gap: 12px;
    }
    .masthead-meta {
        text-align: left;
        padding-left: 0;
        border-left: none;
    }
    .ledger-surface {
        grid-template-columns: 1fr;
    }
    .ledger-cell + .ledger-cell {
        border-left: none;
        border-top: 1px solid var(--glass-divider);
    }
    .trace-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

@media (max-width: 640px) {
    [data-testid="stToolbar"] {
        right: 76px !important;
    }
    #mta-theme-toggle {
        padding: 0;
        width: 36px;
        justify-content: center;
    }
    #mta-theme-toggle .mta-toggle-label {
        display: none;
    }
}
</style>
"""

THEME_SCRIPT = r"""
<span id="mta-script-anchor" hidden></span>
<script>
(function () {
    const STORAGE_KEY = "mta_theme";
    const root = document.documentElement;

    const SUN_SVG =
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
        '<circle cx="12" cy="12" r="4"></circle>' +
        '<path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41' +
        'M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"></path></svg>';

    const MOON_SVG =
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
        '<path d="M21 12.79A9 9 0 1 1 11.21 3a7 7 0 0 0 9.79 9.79z"></path></svg>';

    function readSavedTheme() {
        try {
            const v = window.localStorage.getItem(STORAGE_KEY);
            return v === "light" ? "light" : "dark";
        } catch (err) {
            return "dark";
        }
    }

    function saveTheme(theme) {
        try {
            window.localStorage.setItem(STORAGE_KEY, theme);
        } catch (err) {
            /* storage unavailable */
        }
    }

    function syncButton(btn, theme) {
        if (!btn) return;
        const isDark = theme === "dark";
        const iconSpan = btn.querySelector(".mta-toggle-icon");
        const labelSpan = btn.querySelector(".mta-toggle-label");
        if (iconSpan) iconSpan.innerHTML = isDark ? SUN_SVG : MOON_SVG;
        if (labelSpan) labelSpan.textContent = isDark ? "Light" : "Dark";
        btn.setAttribute("aria-label", isDark ? "Switch to light mode" : "Switch to dark mode");
        btn.setAttribute("aria-pressed", String(!isDark));
        btn.setAttribute("title", isDark ? "Switch to light mode" : "Switch to dark mode");
        btn.dataset.themeState = theme;
    }

    function applyTheme(theme) {
        root.setAttribute("data-theme", theme);
        saveTheme(theme);
        syncButton(document.getElementById("mta-theme-toggle"), theme);
    }

    const initialTheme = readSavedTheme();
    root.setAttribute("data-theme", initialTheme);

    function runFallbackReveal(nextTheme, x, y, endRadius) {
        let overlay = document.getElementById("mta-vt-fallback");
        if (!overlay) {
            overlay = document.createElement("div");
            overlay.id = "mta-vt-fallback";
            document.body.appendChild(overlay);
        }
        overlay.style.background = nextTheme === "dark" ? "#091214" : "#e7e1d5";
        overlay.style.opacity = "1";
        overlay.style.clipPath = `circle(0px at ${x}px ${y}px)`;

        const anim = overlay.animate(
            [
                { clipPath: `circle(0px at ${x}px ${y}px)` },
                { clipPath: `circle(${endRadius}px at ${x}px ${y}px)` },
            ],
            { duration: 480, easing: "cubic-bezier(0.22, 1, 0.36, 1)", fill: "forwards" }
        );

        anim.finished.then(() => {
            applyTheme(nextTheme);
            const fade = overlay.animate(
                [{ opacity: 1 }, { opacity: 0 }],
                { duration: 220, easing: "ease-out", fill: "forwards" }
            );
            fade.finished.finally(() => {
                overlay.style.opacity = "0";
                window.__mtaThemeBusy = false;
            });
        }).catch(() => {
            applyTheme(nextTheme);
            overlay.style.opacity = "0";
            window.__mtaThemeBusy = false;
        });
    }

    function handleToggleClick(event) {
        const btn = event.currentTarget;
        if (window.__mtaThemeBusy) return;

        const current = root.getAttribute("data-theme") === "light" ? "light" : "dark";
        const nextTheme = current === "dark" ? "light" : "dark";

        btn.classList.add("is-spinning");
        window.setTimeout(() => btn.classList.remove("is-spinning"), 340);

        const reduceMotion = window.matchMedia &&
            window.matchMedia("(prefers-reduced-motion: reduce)").matches;

        if (reduceMotion) {
            applyTheme(nextTheme);
            return;
        }

        const rect = btn.getBoundingClientRect();
        const x = rect.left + rect.width / 2;
        const y = rect.top + rect.height / 2;
        const endRadius = Math.hypot(
            Math.max(x, window.innerWidth - x),
            Math.max(y, window.innerHeight - y)
        );

        window.__mtaThemeBusy = true;
        const safetyTimer = window.setTimeout(() => {
            root.classList.remove("mta-vt-active");
            window.__mtaThemeBusy = false;
        }, 1200);

        if (typeof document.startViewTransition === "function") {
            root.classList.add("mta-vt-active");
            const transition = document.startViewTransition(() => {
                applyTheme(nextTheme);
            });

            transition.ready
                .then(() => {
                    root.animate(
                        {
                            clipPath: [
                                `circle(0px at ${x}px ${y}px)`,
                                `circle(${endRadius}px at ${x}px ${y}px)`,
                            ],
                        },
                        {
                            duration: 620,
                            easing: "cubic-bezier(0.22, 1, 0.36, 1)",
                            pseudoElement: "::view-transition-new(root)",
                        }
                    );
                })
                .catch(() => {
                    applyTheme(nextTheme);
                });

            transition.finished.finally(() => {
                window.clearTimeout(safetyTimer);
                root.classList.remove("mta-vt-active");
                window.__mtaThemeBusy = false;
            });
        } else {
            window.clearTimeout(safetyTimer);
            runFallbackReveal(nextTheme, x, y, endRadius);
        }
    }

    let toggleBtn = document.getElementById("mta-theme-toggle");
    if (!toggleBtn) {
        toggleBtn = document.createElement("button");
        toggleBtn.id = "mta-theme-toggle";
        toggleBtn.type = "button";
        toggleBtn.innerHTML =
            '<span class="mta-toggle-icon"></span>' +
            '<span class="mta-toggle-label"></span>';
        toggleBtn.addEventListener("click", handleToggleClick);
        document.body.appendChild(toggleBtn);
    } else if (!toggleBtn.dataset.mtaBound) {
        toggleBtn.addEventListener("click", handleToggleClick);
    }
    toggleBtn.dataset.mtaBound = "1";
    syncButton(toggleBtn, initialTheme);
})();
</script>
"""

st.html(APP_CSS)
st.html(THEME_SCRIPT, unsafe_allow_javascript=True)


# ==================================================
# 3. DETERMINISTIC SECTION & SCHEDULE INDEX
# ==================================================

TENANCY_SECTION_REFERENCE: Dict[str, Tuple[str, str]] = {
    "Section 1": (
        "Chapter I · Preliminary",
        "Short title, extent and commencement. As a model law circulated for adoption by States and Union Territories, Section 1(1) uses template phrasing naming '(Name of State/Union territory) Tenancy Act, 2020'.",
    ),
    "Section 3": (
        "Chapter I · Preliminary",
        "Act not to apply to certain premises — including specified government, company-provided, notified religious or charitable, and Waqf premises unless parties opt in where allowed.",
    ),
    "Section 4": (
        "Chapter II · Tenancy",
        "Tenancy agreement. Written agreement mandatory after commencement; landlord and tenant must jointly inform the Rent Authority within 2 months (or separately within 1 month after expiry of that 2-month period).",
    ),
    "Section 5": (
        "Chapter II · Tenancy",
        "Period of tenancy. Valid for the mutually agreed term recorded in the tenancy agreement, with renewal or extension by agreement.",
    ),
    "Section 6": (
        "Chapter II · Tenancy",
        "Rights and obligations of successor in case of death. Agreed terms bind the successors of a deceased landlord or tenant.",
    ),
    "Section 7": (
        "Chapter II · Tenancy",
        "Restriction on sub-letting. Prohibited without a supplementary agreement; landlord and tenant must jointly inform the Rent Authority within 2 months of executing it.",
    ),
    "Section 8": (
        "Chapter III · Rent",
        "Rent payable. The rent agreed between landlord and tenant in accordance with the tenancy agreement.",
    ),
    "Section 9": (
        "Chapter III · Rent",
        "Revision of rent. Covers revision terms and agreed expenditure for improvements, additions, or structural alterations prior to work.",
    ),
    "Section 10": (
        "Chapter III · Rent",
        "Rent Authority to determine the revised rent in case of dispute between landlord and tenant.",
    ),
    "Section 11": (
        "Chapter III · Rent",
        "Security deposit. Capped at 2 months' rent for residential premises and 6 months' rent for non-residential premises; refunded on handing over vacant possession after due deductions.",
    ),
    "Section 12": (
        "Chapter IV · Rights & Obligations",
        "Original tenancy agreement to be retained by both the landlord and the tenant.",
    ),
    "Section 13": (
        "Chapter IV · Rights & Obligations",
        "Rent and other charges payable and receipt for payment thereof.",
    ),
    "Section 14": (
        "Chapter IV · Rights & Obligations",
        "Deposit of rent with Rent Authority where the landlord refuses to accept rent or issue a receipt for 2 consecutive months (or where the payee is in doubt).",
    ),
    "Section 15": (
        "Chapter IV · Rights & Obligations",
        "Repair and maintenance of property per the Second Schedule (Part A: landlord, Part B: tenant). Any permitted monthly rent deduction for landlord-default repairs cannot exceed 50% of agreed monthly rent.",
    ),
    "Section 16": (
        "Chapter IV · Rights & Obligations",
        "Tenant to look after premises — avoid negligent or intentional damage, notify landlord in writing of damage, and take reasonable care of fittings and fixtures.",
    ),
    "Section 17": (
        "Chapter IV · Rights & Obligations",
        "Entry into premises. Landlord or property manager must give at least 24 hours' written or electronic notice; no entry before sunrise or after sunset except in emergencies.",
    ),
    "Section 18": (
        "Chapter IV · Rights & Obligations",
        "Information as to property manager — name and proof of authorization provided to the tenant.",
    ),
    "Section 19": (
        "Chapter IV · Rights & Obligations",
        "Duties of property manager and consequences of violation (collecting rent against receipt, essential repairs, inspections, notices, dispute facilitation).",
    ),
    "Section 20": (
        "Chapter IV · Rights & Obligations",
        "Withholding essential supply or service (including water and electricity). Barred for landlords and property managers; Rent Authority may award compensation up to 2 months' rent.",
    ),
    "Section 21": (
        "Chapter V · Eviction & Possession",
        "Eviction and recovery of possession of premises by landlord on grounds (a)–(h), including non-payment for 2 consecutive months after 1-month demand notice (cites sub-section (4) of section 106, Transfer of Property Act, 1882).",
    ),
    "Section 22": (
        "Chapter V · Eviction & Possession",
        "Eviction and recovery of possession of premises in case of death of the landlord.",
    ),
    "Section 23": (
        "Chapter V · Eviction & Possession",
        "Enhancement of rent in case of refusal by tenant to vacate — twice monthly rent for the first 2 months, and four times monthly rent thereafter until vacated.",
    ),
    "Section 24": (
        "Chapter V · Eviction & Possession",
        "Refund of advance rent by landlord on recovery of possession, with simple interest on any unrefunded balance.",
    ),
    "Section 25": (
        "Chapter V · Eviction & Possession",
        "Payment of rent during eviction proceedings when contested on specified grounds.",
    ),
    "Section 27": (
        "Chapter V · Eviction & Possession",
        "Special provision regarding vacant land severance where it causes no undue hardship.",
    ),
    "Section 29": (
        "Chapter V · Eviction & Possession",
        "Provisions regarding notice of giving up possession by tenant — as stipulated in the agreement, or 1 month's written notice where unspecified.",
    ),
    "Section 30": (
        "Chapter VI · Rent Authorities",
        "Rent Authority appointment by the District Collector or District Magistrate (with State/UT approval), not below the rank of Deputy Collector.",
    ),
    "Section 31": (
        "Chapter VI · Rent Authorities",
        "Power and procedure of Rent Authority for proceedings under Sections 4, 9, 10, 14, 15, 19, and 20.",
    ),
    "Section 32": (
        "Chapter VI · Rent Authorities",
        "Appeals against an order of the Rent Authority lie to the Rent Court within 30 days from the date of the order.",
    ),
    "Section 33": (
        "Chapter VII · Courts & Tribunals",
        "Rent Court — Additional Collector, Additional District Magistrate, or officer of equivalent rank.",
    ),
    "Section 34": (
        "Chapter VII · Courts & Tribunals",
        "Constitution of the Rent Tribunal.",
    ),
    "Section 35": (
        "Chapter VII · Courts & Tribunals",
        "Procedure in Rent Court and Rent Tribunal — limits adjournments to no more than 3 at the request of a party.",
    ),
    "Section 36": (
        "Chapter VII · Courts & Tribunals",
        "Powers of Rent Court and Rent Tribunal.",
    ),
    "Section 37": (
        "Chapter VII · Courts & Tribunals",
        "Appeal to the Rent Tribunal against orders of the Rent Court (30-day window).",
    ),
    "Section 38": (
        "Chapter VII · Courts & Tribunals",
        "Execution of final orders, including assistance from local bodies or local police on court-determined costs.",
    ),
    "Section 40": (
        "Chapter VIII · Miscellaneous",
        "Jurisdiction of civil courts barred in matters falling under the Act.",
    ),
    "First Schedule": (
        "Schedule · Filing Form",
        "Form for Information of Tenancy submitted to the Rent Authority (landlord, property manager, tenant, premises, and term particulars).",
    ),
    "Second Schedule": (
        "Schedule · Maintenance Split",
        "Division of maintenance responsibilities between landlord (Part A: structural repairs, painting, plumbing pipes, wiring) and tenant (Part B: periodic repairs).",
    ),
}

GREETING_REPLY = (
    "I answer questions grounded in The Model Tenancy Act, 2021 — including tenancy "
    "agreements, rent and security deposits, repairs, landlord entry, eviction grounds, "
    "and appeals. What provision or issue would you like to check?"
)

OUT_OF_SCOPE_REPLY = (
    "This assistant is scoped strictly to The Model Tenancy Act, 2021 and cannot answer "
    "unrelated topics. Ask about tenancy agreements, rent, security deposits, repairs, "
    "essential services, eviction grounds, or appeals."
)


# ==================================================
# 4. SESSION STATE
# ==================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


def clear_chat() -> None:
    st.session_state.messages = []
    st.session_state.pending_question = None


# ==================================================
# 5. RESOURCE LOADING (QDRANT, MODELS, ROUTER, CHAIN)
# ==================================================


class QueryRoute(BaseModel):
    intent: Literal["in_scope", "out_of_scope", "greeting"] = Field(
        description="Classify the user message intent."
    )
    rewritten_query: str = Field(
        description="Concise keyword-rich search query when in_scope; otherwise empty string."
    )


@st.cache_resource(show_spinner=False)
def load_retrieval_stack():
    if not QDRANT_PATH.exists():
        raise FileNotFoundError(
            f"Database not found at '{QDRANT_PATH}'. Place Tenancy_qdrant.db in the project root or Data/ folder."
        )

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        encode_kwargs={"normalize_embeddings": True},
    )
    sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    client = QdrantClient(path=str(QDRANT_PATH))
    collections = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in collections:
        raise ValueError(
            f"Collection '{COLLECTION_NAME}' not found in '{QDRANT_PATH}'. "
            f"Available: {collections or 'none'}."
        )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
        vector_name="dense",
        sparse_vector_name="sparse",
    )

    try:
        chunk_count = client.count(collection_name=COLLECTION_NAME, exact=True).count
    except Exception:
        chunk_count = None

    return vector_store, embeddings, reranker, chunk_count


@st.cache_resource(show_spinner=False)
def load_llm_chains():
    # Do NOT pass deprecated sampling params (temperature/top_p/top_k) for gemini-3.5-flash-lite
    llm = init_chat_model("google_genai:gemini-3.5-flash-lite")

    route_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a router and search query optimizer for The Model Tenancy Act, 2021.\n"
                "- 'greeting': greetings, thanks, or asking what you can do.\n"
                "- 'in_scope': anything about tenancy, renting, landlords, tenants, leases, "
                "rent, deposits, repairs, eviction, property managers, Rent Authority/Court/Tribunal, "
                "or borderline rental/property laws (e.g., stamp duty, lease registration, pets, "
                "Transfer of Property Act).\n"
                "- 'out_of_scope': clearly unrelated topics (e.g., coding, Python, math, sports, recipes).\n\n"
                "If 'in_scope', rewrite the question into a concise keyword-rich search query. "
                "Expand abbreviations (RA -> Rent Authority, RC -> Rent Court, RT -> Rent Tribunal) "
                "and keep Section, Chapter, or Schedule references. "
                "Do NOT include the Act title, invent related Act names, or add unrelated concepts.",
            ),
            ("human", "{question}"),
        ]
    )
    route_chain = route_prompt | llm.with_structured_output(QueryRoute)

    answer_prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessagePromptTemplate.from_template(
                template=(
                    "You are a helpful legal assistant for The Model Tenancy Act, 2021. "
                    "Answer the user's question strictly using ONLY the provided retrieved context. "
                    "Cite the relevant Section, Chapter, or Schedule references when mentioned in the context. "
                    "If the context only cites another statute in passing (e.g., a specific sub-section), "
                    "state only what this Act cites and note that the rest of that statute is outside the provided context. "
                    "If the answer is not present in the context, respond in one concise, professional sentence stating that "
                    "based on the retrieved provisions, The Model Tenancy Act, 2021 does not contain a specific rule, "
                    "penalty, or provision addressing that matter (naming the specific topic from the user's question). "
                    "Do not substitute a loosely related clause as an answer, and do not hallucinate or use outside knowledge. "
                    "Formatting rules:\n"
                    "- For simple single-rule answers or refusals, respond in 1–2 concise sentences.\n"
                    "- Whenever the answer covers multiple grounds, clauses, steps, conditions, or timelines "
                    "(e.g., (a)–(h)), start with a brief one-sentence lead-in citing the Chapter and Section, "
                    "then put each item on its own Markdown bullet (`- `)—never inline in one paragraph.\n"
                    "- Keep original clause labels inside the bullet (e.g., `- **(a)** ...`) so bullets stay clean "
                    "and avoid Markdown ordered-list glitches."
                )
            ),
            HumanMessagePromptTemplate.from_template(
                template=(
                    "\nUse the following retrieved context and answer the query without hallucination:\n"
                    "context: {context}\n"
                    "question: {question}\n"
                )
            ),
        ]
    )
    answer_chain = answer_prompt | llm | StrOutputParser()
    return route_chain, answer_chain


init_error: Optional[str] = None
chunk_count: Optional[int] = None
vector_store = embeddings = reranker = route_chain = answer_chain = None

if not API_KEY:
    init_error = (
        "Missing API key. Add GOOGLE_API_KEY (or GEMINI_API_KEY) to your .env file "
        "in the project root and reload this page."
    )
else:
    try:
        with st.spinner("Loading hybrid index and reranker..."):
            vector_store, embeddings, reranker, chunk_count = load_retrieval_stack()
            route_chain, answer_chain = load_llm_chains()
    except Exception as exc:
        init_error = str(exc)


# ==================================================
# 6. MASTHEAD & STATUTORY LEDGER
# ==================================================

if IMAGE_PATH.exists():
    st.image(str(IMAGE_PATH), width="stretch")

chunk_label = (
    f"{chunk_count} indexed chunks" if chunk_count is not None else "Index offline"
)

st.html(f"""
    <header class="masthead">
        <div>
            <h1 class="masthead-title">Tenant–Landlord Query Resolution Assistant</h1>
            <p class="masthead-sub">
                Grounded statutory assistant covering tenancy agreements, rent, deposits,
                repairs, eviction grounds, and appeals under MoHUA&rsquo;s model framework.
            </p>
        </div>
        <div class="masthead-meta">
            <div class="masthead-meta-primary">{html.escape(chunk_label)} &middot; {html.escape(COLLECTION_NAME)}</div>
            <div>BGE-small &middot; BM25 &middot; MS-MARCO Cross-Encoder</div>
        </div>
    </header>

    <section class="ledger-surface" aria-label="Statutory overview">
        <div class="ledger-cell">
            <div class="ledger-key">Structure</div>
            <div class="ledger-figure">8 chapters &middot; 47 sections</div>
            <div class="ledger-note">Includes 2 schedules covering tenancy filing form and maintenance split.</div>
        </div>
        <div class="ledger-cell">
            <div class="ledger-key">Core limits</div>
            <div class="ledger-figure">2 mo / 6 mo deposit</div>
            <div class="ledger-note">Residential and non-residential caps; 24-hour notice before landlord entry.</div>
        </div>
        <div class="ledger-cell">
            <div class="ledger-key">Adjudication</div>
            <div class="ledger-figure">30-day appeal window</div>
            <div class="ledger-note">Rent Authority to Rent Court (s. 32); max 3 adjournments (s. 35).</div>
        </div>
    </section>
    """)

if init_error:
    st.error(f"Initialization failed: {init_error}")
    st.stop()


# ==================================================
# 7. RETRIEVAL & ROUTING FUNCTIONS (HYBRID -> MMR -> RERANK)
# ==================================================


def extract_section_numbers(question: str) -> List[str]:
    """Extract explicit Section numbers (single, lists, ranges), ignoring 'sub-section' and unit numbers."""
    results: List[str] = []
    unit_stop = r"(?!\s*(?:months?|days?|years?|weeks?|hours?|minutes?|per\s*cent|%|times?|rupees?|lakhs?|crores?)\b)"
    sub = r"(?:\([0-9a-zA-Z]+\))*"
    item_sep = r"(?:\s*,\s*(?:(?:and|or|&)\s+)?|\s+(?:and|or|&)\s+)"
    range_sep = r"\s*(?:[-–—]|\bto\b)\s*"
    sec_opt = r"(?:(?:sections?|sec\.?)\s*)?"

    header_re = re.compile(
        rf"(?<!sub-)(?<!sub)\b(?:sections?|sec\.?)\s*"
        rf"(\d+\b{sub}(?:{range_sep}\d+\b{sub})?(?:{item_sep}{sec_opt}\d+\b{sub}{unit_stop}(?:{range_sep}\d+\b{sub})?)*)",
        flags=re.IGNORECASE,
    )
    token_re = re.compile(
        rf"(\d+)\b{sub}(?:{range_sep}(\d+)\b{sub})?",
        flags=re.IGNORECASE,
    )

    for m in header_re.finditer(question):
        for tm in token_re.finditer(m.group(1)):
            start = int(tm.group(1))
            end_str = tm.group(2)
            if end_str is not None:
                end = int(end_str)
                if start <= end and (end - start) <= 10:
                    results.extend(str(n) for n in range(start, end + 1))
                else:
                    results.extend([str(start), end_str])
            else:
                results.append(str(start))

    return list(dict.fromkeys(results))


def detect_tenancy_provisions(query: str) -> List[str]:
    """Return short deterministic notes for explicitly mentioned Sections or Schedules."""
    matched: List[str] = []
    for num in extract_section_numbers(query):
        key = f"Section {num}"
        if key in TENANCY_SECTION_REFERENCE:
            ch_label, summary = TENANCY_SECTION_REFERENCE[key]
            matched.append(
                f"<strong>{html.escape(key)}</strong> ({html.escape(ch_label)}): {html.escape(summary)}"
            )

    q_lower = query.lower()
    for sched in ("First Schedule", "Second Schedule"):
        if sched.lower() in q_lower and sched in TENANCY_SECTION_REFERENCE:
            ch_label, summary = TENANCY_SECTION_REFERENCE[sched]
            matched.append(
                f"<strong>{html.escape(sched)}</strong> ({html.escape(ch_label)}): {html.escape(summary)}"
            )

    return matched


@traceable(name="route_and_rewrite", run_type="chain")
def route_and_rewrite(question: str) -> QueryRoute:
    try:
        res = route_chain.invoke({"question": question})
        if res.intent == "in_scope" and not res.rewritten_query.strip():
            res.rewritten_query = question
        return res
    except Exception:
        return QueryRoute(intent="in_scope", rewritten_query=question)


def build_metadata_filter(
    question: str,
    act_name: Optional[str] = None,
    section_nums: Optional[List[str]] = None,
) -> Optional[Filter]:
    if act_name is None:
        q_lower = question.lower()
        if "model tenancy act" in q_lower or "tenancy act" in q_lower:
            act_name = "The Model Tenancy Act, 2021"

    conditions = []
    if act_name:
        conditions.append(
            FieldCondition(key="metadata.act_name", match=MatchValue(value=act_name))
        )
    if section_nums:
        conditions.append(
            FieldCondition(key="metadata.section_num", match=MatchAny(any=section_nums))
        )

    return Filter(must=conditions) if conditions else None


def apply_mmr(
    query: str,
    docs: List[Document],
    k: int = 12,
    lambda_mult: float = 0.85,
) -> List[Document]:
    if len(docs) <= k:
        return docs

    q_vec = np.array(embeddings.embed_query(query), dtype=np.float32)
    d_vecs = np.array(
        embeddings.embed_documents([d.page_content for d in docs]), dtype=np.float32
    )

    sim_to_query = d_vecs @ q_vec
    selected: List[int] = [int(np.argmax(sim_to_query))]
    candidates = [i for i in range(len(docs)) if i != selected[0]]

    while len(selected) < k and candidates:
        best_idx = None
        best_score = -1e9
        for idx in candidates:
            redundancy = max(float(d_vecs[idx] @ d_vecs[s]) for s in selected)
            mmr_score = (
                lambda_mult * float(sim_to_query[idx])
                - (1.0 - lambda_mult) * redundancy
            )
            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = idx
        selected.append(best_idx)
        candidates.remove(best_idx)

    return [docs[i] for i in selected]


def rerank_docs(
    query: str,
    docs: List[Document],
    top_n: int = 5,
) -> List[Tuple[float, Document]]:
    if not docs:
        return []
    scores = reranker.predict([(query, d.page_content) for d in docs])
    scored = sorted(
        zip((float(s) for s in scores), docs),
        key=lambda x: x[0],
        reverse=True,
    )
    return scored[:top_n]


@traceable(name="advanced_retrieve", run_type="chain")
def advanced_retrieve(
    question: str,
    rewritten_q: str,
    act_name: Optional[str] = None,
    explicit_sections: Optional[List[str]] = None,
    fetch_k: int = 20,
    mmr_k: int = 12,
    final_k: int = 5,
    lambda_mult: float = 0.85,
) -> Tuple[List[Tuple[float, Document]], dict]:
    resolved_act = act_name
    if resolved_act is None:
        q_lower = question.lower()
        if "model tenancy act" in q_lower or "tenancy act" in q_lower:
            resolved_act = "The Model Tenancy Act, 2021"

    section_nums = (
        explicit_sections
        if explicit_sections is not None
        else extract_section_numbers(question)
    )
    act_filter = build_metadata_filter(
        question, act_name=resolved_act, section_nums=None
    )
    section_filter = (
        build_metadata_filter(
            question, act_name=resolved_act, section_nums=section_nums
        )
        if section_nums
        else None
    )

    filter_parts = []
    if resolved_act:
        filter_parts.append(f"act_name={resolved_act}")
    if section_nums:
        filter_parts.append(f"section_num in {section_nums}")
    applied_filter = " | ".join(filter_parts) if filter_parts else "None (All chunks)"

    eff_anchor_k = min(12, 4 * max(1, len(section_nums)))
    anchored = (
        vector_store.similarity_search(
            query=rewritten_q, k=eff_anchor_k, filter=section_filter
        )
        if section_filter is not None
        else []
    )
    general = vector_store.similarity_search(
        query=rewritten_q, k=fetch_k, filter=act_filter
    )

    anchored_seen = set()
    unique_anchored: List[Document] = []
    for doc in anchored:
        if doc.page_content not in anchored_seen:
            anchored_seen.add(doc.page_content)
            unique_anchored.append(doc)

    backfill_seen = set(anchored_seen)
    backfill: List[Document] = []
    for doc in general:
        if doc.page_content not in backfill_seen:
            backfill_seen.add(doc.page_content)
            backfill.append(doc)

    rem = max(0, mmr_k - len(unique_anchored))
    if rem == 0:
        selected_backfill: List[Document] = []
    elif len(backfill) > rem:
        selected_backfill = apply_mmr(
            question, backfill, k=rem, lambda_mult=lambda_mult
        )
    else:
        selected_backfill = backfill[:rem]

    pool = unique_anchored + selected_backfill
    scored_docs = rerank_docs(question, pool, top_n=final_k)

    trace = {
        "rewritten_query": rewritten_q,
        "metadata_filter": applied_filter,
        "section_anchor": section_nums,
        "hybrid_count": len(unique_anchored) + len(backfill),
        "pinned_count": len(unique_anchored),
        "mmr_count": len(pool),
        "final_count": len(scored_docs),
    }
    return scored_docs, trace


def format_docs(docs: List[Document]) -> str:
    formatted = []
    for doc in docs:
        act = doc.metadata.get("act_name", "The Model Tenancy Act, 2021")
        chapter = doc.metadata.get("chapter", "")
        section = doc.metadata.get("section", "")
        loc = " | ".join(p for p in [act, chapter, section] if p)
        formatted.append(f"[{loc}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


def serialize_scored_docs(scored_docs: List[Tuple[float, Document]]) -> List[dict]:
    items = []
    for score, doc in scored_docs:
        items.append({
            "score": round(score, 2),
            "chapter": doc.metadata.get("chapter", ""),
            "section": doc.metadata.get("section", "Unsectioned passage"),
            "source_file": doc.metadata.get("source_file", "Tenancy.md"),
            "content": doc.page_content,
        })
    return items


@traceable(name="tenancy_rag_turn", run_type="chain")
def run_rag_turn(question: str) -> Tuple[str, dict]:
    route = route_and_rewrite(question)

    if route.intent == "greeting":
        return GREETING_REPLY, {
            "intent": "greeting",
            "trace": None,
            "sources": [],
            "provision_notes": [],
        }

    if route.intent == "out_of_scope":
        return OUT_OF_SCOPE_REPLY, {
            "intent": "out_of_scope",
            "trace": None,
            "sources": [],
            "provision_notes": [],
        }

    provision_notes = detect_tenancy_provisions(question)
    scored_docs, trace = advanced_retrieve(
        question=question,
        rewritten_q=route.rewritten_query,
    )

    if not scored_docs:
        answer = (
            "Based on the retrieved provisions, The Model Tenancy Act, 2021 "
            "does not contain a matching clause for that query."
        )
    else:
        context = format_docs([doc for _, doc in scored_docs])
        answer = answer_chain.invoke({
            "context": context,
            "question": question,
        })

    meta = {
        "intent": "in_scope",
        "trace": trace,
        "sources": serialize_scored_docs(scored_docs),
        "provision_notes": provision_notes,
    }
    return answer, meta


def clean_passage_body(text: str, chapter: str = "", section: str = "") -> str:
    """Strip duplicated leading chapter/section headings that match card metadata."""
    cleaned = text.strip()
    if not cleaned:
        return cleaned

    prefixes = []
    if chapter and section:
        prefixes.append(f"{chapter} {section}")
        prefixes.append(f"{chapter}\n{section}")
    if section:
        prefixes.append(section)
    if chapter:
        prefixes.append(chapter)

    for prefix in prefixes:
        tokens = [re.escape(tok) for tok in prefix.split()]
        if not tokens:
            continue
        pattern = r"^\s*" + r"\s+".join(tokens) + r"(?:\s*[:.\-–—]\s*|\s*\n+|\s+)"
        match = re.match(pattern, cleaned, flags=re.IGNORECASE)
        if match and match.end() < len(cleaned):
            cleaned = cleaned[match.end() :].lstrip()
            break

    return cleaned


def render_passage_blocks(items: List[dict], truncate_at: Optional[int] = None) -> None:
    """Render full-width statutory passages without Markdown ordered-list parsing."""
    blocks = []
    for i, src in enumerate(items, start=1):
        body = clean_passage_body(
            src["content"], src.get("chapter", ""), src.get("section", "")
        )
        if truncate_at is not None and len(body) > truncate_at:
            body = body[:truncate_at].rstrip() + "..."

        chapter_html = (
            f'<div class="passage-chapter">{html.escape(src["chapter"])}</div>'
            if src.get("chapter")
            else ""
        )
        blocks.append(
            f'<div class="passage-block">'
            f'<div class="passage-head">'
            f'<div class="passage-head-main">'
            f'<div class="passage-title">[{i}] {html.escape(src["section"])}</div>'
            f"{chapter_html}"
            f"</div>"
            f'<span class="passage-score">rerank {src["score"]:.2f} &middot; {html.escape(src["source_file"])}</span>'
            f"</div>"
            f'<div class="passage-body">{html.escape(body)}</div>'
            f"</div>"
        )
    st.html("".join(blocks))


def render_assistant_details(meta: dict) -> None:
    """Render deterministic notes, retrieval trace, and source chunks for a turn."""
    notes = meta.get("provision_notes", [])
    if notes:
        st.html(
            '<div class="provision-strip">'
            '<span class="provision-strip-label">Referenced provisions</span>'
            + "<br>".join(notes)
            + "</div>"
        )

    trace = meta.get("trace")
    if trace:
        anchor_text = ", ".join(f"s. {s}" for s in trace["section_anchor"]) or "None"
        intent_text = html.escape(meta.get("intent", "in_scope"))
        filter_text = html.escape(trace.get("metadata_filter", "None (All chunks)"))
        rewritten_text = html.escape(trace.get("rewritten_query", "—"))
        stage_flow = (
            f"Hybrid {trace['hybrid_count']} &rarr; "
            f"MMR {trace['mmr_count']} &rarr; "
            f"Rerank {trace['final_count']}"
        )
        with st.expander("Pipeline trace"):
            st.html(f"""
                <div class="trace-grid">
                    <div>
                        <div class="trace-item-label">Intent</div>
                        <div class="trace-item-val">{intent_text}</div>
                    </div>
                    <div>
                        <div class="trace-item-label">Section anchor</div>
                        <div class="trace-item-val">{html.escape(anchor_text)}</div>
                    </div>
                    <div>
                        <div class="trace-item-label">Pinned chunks</div>
                        <div class="trace-item-val">{trace['pinned_count']}</div>
                    </div>
                </div>
                <div class="trace-row">Stage flow: <code>{stage_flow}</code></div>
                <div class="trace-row">Metadata filter: <code>{filter_text}</code></div>
                <div class="trace-row">Rewritten query: <code>{rewritten_text}</code></div>
                """)

    sources = meta.get("sources", [])
    if sources:
        with st.expander(f"Retrieved provisions ({len(sources)})"):
            render_passage_blocks(sources, truncate_at=900)


SKELETON_HTML = """
<div class="skeleton-wrap" aria-live="polite" aria-busy="true">
    <div class="skeleton-status">Routing query and retrieving statutory provisions&hellip;</div>
    <div class="skeleton-line w92"></div>
    <div class="skeleton-line w78"></div>
    <div class="skeleton-line w54"></div>
</div>
"""


# ==================================================
# 8. APPLICATION TABS
# ==================================================

chat_tab, lookup_tab, overview_tab = st.tabs(
    [
        "Ask the Act",
        "Section index",
        "Statutory overview",
    ]
)


# --------------------------------------------------
# TAB 1: ASK THE ACT
# --------------------------------------------------

with chat_tab:
    head_col, action_col = st.columns([4, 1], vertical_alignment="center")
    with head_col:
        st.html(
            '<h2 class="workspace-head">Query the statute</h2>'
            '<p class="workspace-lead">Answers are restricted strictly to retrieved provisions of '
            "The Model Tenancy Act, 2021. Greetings and unrelated prompts skip retrieval.</p>"
        )
    with action_col:
        if st.session_state.messages:
            st.button(
                "Clear thread",
                key="clear_thread_btn",
                on_click=clear_chat,
                width="stretch",
            )

    sample_questions = [
        "Can my landlord cut off my water or electricity?",
        "How much security deposit can a landlord ask for a commercial shop?",
        "What are all the grounds on which a landlord can evict a tenant under Section 21?",
        "What are the timelines for informing the Rent Authority and appealing an order under Sections 4 and 32?",
    ]

    if not st.session_state.messages:
        st.write("")
        st.caption("Common queries")
        c1, c2 = st.columns(2)
        for idx, q in enumerate(sample_questions):
            with c1 if idx % 2 == 0 else c2:
                if st.button(q, key=f"sample_{idx}", width="stretch"):
                    st.session_state.pending_question = q
                    st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("meta", {}).get(
                "provision_notes"
            ):
                render_assistant_details(
                    {"provision_notes": msg["meta"]["provision_notes"]}
                )
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("meta"):
                rest_meta = {
                    k: v for k, v in msg["meta"].items() if k != "provision_notes"
                }
                render_assistant_details(rest_meta)

    user_query = st.chat_input(
        "Ask about tenancy agreements, deposits, repairs, eviction, or appeals"
    )

    if st.session_state.pending_question:
        user_query = st.session_state.pending_question
        st.session_state.pending_question = None

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})

        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            placeholder.html(SKELETON_HTML)

            try:
                answer, meta = run_rag_turn(user_query)

                if meta["intent"] in ("greeting", "out_of_scope"):
                    placeholder.markdown(answer)
                else:
                    placeholder.empty()
                    if meta["provision_notes"]:
                        render_assistant_details({"provision_notes": meta["provision_notes"]})
                    st.markdown(answer)
                    render_assistant_details({
                        "intent": "in_scope",
                        "trace": meta["trace"],
                        "sources": meta["sources"],
                    })

            except Exception as exc:
                placeholder.empty()
                print(f"RUNTIME ERROR: {type(exc).__name__}: {exc}", flush=True)
                answer = f"Runtime error: `{type(exc).__name__}: {exc}`"
                meta = {
                    "intent": "error",
                    "trace": None,
                    "sources": [],
                    "provision_notes": [],
                }
                st.error(answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "meta": meta,
            }
        )
        if meta.get("intent") != "error":
            st.rerun()


# --------------------------------------------------
# TAB 2: SECTION & SCHEDULE QUICK LOOKUP
# --------------------------------------------------

with lookup_tab:
    st.html(
        '<h2 class="workspace-head">Section and schedule index</h2>'
        '<p class="workspace-lead">Browse verified summaries and pull the underlying indexed passages '
        "directly from Qdrant using section-number metadata filtering.</p>"
    )
    st.write("")

    selected_item = st.selectbox(
        "Section or schedule",
        options=list(TENANCY_SECTION_REFERENCE.keys()),
        format_func=lambda k: f"{k} — {TENANCY_SECTION_REFERENCE[k][0]}",
        label_visibility="collapsed",
    )

    if selected_item:
        ch_label, summary = TENANCY_SECTION_REFERENCE[selected_item]
        st.html(f"""
            <div class="lookup-panel">
                <div class="lookup-meta">{html.escape(ch_label)}</div>
                <h3 class="lookup-heading">{html.escape(selected_item)}</h3>
                <p class="lookup-body">{html.escape(summary)}</p>
            </div>
            """)

        if st.button("Retrieve indexed text", key="lookup_fetch_btn", width="content"):
            sec_match = re.match(r"^Section\s+(\d+)$", selected_item)
            explicit = [sec_match.group(1)] if sec_match else []
            query_text = f"{selected_item} {ch_label} {summary}"

            fetch_box = st.empty()
            fetch_box.html(SKELETON_HTML)
            try:
                sec_docs, _ = advanced_retrieve(
                    question=query_text,
                    rewritten_q=selected_item,
                    explicit_sections=explicit,
                    fetch_k=15,
                    mmr_k=10,
                    final_k=4,
                    lambda_mult=0.85,
                )
                fetch_box.empty()
                if not sec_docs:
                    st.info("No indexed passages matched this entry.")
                else:
                    lookup_items = serialize_scored_docs(sec_docs)
                    for item in lookup_items:
                        if item["section"] == "Unsectioned passage":
                            item["section"] = selected_item
                    render_passage_blocks(lookup_items, truncate_at=None)
            except Exception as exc:
                fetch_box.empty()
                st.error(f"Lookup error: {exc}")


# --------------------------------------------------
# TAB 3: STATUTORY OVERVIEW
# --------------------------------------------------

with overview_tab:
    st.html(
        '<h2 class="workspace-head">Act structure and scope</h2>'
        '<p class="workspace-lead">Key operational rules across the 8 chapters and 2 schedules of '
        "The Model Tenancy Act, 2021.</p>"
    )
    st.write("")

    sections_overview = [
        (
            "Tenancy agreements and sub-letting (Sections 4–7)",
            "After commencement, letting requires a written agreement. Landlord and tenant must jointly "
            "notify the Rent Authority within 2 months (or separately within 1 month after that window expires). "
            "Sub-letting requires a supplementary agreement jointly reported within 2 months.",
        ),
        (
            "Rent, revision, and security deposits (Sections 8–11)",
            "Rent is mutually agreed under the tenancy agreement, with disputed revisions decided by the Rent Authority. "
            "Security deposits cannot exceed 2 months' rent for residential premises or 6 months' rent for non-residential "
            "premises, refundable on handing over vacant possession after due deductions.",
        ),
        (
            "Repairs, entry, and essential services (Sections 15–20, Second Schedule)",
            "Routine and structural repairs follow the Second Schedule split (Part A: landlord; Part B: tenant), "
            "and permitted monthly rent deductions for repairs cannot exceed 50% of agreed monthly rent. "
            "Entry requires at least 24 hours' written or electronic notice between sunrise and sunset, except emergencies. "
            "Withholding water, electricity, or other essential services is prohibited, with compensation up to 2 months' rent.",
        ),
        (
            "Eviction, overstaying, and adjudication (Sections 21–40)",
            "Eviction proceeds only on specified grounds under Section 21 (such as 2 consecutive months of unpaid arrears "
            "following a 1-month demand notice). Refusal to vacate triggers twice the monthly rent for the first 2 months "
            "and four times thereafter (Section 23). Orders of the Rent Authority are appealable to the Rent Court within "
            "30 days (Section 32), with a cap of 3 adjournments per party (Section 35).",
        ),
    ]

    for title, body in sections_overview:
        with st.expander(title):
            st.write(body)

    st.divider()
    st.caption(
        "Pipeline: Single-call structured router & rewriter (Gemini 3.5 Flash-Lite) -> "
        "Multi-section metadata anchoring (pinned ahead of MMR) -> "
        "Hybrid Qdrant retrieval (BAAI/bge-small-en-v1.5 + Qdrant/bm25) -> "
        "MMR on backfill (lambda = 0.85) -> "
        "Cross-Encoder reranker (cross-encoder/ms-marco-MiniLM-L-6-v2, top 5) -> "
        "Grounded generation."
    )


# ==================================================
# 9. FOOTER
# ==================================================

st.html("""
    <footer class="site-footer">
        <div>
            Reference tool for The Model Tenancy Act, 2021 (model framework for State/UT adoption;
            Section 1(1) template text references 2020). Not formal legal advice.
        </div>
        <div class="site-footer-stack">Streamlit &middot; LangChain &middot; Qdrant &middot; Gemini</div>
    </footer>
    """)
