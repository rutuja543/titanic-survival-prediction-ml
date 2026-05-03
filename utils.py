"""Shared helpers used by the Streamlit app."""

from __future__ import annotations

import io
import pandas as pd


def to_csv_download(df: pd.DataFrame) -> bytes:
    """Encode a DataFrame as UTF-8 CSV bytes for ``st.download_button``."""
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def light_css() -> str:
    """CSS overrides for the light theme."""
    return """
    <style>
        .stApp { background-color: #f7f8fb; color: #1f2430; }
        section[data-testid="stSidebar"] { background-color: #ffffff; }
        .metric-card {
            background: #ffffff; border-radius: 12px; padding: 18px;
            box-shadow: 0 1px 3px rgba(20, 30, 60, 0.08);
        }
        .stButton > button {
            background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
            color: white; border: 0; border-radius: 8px; padding: 0.55rem 1.1rem;
            font-weight: 600;
        }
        .stButton > button:hover { filter: brightness(1.05); }
    </style>
    """


def dark_css() -> str:
    """Premium dark theme — covers every Streamlit widget."""
    return """
    <style>
        /* ------- Base canvas ------- */
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background-color: #0e1117 !important;
            color: #e6e8ee !important;
        }
        [data-testid="stHeader"] { background: rgba(14,17,23,0.85) !important; }
        [data-testid="stToolbar"] { color: #e6e8ee !important; }

        /* ------- Sidebar ------- */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #161b22 0%, #0e1117 100%) !important;
            border-right: 1px solid #232936;
        }
        section[data-testid="stSidebar"] * { color: #e6e8ee !important; }

        /* ------- Typography ------- */
        h1, h2, h3, h4, h5, h6 { color: #f5f7ff !important; }
        .stMarkdown, .stText, label, p, span, li, code, small {
            color: #d4d8e3 !important;
        }
        a { color: #818cf8 !important; }

        /* ------- Cards ------- */
        .metric-card {
            background: #161b22; border-radius: 12px; padding: 18px;
            border: 1px solid #232936;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.45);
        }

        /* ------- Buttons ------- */
        .stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
            background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%) !important;
            color: white !important; border: 0 !important; border-radius: 8px !important;
            padding: 0.55rem 1.1rem !important; font-weight: 600 !important;
            box-shadow: 0 4px 12px rgba(99,102,241,0.35) !important;
        }
        .stButton > button:hover, .stDownloadButton > button:hover,
        .stFormSubmitButton > button:hover { filter: brightness(1.15); }

        /* ------- Metric widgets ------- */
        [data-testid="stMetric"] {
            background: #161b22; border: 1px solid #232936;
            padding: 14px 16px; border-radius: 12px;
        }
        [data-testid="stMetricValue"] { color: #f5f7ff !important; }
        [data-testid="stMetricLabel"] { color: #9ca3b4 !important; }
        [data-testid="stMetricDelta"] { color: #34d399 !important; }

        /* ------- Inputs ------- */
        .stTextInput input, .stNumberInput input, .stTextArea textarea,
        .stDateInput input, .stTimeInput input {
            background: #161b22 !important; color: #e6e8ee !important;
            border: 1px solid #2a3140 !important; border-radius: 8px !important;
        }
        .stSelectbox div[data-baseweb="select"] > div,
        .stMultiSelect div[data-baseweb="select"] > div {
            background: #161b22 !important; color: #e6e8ee !important;
            border: 1px solid #2a3140 !important;
        }
        div[data-baseweb="popover"] { background: #161b22 !important; }
        div[data-baseweb="menu"] li { color: #e6e8ee !important; }
        div[data-baseweb="menu"] li:hover { background: #232936 !important; }

        /* Sliders */
        .stSlider [data-baseweb="slider"] > div > div { background: #6366f1 !important; }

        /* Radios / checkboxes labels */
        .stRadio label, .stCheckbox label { color: #e6e8ee !important; }

        /* ------- Tables / DataFrames ------- */
        .stDataFrame, [data-testid="stDataFrame"] { background-color: #0e1117 !important; }
        .stDataFrame div, [data-testid="stDataFrame"] div { color: #e6e8ee !important; }
        .stTable { background: #161b22 !important; }
        .stTable th { background: #1b2230 !important; color: #f5f7ff !important; }
        .stTable td { color: #e6e8ee !important; border-color: #232936 !important; }

        /* ------- Tabs ------- */
        .stTabs [data-baseweb="tab-list"] { background: transparent !important; gap: 4px; }
        .stTabs [data-baseweb="tab"] { color: #9ca3b4 !important; background: #161b22 !important;
            border-radius: 8px 8px 0 0; padding: 6px 14px !important; }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #6366f1, #a855f7) !important;
            color: white !important;
        }

        /* ------- Expander ------- */
        [data-testid="stExpander"] {
            background: #161b22 !important; border: 1px solid #232936 !important;
            border-radius: 10px !important;
        }
        [data-testid="stExpander"] summary { color: #e6e8ee !important; }

        /* ------- Alerts ------- */
        .stAlert { border-radius: 10px !important; border: 1px solid #232936 !important; }

        /* ------- File uploader ------- */
        [data-testid="stFileUploader"] section {
            background: #161b22 !important; border: 1px dashed #3b4256 !important;
            color: #e6e8ee !important;
        }

        /* ------- Code blocks ------- */
        pre, code { background: #161b22 !important; color: #e6e8ee !important; }

        /* ------- Progress bar ------- */
        .stProgress > div > div > div > div {
            background: linear-gradient(90deg, #6366f1, #a855f7) !important;
        }

        /* ------- Scrollbar ------- */
        ::-webkit-scrollbar { width: 10px; height: 10px; }
        ::-webkit-scrollbar-track { background: #0e1117; }
        ::-webkit-scrollbar-thumb { background: #2a3140; border-radius: 6px; }
        ::-webkit-scrollbar-thumb:hover { background: #3b4256; }
    </style>
    """
