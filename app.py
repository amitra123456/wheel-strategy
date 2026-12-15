"""
Adaptive Wheel Strategy Terminal — Multi-Ticker Production Desk
Modular, per-ticker Adaptive Wheel portfolio covering GOOG, AMZN, NVDA, MSFT, JPM, and ISRG.
Run locally:
    streamlit run app.py
"""

import importlib
import sys
from pathlib import Path

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

st.set_page_config(
    page_title="Adaptive Wheel Strategy Terminal",
    page_icon="🎡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.title("🎡 Adaptive Wheel Strategy Terminal")
st.caption(
    "Modular Regime-Adaptive Options Wheel Desks · Live Alpaca Options Feed (Yahoo Finance Fallback) · "
    "Dynamic `0–14d` Pre-Earnings Blackout · 10-Year ML + TimesFM Forecast Cones"
)


def _safe_render(mod_name: str, fn_name: str) -> None:
    try:
        mod = sys.modules.get(mod_name) or importlib.import_module(mod_name)
        fn = getattr(mod, fn_name, None)
        if fn is None:
            st.error(f"Function `{fn_name}` not found in `{mod_name}`.")
            return
        fn()
    except Exception as exc:
        st.error(f"Error rendering `{mod_name}.{fn_name}`: {exc}")


tab_goog, tab_amzn, tab_nvda, tab_msft, tab_jpm, tab_isrg = st.tabs([
    "🔵 GOOG Adaptive Wheel",
    "🟠 AMZN Adaptive Wheel",
    "🟢 NVDA Adaptive Wheel",
    "🪟 MSFT Adaptive Wheel",
    "🏦 JPM Adaptive Wheel",
    "🏥 ISRG Adaptive Wheel",
])

with tab_goog:
    _safe_render("strategies.goog.wheel_desk", "render_googl_wheel_tab")

with tab_amzn:
    _safe_render("strategies.amzn.wheel_desk", "render_amzn_wheel_tab")

with tab_nvda:
    _safe_render("strategies.nvda.wheel_desk", "render_nvda_wheel_tab")

with tab_msft:
    _safe_render("strategies.msft.wheel_desk", "render_msft_wheel_tab")

with tab_jpm:
    _safe_render("strategies.jpm.wheel_desk", "render_jpm_wheel_tab")

with tab_isrg:
    _safe_render("strategies.isrg.wheel_desk", "render_isrg_wheel_tab")
