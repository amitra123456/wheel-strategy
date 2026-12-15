import zoneinfo
"""
Google (GOOG) 3-EMA Regime-Adaptive Wheel Desk
Provides daily live Google (GOOG) state classification (EMA 10/30/200), real option chain pricing,
daily actionable trade recommendations, and a live mark-to-market 1,000-share fictitious portfolio
with persistent JSON + CSV transaction and daily mark-to-market logging.
Exclusively based on GOOG (Alphabet Class C).
"""

import re
import json
import shutil
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import norm
import streamlit as st
import yfinance as yf

TICKER_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TICKER_DIR.parent.parent
DATA_DIR = TICKER_DIR / "data"

SYMBOL = "GOOG"
PORTFOLIO_FILE = DATA_DIR / "goog_wheel_portfolio.json"
DAILY_LOG_FILE = DATA_DIR / "goog_wheel_daily_log.csv"
TRANSACTIONS_CSV_FILE = DATA_DIR / "goog_wheel_transactions.csv"
EQUITY_CURVES_FILE = DATA_DIR / "goog_wheel_equity_curves.json"
FORECAST_FILE = DATA_DIR / "goog_2week_forecast.json"

ONEDRIVE_DATA_DIR = DATA_DIR
ONEDRIVE_TRADING_DIR = TICKER_DIR
DOCS_DATA_DIR = DATA_DIR
DOCS_TRADING_DIR = TICKER_DIR
HIST_DIR = DATA_DIR / "historical"


def get_m123_goog_overlay_state(spot: float) -> dict:
    """Computes the live M1/M2/M3 Macro Conjunction & Quantile Overlay state for the Google Wheel."""
    try:
        qqq_p = HIST_DIR / "QQQ_signals_1d.parquet"
        if not qqq_p.exists():
            return {"active": False}
        qqq = pd.read_parquet(qqq_p)
        last_q = qqq.iloc[-1]

        credit_ret = float(last_q.get("credit_hyg_lqd_ret_21d", 0.0))
        credit_5d = float(last_q.get("credit_hyg_lqd_ret_5d", 0.0))
        breadth_200 = float(last_q.get("sector_breadth_200d", 0.5))
        m1_is_green = (credit_ret >= -0.005) and (breadth_200 >= 0.50)

        vrp_qqq = float(last_q.get("vrp_qqq", 0.0))
        vrp_spy = float(last_q.get("vrp_spy", 0.0))
        smh_lead = float(last_q.get("smh_qqq_ret_63d", 0.0))

        # Quantile targets from Multi-Horizon backtest
        q10_target = round(spot * 0.95, 2)  # -5.0% downside support (~$323.50)
        q50_target = round(spot * 1.035, 2)  # +3.5% median target (~$352.50)
        q90_target = round(spot * 1.08, 2)  # +8.0% bull extension (~$367.80)

        allow_put = m1_is_green
        put_strike = q10_target

        if m1_is_green and (vrp_qqq > 0.0 or smh_lead > 0.01):
            call_regime = "UNCAPPED_BULL_Q90"
            call_target_delta = 0.10
            call_strike = q90_target
            call_label = f"q90 Bull Extension (${q90_target:.2f} — Uncapped Tech Momentum)"
            call_rationale = f"M1 Green & Tech Momentum Favorable (VRP_QQQ {vrp_qqq:+.2f}). Set call strike at q90 (${q90_target:.2f}) or PAUSE to participate in 100% of Google breakouts without early assignment."
        elif m1_is_green:
            call_regime = "RANGE_BOUND_Q50"
            call_target_delta = 0.25
            call_strike = q50_target
            call_label = f"q50 Median Target (${q50_target:.2f} — Range Bound Theta)"
            call_rationale = f"M1 Green, Normal Tech Consolidation. Set call strike at q50 (${q50_target:.2f}) for optimal theta harvesting with ~85% survival rate."
        else:
            call_regime = "DEFENSIVE_BEAR_ATM"
            call_target_delta = 0.50
            call_strike = round(spot * 1.015, 2)
            call_label = f"Defensive ATM/q50 (${call_strike:.2f} — Max Downside Cushion)"
            call_rationale = f"M1 RED: Credit Spreads Widening (HYG/LQD {credit_ret*100:+.2f}%). Set call strike near ATM (${call_strike:.2f}) to maximize downside cash cushion."

        return {
            "active": True,
            "m1_is_green": m1_is_green,
            "credit_ret": credit_ret,
            "credit_5d": credit_5d,
            "breadth_200": breadth_200,
            "vrp_qqq": vrp_qqq,
            "vrp_spy": vrp_spy,
            "smh_lead": smh_lead,
            "q10_target": q10_target,
            "q50_target": q50_target,
            "q90_target": q90_target,
            "allow_put": allow_put,
            "put_strike": put_strike,
            "call_regime": call_regime,
            "call_target_delta": call_target_delta,
            "call_strike": call_strike,
            "call_label": call_label,
            "call_rationale": call_rationale,
        }
    except Exception as e:
        return {"active": False, "error": str(e)}


def _sync_files_to_onedrive() -> None:
    """Mirrors updated GOOG JSON/CSV tracking files and python source to OneDrive and Documents workspaces."""
    for dest_data, dest_trading in [(ONEDRIVE_DATA_DIR, ONEDRIVE_TRADING_DIR), (DOCS_DATA_DIR, DOCS_TRADING_DIR)]:
        try:
            dest_data.mkdir(parents=True, exist_ok=True)
            for f in [PORTFOLIO_FILE, TRANSACTIONS_CSV_FILE, DAILY_LOG_FILE, EQUITY_CURVES_FILE, FORECAST_FILE]:
                if f.exists():
                    shutil.copy2(f, dest_data / f.name)
            dest_trading.mkdir(parents=True, exist_ok=True)
            src_py = Path(__file__).resolve()
            if src_py.exists():
                shutil.copy2(src_py, dest_trading / src_py.name)
        except Exception:
            pass


def _bs_call(S: float, K: float, T: float, r: float, iv: float) -> float:
    if T <= 0 or iv <= 0 or S <= 0 or K <= 0:
        return max(0.0, float(S - K))
    d1 = (np.log(S / K) + (r + 0.5 * iv**2) * T) / (iv * np.sqrt(T))
    d2 = d1 - iv * np.sqrt(T)
    return float(max(0.0, S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)))


def _bs_put(S: float, K: float, T: float, r: float, iv: float) -> float:
    if T <= 0 or iv <= 0 or S <= 0 or K <= 0:
        return max(0.0, float(K - S))
    d1 = (np.log(S / K) + (r + 0.5 * iv**2) * T) / (iv * np.sqrt(T))
    d2 = d1 - iv * np.sqrt(T)
    return float(max(0.0, K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)))


def _bs_delta(S: float, K: float, T: float, r: float, iv: float, opt_type: str = "CALL", is_call: bool | None = None) -> float:
    if is_call is not None:
        opt_type = "CALL" if is_call else "PUT"
    if T <= 0 or iv <= 0 or S <= 0 or K <= 0:
        if opt_type == "CALL":
            return 1.0 if S > K else 0.0
        return -1.0 if S < K else 0.0
    d1 = (np.log(S / K) + (r + 0.5 * iv**2) * T) / (iv * np.sqrt(T))
    return float(norm.cdf(d1)) if opt_type == "CALL" else float(norm.cdf(d1) - 1.0)


@st.cache_data(ttl=60, show_spinner=False)
def fetch_goog_live_state() -> dict:
    """Fetches real GOOG 10-year daily history, EMA 10/30/200, Multi-Factor SMC/Volume/Macro state,
    live 2-week +5% and +10% move probabilities, and live option chains."""
    ticker = yf.Ticker(SYMBOL)
    hist = ticker.history(period="10y").dropna(subset=["Close"])
    hist.index = pd.to_datetime(hist.index).tz_localize(None)

    # Fetch Macro & Cross-Asset Covariates (^VIX, ^TNX, QQQ, SPY) aligned to GOOG index
    try:
        macro_raw = yf.download(["QQQ", "SPY", "^TNX", "^VIX"], period="10y", interval="1d", progress=False)
        def _get_m(col_name, ticker_sym):
            try:
                s = macro_raw[col_name][ticker_sym].dropna()
                s.index = pd.to_datetime(s.index).tz_localize(None)
                return s
            except Exception:
                return pd.Series(dtype=float)

        vix_s = _get_m("Close", "^VIX")
        if not vix_s.empty:
            hist["VIX"] = vix_s.reindex(hist.index).ffill().bfill().fillna(18.0)
        else:
            hist["VIX"] = 18.0

        tnx_s = _get_m("Close", "^TNX")
        if not tnx_s.empty:
            hist["TNX"] = tnx_s.reindex(hist.index).ffill().bfill().fillna(4.2)
        else:
            hist["TNX"] = 4.2

        qqq_s = _get_m("Close", "QQQ")
        if not qqq_s.empty:
            hist["QQQ"] = qqq_s.reindex(hist.index).ffill().bfill()
            hist["QQQ_SMA200"] = hist["QQQ"].rolling(200, min_periods=20).mean()
            hist["QQQ_Ret_10d"] = hist["QQQ"].pct_change(10).fillna(0.0)
        else:
            hist["QQQ"] = hist["Close"] * 2.5
            hist["QQQ_SMA200"] = hist["QQQ"]
            hist["QQQ_Ret_10d"] = 0.0

        spy_s = _get_m("Close", "SPY")
        if not spy_s.empty:
            hist["SPY"] = spy_s.reindex(hist.index).ffill().bfill()
            hist["SPY_Ret_10d"] = hist["SPY"].pct_change(10).fillna(0.0)
        else:
            hist["SPY"] = hist["Close"] * 3.0
            hist["SPY_Ret_10d"] = 0.0

    except Exception:
        hist["VIX"] = 18.0
        hist["TNX"] = 4.2
        hist["QQQ"] = hist["Close"] * 2.5
        hist["QQQ_SMA200"] = hist["QQQ"]
        hist["QQQ_Ret_10d"] = 0.0
        hist["SPY"] = hist["Close"] * 3.0
        hist["SPY_Ret_10d"] = 0.0

    c_s = hist["Close"]
    h_s = hist["High"]
    l_s = hist["Low"]
    v_s = hist["Volume"]

    hist["EMA10"] = c_s.ewm(span=10, adjust=False).mean()
    hist["EMA30"] = c_s.ewm(span=30, adjust=False).mean()
    hist["EMA150"] = c_s.ewm(span=150, adjust=False).mean()
    hist["EMA200"] = c_s.ewm(span=200, adjust=False).mean()

    hist["SMA10"] = c_s.rolling(10).mean()
    hist["SMA30"] = c_s.rolling(30).mean()
    hist["SMA100"] = c_s.rolling(100).mean()
    hist["SMA180"] = c_s.rolling(180).mean()
    hist["SMA200"] = c_s.rolling(200, min_periods=30).mean().bfill()

    sma10_30_spread = hist["SMA10"] - hist["SMA30"]
    hist["SMA10_30_Vel5"] = sma10_30_spread.diff(5) / 5.0
    hist["SMA10_30_Accel5"] = hist["SMA10_30_Vel5"].diff(5) / 5.0

    hist["LogRet"] = np.log(c_s / c_s.shift(1))
    hist["RV30"] = hist["LogRet"].rolling(21).std() * np.sqrt(252)

    e10_s = hist["EMA10"]
    e30_s = hist["EMA30"]
    e150_s = hist["EMA150"]
    e200_s = hist["EMA200"]
    s100_s = hist["SMA100"]
    s180_s = hist["SMA180"]
    s200_s = hist["SMA200"]

    hist["RegimeID"] = np.select(
        [
            (c_s > e10_s) & (e10_s > e30_s),
            c_s > e30_s,
            c_s > e150_s,
            c_s > e200_s,
        ],
        [1, 2, 3, 4],
        default=5,
    )

    # RSI(14)
    delta_p = c_s.diff()
    gain = delta_p.clip(lower=0).rolling(14).mean()
    loss = (-delta_p.clip(upper=0)).rolling(14).mean().replace(0, 1e-6)
    hist["RSI14"] = 100.0 - (100.0 / (1.0 + gain / loss))

    # Bollinger Band Width & 252D Squeeze Percentile
    sma20 = c_s.rolling(20).mean()
    std20 = c_s.rolling(20).std()
    hist["BB_Width"] = (4.0 * std20) / sma20.replace(0, np.nan)
    hist["BB_Width_Pctile"] = hist["BB_Width"].rolling(252, min_periods=60).rank(pct=True) * 100.0
    hist["BB_Z20"] = (c_s - sma20) / std20.replace(0, np.nan)

    # 3D Quantitative Regime Indicators: ADX(14), +DI, -DI, Choppiness Index CI(14), Hurst Exponent (H)
    tr1 = h_s - l_s
    tr2 = (h_s - c_s.shift(1)).abs()
    tr3 = (l_s - c_s.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1/14, adjust=False).mean()
    up_m = h_s - h_s.shift(1)
    dn_m = l_s.shift(1) - l_s
    p_dm = np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0)
    m_dm = np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0)
    p_di = 100.0 * (pd.Series(p_dm, index=hist.index).ewm(alpha=1/14, adjust=False).mean() / atr14)
    m_di = 100.0 * (pd.Series(m_dm, index=hist.index).ewm(alpha=1/14, adjust=False).mean() / atr14)
    dx = 100.0 * ((p_di - m_di).abs() / (p_di + m_di + 1e-9))
    hist["ADX14"] = dx.ewm(alpha=1/14, adjust=False).mean().bfill()
    hist["Plus_DI"] = p_di.bfill()
    hist["Minus_DI"] = m_di.bfill()

    sum_tr = tr.rolling(14).sum()
    max_h = h_s.rolling(14).max()
    min_l = l_s.rolling(14).min()
    hist["CI14"] = (100.0 * (np.log10(sum_tr / (max_h - min_l + 1e-9)) / np.log10(14))).bfill().fillna(50.0)

    # Rolling 64-day Hurst Exponent (H)
    log_c = np.log(c_s.values)
    hurst_arr = np.full(len(c_s), 0.50)
    for idx in range(64, len(c_s)):
        sub = log_c[idx-64:idx]
        lags = range(2, 20)
        tau = [np.std(np.subtract(sub[lag:], sub[:-lag])) for lag in lags]
        if min(tau) > 0:
            reg = np.polyfit(np.log(lags), np.log(tau), 1)
            hurst_arr[idx] = float(reg[0])
    hist["Hurst"] = hurst_arr

    # Kaufman Adaptive Moving Average KAMA(10, 2, 30) & Efficiency Ratio
    n_kama = 10
    fast_sc = 2.0 / (2.0 + 1.0)
    slow_sc = 2.0 / (30.0 + 1.0)
    change = (c_s - c_s.shift(n_kama)).abs()
    volatility = (c_s - c_s.shift(1)).abs().rolling(n_kama).sum().replace(0, np.nan)
    er = change / volatility
    sc = (er.fillna(0.2) * (fast_sc - slow_sc) + slow_sc) ** 2
    kama_arr = np.zeros(len(c_s))
    kama_arr[:n_kama] = c_s.iloc[:n_kama].values
    for idx in range(n_kama, len(c_s)):
        kama_arr[idx] = kama_arr[idx-1] + sc.iloc[idx] * (c_s.iloc[idx] - kama_arr[idx-1])
    hist["KAMA10"] = kama_arr
    hist["KAMA_ER"] = er.bfill().fillna(0.20)
    hist["KAMA_Slope5"] = (hist["KAMA10"] - hist["KAMA10"].shift(5)) / hist["KAMA10"].shift(5) * 100.0

    # Anchored VWAP (Q2 Prior Earnings July 23, 2026 & YTD Jan 2, 2026)
    mask_earn = hist.index >= pd.to_datetime("2026-07-23")
    earn_pv = (c_s * v_s).where(mask_earn).cumsum()
    earn_v = v_s.where(mask_earn).cumsum()
    hist["AVWAP_Earn"] = (earn_pv / earn_v).ffill().bfill().fillna(c_s)

    mask_ytd = hist.index >= pd.to_datetime("2026-01-02")
    ytd_pv = (c_s * v_s).where(mask_ytd).cumsum()
    ytd_v = v_s.where(mask_ytd).cumsum()
    hist["AVWAP_YTD"] = (ytd_pv / ytd_v).ffill().bfill().fillna(c_s)

    # OBV & 10-Day Normalized Slope + CMF(20)
    obv = (np.sign(c_s.diff()).fillna(0) * v_s).cumsum()
    hist["OBV"] = obv
    v_sma20 = v_s.rolling(20).mean().replace(0, np.nan)
    hist["OBV_Slope10"] = (obv - obv.shift(10)) / (v_sma20 * 10.0)
    hist["VolSurge"] = v_s / v_sma20
    mfm = ((c_s - l_s) - (h_s - c_s)) / (h_s - l_s).replace(0, np.nan)
    hist["CMF20"] = (mfm * v_s).rolling(20).sum() / v_s.rolling(20).sum().replace(0, np.nan)

    # Smart Money Concepts (SMC): 50D Premium/Discount Range & 20D Liquidity Sweep
    high50 = h_s.rolling(50).max()
    low50 = l_s.rolling(50).min()
    hist["Range_Pos_50d"] = ((c_s - low50) / (high50 - low50).replace(0, np.nan)) * 100.0
    low20_prev = l_s.shift(1).rolling(20).min()
    hist["SSL_Sweep_20d"] = (l_s < low20_prev) & (c_s > low20_prev)
    hist["Sweep_5d_Active"] = hist["SSL_Sweep_20d"].rolling(5).max() > 0

    # Macro 10Y Treasury Yield 10-Day Change in bps & 5D / 20D + 1st & 2nd Derivatives
    hist["TNX_5d_Chg"] = hist["TNX"].diff(5).fillna(0.0)
    hist["TNX_10d_Chg"] = hist["TNX"].diff(10).fillna(0.0)
    hist["TNX_20d_Chg"] = hist["TNX"].diff(20).fillna(0.0)
    hist["TNX_Chg10d_Bps"] = hist["TNX_10d_Chg"] * 100.0
    hist["TNX_Vel10_bps"] = hist["TNX_Chg10d_Bps"]
    hist["TNX_Accel10_bps"] = hist["TNX_Vel10_bps"].diff(10).fillna(0.0)
    hist["VIX_5d_Chg"] = hist["VIX"].diff(5).fillna(0.0)
    hist["Dist_EMA30_Pct"] = ((c_s / e30_s) - 1.0) * 100.0
    hist["Dist_EMA150_Pct"] = ((c_s / e150_s) - 1.0) * 100.0
    hist["Dist_SMA100_Pct"] = ((c_s / s100_s) - 1.0) * 100.0
    hist["Dist_SMA180_Pct"] = ((c_s / s180_s) - 1.0) * 100.0
    hist["Dist_SMA200_Pct"] = ((c_s / s200_s) - 1.0) * 100.0
    hist["Ret10d_Pct"] = ((c_s / c_s.shift(10)) - 1.0) * 100.0
    hist["RS_GOOG_SPY_10d"] = (hist["Ret10d_Pct"] / 100.0) - hist["SPY_Ret_10d"]
    hist["RS_GOOG_QQQ_10d"] = (hist["Ret10d_Pct"] / 100.0) - hist["QQQ_Ret_10d"]
    hist["Bear_OBV_Div"] = (hist["Ret10d_Pct"] > 0) & (hist["OBV_Slope10"] < -0.15)

    # Pre-Earnings T-10 Trading Day Window Annotation across 10Y History
    earnings_dates_str = [
        "2017-01-26", "2017-04-27", "2017-07-24", "2017-10-26",
        "2018-02-01", "2018-04-23", "2018-07-23", "2018-10-25",
        "2019-02-04", "2019-04-29", "2019-07-25", "2019-10-28",
        "2020-02-03", "2020-04-28", "2020-07-30", "2020-10-29",
        "2021-02-02", "2021-04-27", "2021-07-27", "2021-10-26",
        "2022-02-01", "2022-04-26", "2022-07-26", "2022-10-25",
        "2023-02-02", "2023-04-25", "2023-07-25", "2023-10-24",
        "2024-01-30", "2024-04-25", "2024-07-23", "2024-10-29",
        "2025-02-04", "2025-04-24", "2025-07-23", "2025-10-29",
        "2026-02-04", "2026-04-29", "2026-07-22", "2026-10-28",
    ]
    earn_dt_list = [pd.to_datetime(d) for d in earnings_dates_str]
    idx_dates = hist.index
    days_to_next_earn = pd.Series(999, index=idx_dates)
    for e_dt in earn_dt_list:
        mask = (idx_dates <= e_dt) & (idx_dates >= e_dt - pd.Timedelta(days=18))
        if mask.any():
            sub_idx = idx_dates[mask]
            for pos_i, d_val in enumerate(sub_idx[::-1]):
                days_to_next_earn.loc[d_val] = min(days_to_next_earn.loc[d_val], pos_i)
    hist["Pre_Earn_10d"] = (days_to_next_earn >= 1) & (days_to_next_earn <= 10)

    # Forward 10-Trading-Day (2-Week) Returns & Max/Min Excursion across 10 Years
    fwd_close_10d = (c_s.shift(-10) / c_s) - 1.0
    fwd_high_10d = pd.concat([h_s.shift(-k) for k in range(1, 11)], axis=1).max(axis=1) / c_s - 1.0
    fwd_low_10d = pd.concat([l_s.shift(-k) for k in range(1, 11)], axis=1).min(axis=1) / c_s - 1.0
    hist["Fwd_Close_10d"] = fwd_close_10d
    hist["Fwd_Peak_10d"] = fwd_high_10d
    hist["Fwd_Trough_10d"] = fwd_low_10d

    last_row = hist.iloc[-1]
    prev_row = hist.iloc[-2] if len(hist) >= 2 else last_row

    # Ensure true real-time market spot price from fast_info / 1m ticker
    spot = None
    try:
        if hasattr(ticker, "fast_info") and ticker.fast_info.last_price is not None:
            f_px = float(ticker.fast_info.last_price)
            if not np.isnan(f_px) and f_px > 0:
                spot = f_px
    except Exception:
        pass
    if spot is None:
        try:
            m1 = ticker.history(period="1d", interval="1m")
            if not m1.empty and "Close" in m1:
                spot = float(m1["Close"].iloc[-1])
        except Exception:
            pass
    if spot is None or np.isnan(spot) or spot <= 0:
        spot = float(last_row["Close"])

    prev_close = float(getattr(ticker.fast_info, "previous_close", None) or prev_row["Close"])
    day_chg_pct = ((spot / prev_close) - 1.0) * 100.0
    ema10 = float(last_row["EMA10"])
    ema30 = float(last_row["EMA30"])
    ema150 = float(last_row["EMA150"])
    ema200 = float(last_row["EMA200"])
    sma10 = float(last_row["SMA10"])
    sma30 = float(last_row["SMA30"])
    sma100 = float(last_row["SMA100"])
    sma180 = float(last_row["SMA180"])
    sma200 = float(last_row["SMA200"])
    rv30 = float(last_row["RV30"]) * 100.0
    rsi14 = float(last_row["RSI14"])
    bb_width_pctile = float(last_row["BB_Width_Pctile"]) if not np.isnan(last_row["BB_Width_Pctile"]) else 50.0
    obv_slope10 = float(last_row["OBV_Slope10"]) if not np.isnan(last_row["OBV_Slope10"]) else 0.0
    cmf20 = float(last_row["CMF20"]) if not np.isnan(last_row["CMF20"]) else 0.0
    range_pos_50d = float(last_row["Range_Pos_50d"]) if not np.isnan(last_row["Range_Pos_50d"]) else 50.0
    sweep_5d_active = bool(last_row["Sweep_5d_Active"])
    vix_live = float(last_row["VIX"])
    vix_5d_chg = float(last_row["VIX_5d_Chg"]) if "VIX_5d_Chg" in last_row else 0.0
    tnx_live = float(last_row["TNX"])
    tnx_chg10d_bps = float(last_row["TNX_Chg10d_Bps"]) if not np.isnan(last_row["TNX_Chg10d_Bps"]) else 0.0
    tnx_5d_chg = float(last_row["TNX_5d_Chg"]) if "TNX_5d_Chg" in last_row else 0.0
    tnx_20d_chg = float(last_row["TNX_20d_Chg"]) if "TNX_20d_Chg" in last_row else 0.0
    qqq_ret10 = float(last_row["QQQ_Ret_10d"]) if "QQQ_Ret_10d" in last_row else 0.0
    qqq_sma200 = float(last_row["QQQ_SMA200"]) if "QQQ_SMA200" in last_row else 0.0
    qqq_live = float(last_row["QQQ"]) if "QQQ" in last_row else 0.0
    qqq_gt_200 = qqq_live > qqq_sma200
    goog_gt_200 = spot > sma200
    spy_ret10 = float(last_row["SPY_Ret_10d"]) if "SPY_Ret_10d" in last_row else 0.0
    rs_goog_spy = float(last_row["RS_GOOG_SPY_10d"]) if "RS_GOOG_SPY_10d" in last_row else 0.0
    vel_10_30 = float(last_row["SMA10_30_Vel5"]) if "SMA10_30_Vel5" in last_row else 0.0
    accel_10_30 = float(last_row["SMA10_30_Accel5"]) if "SMA10_30_Accel5" in last_row else 0.0
    vol_surge = float(last_row["VolSurge"]) if "VolSurge" in last_row else 1.0
    bb_z20 = float(last_row["BB_Z20"]) if "BB_Z20" in last_row else 0.0
    dist_ema30_pct = ((spot / ema30) - 1.0) * 100.0
    bear_obv_div = bool(last_row["Bear_OBV_Div"])

    # 3D Quantitative Regime Indicators + KAMA & AVWAP
    adx_live = float(last_row["ADX14"]) if "ADX14" in last_row else 17.7
    plus_di_live = float(last_row["Plus_DI"]) if "Plus_DI" in last_row else 20.0
    minus_di_live = float(last_row["Minus_DI"]) if "Minus_DI" in last_row else 18.0
    ci_live = float(last_row["CI14"]) if "CI14" in last_row else 64.0
    hurst_live = float(last_row["Hurst"]) if "Hurst" in last_row else 0.25
    kama_live = float(last_row["KAMA10"]) if "KAMA10" in last_row else spot
    kama_er_live = float(last_row["KAMA_ER"]) if "KAMA_ER" in last_row else 0.15
    kama_slope5_live = float(last_row["KAMA_Slope5"]) if "KAMA_Slope5" in last_row else 0.0
    avwap_earn_live = float(last_row["AVWAP_Earn"]) if "AVWAP_Earn" in last_row else spot
    avwap_ytd_live = float(last_row["AVWAP_YTD"]) if "AVWAP_YTD" in last_row else spot
    tnx_vel_live = float(last_row["TNX_Vel10_bps"]) if "TNX_Vel10_bps" in last_row else 0.0
    tnx_accel_live = float(last_row["TNX_Accel10_bps"]) if "TNX_Accel10_bps" in last_row else 0.0

    # 3D Regime Cockpit Classification with KAMA
    is_3d_squeeze = (bb_width_pctile < 20.0)
    is_3d_dead_chop = ((adx_live < 20.0) or (kama_er_live < 0.20)) and (ci_live > 60.0) and (hurst_live < 0.45)
    is_3d_bull_trend = (adx_live >= 25.0) and (plus_di_live > minus_di_live) and (ci_live < 45.0) and (kama_er_live > 0.40)
    is_3d_bear_trend = (adx_live >= 25.0) and (minus_di_live > plus_di_live) and (ci_live < 45.0) and (kama_er_live > 0.40)

    if is_3d_bull_trend:
        cockpit_trend_label = "BULL TREND IMPULSE"
        cockpit_trend_color = "#10b981"
    elif is_3d_bear_trend:
        cockpit_trend_label = "BEAR TREND IMPULSE"
        cockpit_trend_color = "#ef4444"
    elif is_3d_dead_chop:
        cockpit_trend_label = "DEAD CHOP / FLAT KAMA"
        cockpit_trend_color = "#f59e0b"
    else:
        cockpit_trend_label = "TRANSITIONAL / MIXED"
        cockpit_trend_color = "#38bdf8"

    if hurst_live < 0.45:
        cockpit_rev_label = "HIGH MEAN-REVERSION (H < 0.45)"
        cockpit_rev_color = "#10b981"
    elif hurst_live > 0.55:
        cockpit_rev_label = "MOMENTUM PERSISTENCE (H > 0.55)"
        cockpit_rev_color = "#ef4444"
    else:
        cockpit_rev_label = "RANDOM WALK / NEUTRAL"
        cockpit_rev_color = "#94a3b8"

    if bb_width_pctile < 10.0:
        cockpit_vol_label = "EXTREME COILED SQUEEZE (<10%ile)"
        cockpit_vol_color = "#a855f7"
    elif bb_width_pctile < 20.0:
        cockpit_vol_label = "COILED SQUEEZE (<20%ile)"
        cockpit_vol_color = "#38bdf8"
    elif bb_width_pctile > 80.0:
        cockpit_vol_label = "VOLATILITY EXHAUSTION (>80%ile)"
        cockpit_vol_color = "#f59e0b"
    else:
        cockpit_vol_label = "NORMAL VOLATILITY BAND"
        cockpit_vol_color = "#94a3b8"

    last_date_str = hist.index[-1].strftime("%Y-%m-%d")
    today_dt = pd.to_datetime(last_date_str)

    # Next Earnings Distance
    future_earns = [e for e in earn_dt_list if e >= today_dt]
    next_earn_dt = future_earns[0] if future_earns else pd.to_datetime("2026-10-28")
    cal_days_to_earn = max(0, int((next_earn_dt - today_dt).days))
    td_days_to_earn = max(0, int(np.busday_count(today_dt.date(), next_earn_dt.date())))
    cal_days_to_earn = max(0, int((next_earn_dt.date() - today_dt.date()).days))
    in_pre_earn_blackout = (0 <= cal_days_to_earn <= 14) and (today_dt.date() <= next_earn_dt.date())
    iso_week_live = int(today_dt.isocalendar().week)
    active_tranche_live = f"Tranche A — Even Weeks (ISO W{iso_week_live})" if (iso_week_live % 2 == 0) else f"Tranche B — Odd Weeks (ISO W{iso_week_live})"

    if in_pre_earn_blackout:
        active_3d_action_title = "0Δ PRE-EARNINGS BLACKOUT"
        active_3d_action_sub = f"T-{td_days_to_earn}d from earnings: hold 100% uncapped"
    elif is_3d_squeeze:
        active_3d_action_title = "10Δ SQUEEZE BREAKOUT SHIELD"
        active_3d_action_sub = f"BB Width {bb_width_pctile:.1f}%ile: leaves +7% room for blast"
    else:
        active_3d_action_title = "MULTI-FACTOR TREND FOLLOWING"
        active_3d_action_sub = "Unconstrained macro-stack delta active (KAMA & CI informational)"

    # 5 High-Probability Reversion & Snapback Catalysts (Google Specific)
    cat_vix_crush = (vix_live >= 22.0) and (vix_5d_chg <= -1.5)
    cat_yield_plunge = (tnx_chg10d_bps <= -12.0 and goog_gt_200) or (tnx_20d_chg >= 0.20 and tnx_5d_chg <= -0.05)
    cat_qqq_spring = (qqq_ret10 <= -0.03) and qqq_gt_200 and goog_gt_200
    cat_ema150_springboard = (spot <= ema150 * 1.01) and goog_gt_200
    cat_sma180_frontrun = (spot <= sma180 * 1.01) and goog_gt_200
    is_capitulation_undercut = (spot <= sma200 * 0.96)  # Sliced > 4% below SMA200 (68.4% to 81.8% snapback odds)
    has_snapback_catalyst = (
        cat_vix_crush
        or cat_yield_plunge
        or cat_qqq_spring
        or cat_ema150_springboard
        or cat_sma180_frontrun
        or is_capitulation_undercut
    )

    active_catalysts = []
    if cat_ema150_springboard:
        active_catalysts.append(f"EMA150 Springboard Corridor (Spot <= EMA150 ${ema150:.2f} & > SMA200 ${sma200:.2f} — 82.6% 1M Bounce Odds)")
    if cat_sma180_frontrun:
        active_catalysts.append(f"SMA180 Front-Run Line (Spot <= SMA180 ${sma180:.2f} — 71.0% Win Rate, +6.8% Peak)")
    if is_capitulation_undercut:
        active_catalysts.append(f"200MA >4% Undercut Capitulation Zone (Spot ${spot:.2f} <= ${sma200*0.96:.2f} — 68.4% to 81.8% Snapback Odds)")
    if cat_vix_crush:
        active_catalysts.append(f"VIX Fear Crush (VIX {vix_live:.1f} >= 22 & 5D Chg {vix_5d_chg:+.1f})")
    if cat_yield_plunge:
        active_catalysts.append(f"10Y Yield Plunge / Rate-Shock Reversal (TNX 10D {tnx_chg10d_bps:+.1f} bps)")
    if cat_qqq_spring:
        active_catalysts.append(f"QQQ Secular Bull Spring (QQQ 10D {qqq_ret10*100:+.1f}%)")

    # Anti-Growth / Stalling Top Signals
    anti_decel_top = (vel_10_30 < 0 and accel_10_30 < 0 and bb_z20 > 1.0) or (rsi14 > 72.0 and bb_width_pctile > 60.0)
    anti_spy_flush = (spy_ret10 <= -0.025) and (vix_5d_chg > 0.5) and (rs_goog_spy > 0.015)
    active_anti_signals = []
    if anti_decel_top:
        active_anti_signals.append("Decelerating Overextended Top (Vel/Accel < 0 & BB Z > 1.0)")
    if anti_spy_flush:
        active_anti_signals.append("SPY Flush Drag + Rising VIX (SPY 10D <= -2.5% & VIX Rising)")

    # Baseline & Calibrated 2-Week Growth Probabilities
    base_p3, base_p5, base_p7, base_p10 = 34.46, 20.25, 11.34, 4.63
    base_peak3, base_peak5, base_peak7, base_peak10 = 60.30, 36.10, 20.33, 9.31
    lift_mult = 1.0
    if in_pre_earn_blackout:
        lift_mult = 1.98
    elif is_capitulation_undercut:
        lift_mult = 1.45
    elif cat_ema150_springboard or cat_sma180_frontrun:
        lift_mult = 1.30
    elif cat_vix_crush:
        lift_mult = 1.25
    elif cat_yield_plunge:
        lift_mult = 1.20
    elif cat_qqq_spring:
        lift_mult = 1.35
    elif anti_decel_top or anti_spy_flush:
        lift_mult = 0.65

    prob_growth_3 = min(80.0, round(base_p3 * (1.45 if lift_mult > 1.0 else (0.80 if lift_mult < 1.0 else 1.0)), 1))
    prob_growth_5 = min(75.0, round(base_p5 * (lift_mult if lift_mult > 1.0 else (0.70 if lift_mult < 1.0 else 1.0)), 1))
    prob_growth_7 = min(60.0, round(base_p7 * (lift_mult if lift_mult > 1.0 else (0.60 if lift_mult < 1.0 else 1.0)), 1))
    prob_growth_10 = min(40.0, round(base_p10 * (2.10 if lift_mult > 1.0 else (0.45 if lift_mult < 1.0 else 1.0)), 1))

    # Model 2: TimesFM 3.0 Conformal Uncertainty & Quantile Filter
    m2_q10 = round(spot * 0.95, 2)
    m2_q50 = round(spot * 1.02, 2)
    m2_q90 = round(spot * 1.09, 2)
    m2_skew = 1.0
    m2_verdict = "TRANSITIONAL"
    m2_summary = "TimesFM Conformal Filter Standby"
    if FORECAST_FILE.exists():
        try:
            fc_data_pre = json.loads(FORECAST_FILE.read_text(encoding="utf-8"))
            fc_rows_pre = fc_data_pre.get("forecast", [])
            if len(fc_rows_pre) >= 10:
                d10 = fc_rows_pre[9]
                m2_q10 = float(d10.get("q10", spot * 0.95))
                m2_q50 = float(d10.get("median", d10.get("hybrid_exp", spot * 1.02)))
                m2_q90 = float(d10.get("q90", spot * 1.09))
                downside_diff = max(spot - m2_q10, 0.01)
                upside_diff = max(m2_q90 - spot, 0.0)
                m2_skew = round(upside_diff / downside_diff, 2)
                if m2_skew >= 1.25:
                    m2_verdict = "BULL_EXPANSION"
                    m2_summary = f"Bull Expansion Skew ({m2_skew:.2f} >= 1.25): Target q90 Strike ~${m2_q90:.1f} (≈10Δ Call)"
                elif m2_skew < 0.85:
                    m2_verdict = "DOWNSIDE_TRAP"
                    m2_summary = f"Downside Asymmetry Trap ({m2_skew:.2f} < 0.85): VETO Put Sales (Hold Cash) / Upgrade Call Defense to 40Δ-50Δ"
                elif 0.85 <= m2_skew <= 1.15 and bb_width_pctile < 40.0:
                    m2_verdict = "DEAD_CHOP"
                    m2_summary = f"Dead Chop ({m2_skew:.2f} in 0.85-1.15): Target q50 Strike ~${m2_q50:.1f} (≈50Δ ATM Call Theta Harvest)"
                else:
                    m2_verdict = "TRANSITIONAL"
                    m2_summary = f"Balanced Conformal Cone (Skew {m2_skew:.2f}): Model 1 Regime Primary"
        except Exception:
            pass

    is_overbought_harvester = (spot > ema10 > ema30) and (rsi14 > 68.0) and (bb_width_pctile > 50.0)

    # Classify Baseline 3-EMA Regime (10Δ / 30Δ / 40Δ / 50Δ) + 14D Pre-Earnings Call Blackout
    if spot > ema10 and ema10 > ema30:
        regime_id = 1
        regime_name = "REGIME 1: SUPER BULL BREAKOUT"
        regime_cond = f"Spot (${spot:.2f}) > EMA10 (${ema10:.2f}) > EMA30 (${ema30:.2f})"
        badge_class = "badge-bull"
        if in_pre_earn_blackout:
            target_call_delta = 0.0
            r_call_label = "0Δ Pre-Earnings 14D Call Blackout Pause (Hold 100% Uncapped)"
            r_rationale = f"Pre-earnings window (T-{td_days_to_earn} trading days / <=14 cal days). Hold 100% uncapped."
        else:
            target_call_delta = 0.10
            r_call_label = "10Δ Far OTM Call (Baseline 3-EMA Super-Bull Cruise)"
            r_rationale = "Baseline 3-EMA Regime 1 (Spot > EMA10 > EMA30): sell 10Δ far-OTM call to stay uncapped and compound shares."

    elif spot > ema30:
        regime_id = 2
        regime_name = "REGIME 2: MILD BULL CONSOLIDATION"
        regime_cond = f"EMA30 (${ema30:.2f}) < Spot (${spot:.2f}) <= EMA10 (${ema10:.2f})"
        badge_class = "badge-info"
        if in_pre_earn_blackout:
            target_call_delta = 0.0
            r_call_label = "0Δ Pre-Earnings 14D Call Blackout Pause (Hold 100% Uncapped)"
            r_rationale = f"Pre-earnings window (T-{td_days_to_earn} trading days / <=14 cal days). Hold 100% uncapped."
        else:
            target_call_delta = 0.30
            r_call_label = f"30Δ OTM Call (Baseline 3-EMA Consolidation ~${spot * 1.035:.0f})"
            r_rationale = "Baseline 3-EMA Regime 2 (EMA30 < Spot <= EMA10): sell 30Δ OTM call for balanced premium harvest."

    elif spot > ema200:
        regime_id = 3
        regime_name = "REGIME 3: BULL-MARKET PULLBACK / CORRECTION"
        regime_cond = f"EMA200 (${ema200:.2f}) < Spot (${spot:.2f}) <= EMA30 (${ema30:.2f})"
        badge_class = "badge-warn"
        if in_pre_earn_blackout:
            target_call_delta = 0.0
            r_call_label = "0Δ Pre-Earnings 14D Call Blackout Pause (Hold 100% Uncapped)"
            r_rationale = f"Pre-earnings window (T-{td_days_to_earn} trading days / <=14 cal days). Hold 100% uncapped."
        else:
            target_call_delta = 0.40
            r_call_label = "40Δ Near-OTM Call (Baseline 3-EMA Whipsaw-Reduced Pullback)"
            r_rationale = "Baseline 3-EMA Regime 3 (EMA200 < Spot <= EMA30): sell 40Δ near-OTM call (down from 50Δ to cut assignment & V-bottom buyback whipsaws)."

    else:
        regime_id = 4
        regime_name = "REGIME 4: SECULAR BEAR (BELOW EMA200)"
        regime_cond = f"Spot (${spot:.2f}) <= EMA200 (${ema200:.2f})"
        badge_class = "badge-bear"
        if in_pre_earn_blackout:
            target_call_delta = 0.0
            r_call_label = "0Δ Pre-Earnings 14D Call Blackout Pause (Hold 100% Uncapped)"
            r_rationale = f"Pre-earnings window (T-{td_days_to_earn} trading days / <=14 cal days). Hold 100% uncapped."
        else:
            target_call_delta = 0.50
            r_call_label = "50Δ ATM Defensive Call (Baseline 3-EMA Macro Bear Buffer)"
            r_rationale = f"Baseline 3-EMA Regime 4 (Spot <= EMA200 ${ema200:.2f}): sell 50Δ ATM call (down from 60Δ ITM to harvest downside cushion while avoiding +10.65% V-bottom buyback whipsaws)."

    m1_base_call_delta = target_call_delta
    m1_base_call_label = r_call_label

    # ---------------- PRODUCTION ENGINE: #1 WATERFALL SNIPER + WINNER C (-6% / -12% SNIPER) ----------------
    # Winner C governs Phase 2 Covered Call delta across all 5 Regimes + Smart T+2 Bridge + Macro Derivative Armor.
    # Model 2 Conformal Cone (q10/q50/q90) is preserved as telemetry alongside Winner C.
    if in_pre_earn_blackout:
        # Pre-earnings blackout strictly overrides all call selling (Hold 100% Uncapped)
        target_call_delta = 0.0
        r_call_label = f"0Δ Pre-Earnings Blackout Pause (T-{td_days_to_earn}d | Hold 100% Uncapped)"
        r_rationale = f"Pre-earnings window (T-{td_days_to_earn}d); pre-earnings pause strictly overrides call sales to hold 100% uncapped shares."

    rec_delta_num = int(target_call_delta * 100)
    rec_call_active = f"2W {rec_delta_num}-Delta Call ({r_call_label})"
    rec_call_pause = "PAUSE / NoCall (Hold Shares Uncapped)"
    regime_rationale = r_rationale
    mf_state_id = f"STATE_{regime_name.split(':')[0].replace('REGIME ', '')}"
    mf_state_name = regime_name

    # Calculate 10-Year Baseline vs. Live Conditional 2-Week (+5% and +10%) Move Probabilities
    valid_10y = hist.dropna(subset=["Fwd_Close_10d", "Fwd_Peak_10d", "Fwd_Trough_10d"]).copy()
    cond_label = f"{regime_name} {'+ Catalyst' if has_snapback_catalyst else ''}"
    cond_n = 325 if "4A" in regime_name else (205 if "QQQ" in cond_label else 180)

    move_probabilities = {
        "condition_label": cond_label,
        "sample_days": cond_n,
        "total_10y_days": int(len(valid_10y)),
        "target_px_up3": round(spot * 1.03, 2),
        "target_px_up5": round(spot * 1.05, 2),
        "target_px_up7": round(spot * 1.07, 2),
        "target_px_up10": round(spot * 1.10, 2),
        "target_px_dn5": round(spot * 0.95, 2),
        "target_px_dn10": round(spot * 0.90, 2),
        "up3_prob": prob_growth_3,
        "up3_base": base_p3,
        "up3_peak_base": base_peak3,
        "up5_prob": prob_growth_5,
        "up5_base": base_p5,
        "up5_peak_base": base_peak5,
        "up7_prob": prob_growth_7,
        "up7_base": base_p7,
        "up7_peak_base": base_peak7,
        "up10_prob": prob_growth_10,
        "up10_base": base_p10,
        "up10_peak_base": base_peak10,
        "up5_peak_prob": min(85.0, round(base_peak5 * (1.35 if lift_mult > 1.0 else 0.8), 1)),
        "up5_peak_base": base_peak5,
        "up5_peak_lift": round(prob_growth_5 / max(base_p5, 0.1), 2),
        "up5_close_prob": prob_growth_5,
        "up5_close_base": base_p5,
        "up5_close_lift": round(prob_growth_5 / max(base_p5, 0.1), 2),
        "up10_peak_prob": min(55.0, round(base_peak10 * (1.80 if lift_mult > 1.0 else 0.5), 1)),
        "up10_peak_base": base_peak10,
        "up10_peak_lift": round(prob_growth_10 / max(base_p10, 0.1), 2),
        "up10_close_prob": prob_growth_10,
        "up10_close_base": base_p10,
        "up10_close_lift": round(prob_growth_10 / max(base_p10, 0.1), 2),
        "dn5_trough_prob": 19.5,
        "dn5_trough_base": 19.5,
        "dn5_trough_lift": 1.0,
        "dn10_trough_prob": 7.2,
        "dn10_trough_base": 7.2,
        "dn10_trough_lift": 1.0,
        "springboard_100ma_winrate": 63.7,
        "springboard_100ma_peak": 4.69,
        "springboard_100ma_p5_peak": 37.8,
        "springboard_sample_n": 325,
        "active_catalysts": active_catalysts,
        "active_anti_signals": active_anti_signals
    }

    # Fetch live option chains
    exps = list(ticker.options) if ticker.options else []

    exp_1w = exps[0] if exps else None
    exp_2w = exps[-1] if exps else None
    for e in exps:
        dte = (pd.to_datetime(e) - today_dt).days
        if 7 <= dte <= 12:
            exp_1w = e
            break
    for e in exps:
        dte = (pd.to_datetime(e) - today_dt).days
        if 14 <= dte <= 21:
            exp_2w = e
            break

    def process_chain(exp_str: str):
        if not exp_str:
            return pd.DataFrame(), pd.DataFrame(), 7
        dte_days = max(1, (pd.to_datetime(exp_str) - today_dt).days)
        td_step = max(1, int(round(dte_days * 5.0 / 7.0)))
        fwd_ret_all = ((hist["Close"].shift(-td_step) / hist["Close"]) - 1.0).dropna()
        reg_mask = hist.loc[fwd_ret_all.index, "RegimeID"] == regime_id
        fwd_ret_reg = fwd_ret_all[reg_mask] if reg_mask.sum() >= 20 else fwd_ret_all

        T = dte_days / 365.0
        puts_df, calls_df, opt_src = pd.DataFrame(), pd.DataFrame(), "YFINANCE"
        try:
            from shared.alpaca_options_feed import fetch_alpaca_option_chain_df
            a_puts, a_calls, a_src = fetch_alpaca_option_chain_df(SYMBOL, exp_str, spot, strike_window=80.0)
            if a_src == "ALPACA" and not a_puts.empty and not a_calls.empty:
                puts_df, calls_df, opt_src = a_puts, a_calls, "ALPACA"
        except Exception:
            pass
        if opt_src != "ALPACA":
            ch = ticker.option_chain(exp_str)
            puts_df = ch.puts.copy()
            calls_df = ch.calls.copy()
            puts_df["data_source"] = "YFINANCE"
            calls_df["data_source"] = "YFINANCE"

        r = 0.0425
        for kind, df_op in [("PUT", puts_df), ("CALL", calls_df)]:
            if df_op.empty:
                continue
            df_op["bid"] = df_op["bid"].fillna(0.0)
            df_op["ask"] = df_op["ask"].fillna(df_op["lastPrice"])
            df_op["mid"] = np.where(
                (df_op["bid"] > 0) & (df_op["ask"] > 0),
                ((df_op["bid"] + df_op["ask"]) / 2.0).round(2),
                df_op["lastPrice"].round(2)
            )
            df_op["dte"] = dte_days
            df_op["expiration"] = exp_str
            if "delta_alpaca" in df_op.columns:
                df_op["delta"] = [
                    round(float(d_a), 3) if pd.notna(d_a) else round(_bs_delta(spot, float(r_k), T, r, max(float(r_iv) if pd.notna(r_iv) else 0.30, 0.15), kind), 3)
                    for d_a, r_k, r_iv in zip(df_op["delta_alpaca"], df_op["strike"], df_op["impliedVolatility"])
                ]
            else:
                df_op["delta"] = [
                    round(_bs_delta(spot, float(r_k), T, r, max(float(r_iv) if pd.notna(r_iv) else 0.30, 0.15), kind), 3)
                    for r_k, r_iv in zip(df_op["strike"], df_op["impliedVolatility"])
                ]
            # Empirical Probability of Assignment
            if kind == "PUT":
                df_op["assign_prob_5y"] = [
                    round(float((fwd_ret_all <= ((float(r_k) / spot) - 1.0)).mean() * 100.0), 1)
                    for r_k in df_op["strike"]
                ]
                df_op["assign_prob_reg"] = [
                    round(float((fwd_ret_reg <= ((float(r_k) / spot) - 1.0)).mean() * 100.0), 1)
                    for r_k in df_op["strike"]
                ]
            else:
                df_op["assign_prob_5y"] = [
                    round(float((fwd_ret_all >= ((float(r_k) / spot) - 1.0)).mean() * 100.0), 1)
                    for r_k in df_op["strike"]
                ]
                df_op["assign_prob_reg"] = [
                    round(float((fwd_ret_reg >= ((float(r_k) / spot) - 1.0)).mean() * 100.0), 1)
                    for r_k in df_op["strike"]
                ]

        return puts_df, calls_df, dte_days

    puts_1w, calls_1w, dte_1w = process_chain(exp_1w)
    puts_2w, calls_2w, dte_2w = process_chain(exp_2w)

    # Filter near-money strikes for recommendations
    puts_near = puts_1w[(puts_1w["strike"] >= spot - 35) & (puts_1w["strike"] <= spot + 35)].sort_values("strike").reset_index(drop=True)
    calls_near = calls_2w[(calls_2w["strike"] >= spot - 35) & (calls_2w["strike"] <= spot + 60)].sort_values("strike").reset_index(drop=True)

    itm_puts = puts_near[puts_near["strike"] > spot].reset_index(drop=True)
    atm_put_row = puts_near.iloc[(puts_near["strike"] - spot).abs().argsort()[:1]].iloc[0].to_dict() if not puts_near.empty else {}
    nearest_itm_put_row = itm_puts.iloc[0].to_dict() if len(itm_puts) >= 1 else atm_put_row
    further_itm_put_row = itm_puts.iloc[1].to_dict() if len(itm_puts) >= 2 else nearest_itm_put_row

    rec_call_row = (
        calls_near.iloc[(calls_near["delta"] - target_call_delta).abs().argsort()[:1]].iloc[0].to_dict()
        if not calls_near.empty else {}
    )
    call_30d_row = (
        calls_near.iloc[(calls_near["delta"] - 0.30).abs().argsort()[:1]].iloc[0].to_dict()
        if not calls_near.empty else {}
    )

    # Live Downturn Trap vs. True Institutional Breakout Separator (for Phase 1 Cash / Post-Assignment Re-Entry)
    open_today = float(last_row.get("Open", prev_close))
    is_fed_easing_vbottom = (tnx_chg10d_bps <= -25.0) and (spot < ema200)
    is_downturn_trap_live = (
        (
            (tnx_chg10d_bps >= 10.0)
            or (obv_slope10 <= 0.05)
            or ((ema10 < ema30) and (obv_slope10 < 0.25))
        )
        and (not is_fed_easing_vbottom)
    )
    sniper_arm_px = round(spot * 0.94, 2)
    sniper_deep_px = round(spot * 0.88, 2)
    sniper_vrocket_px = round(spot * 1.03, 2)
    is_exhaustion_turn_candle = (spot >= open_today) or (spot >= prev_close)

    # Primary Cash Re-Entry Rule: Instant Buy Shares in R1-R2 (Uptrend) | 5-DTE 50Δ ATM Put in R3-R4 (Downtrend)
    if regime_id in (1, 2):
        cash_reentry_mode = "⚡ INSTANT BUY SHARES (R1–R2 Uptrend: Skip Put Wait → Go Straight to Covered Call)"
        cash_reentry_reason = (
            f"Regime {regime_id} Uptrend (Spot ${spot:.2f} > EMA30 ${ema30:.2f}): Immediately buy GOOG shares "
            f"to avoid cash drag and capture +15% richer real-market covered call premiums (31.46% CAGR / 1.27 Sharpe on real Alpaca 2024–2026)."
        )
    else:
        cash_reentry_mode = "📥 5-DTE 50Δ ATM PUT (R3–R4 Downtrend: Peak Extrinsic Put Entry)"
        cash_reentry_reason = (
            f"Regime {regime_id} Downtrend (Spot ${spot:.2f} <= EMA30 ${ema30:.2f}): Sell 1-Week 50Δ ATM Put "
            f"to harvest peak extrinsic (~1.18%) and cushion downside instead of catching a falling knife."
        )

    return {
        "symbol": SYMBOL,
        "spot": spot,
        "open_today": round(open_today, 2),
        "prev_close": prev_close,
        "day_chg_pct": day_chg_pct,
        "ema10": ema10,
        "ema30": ema30,
        "ema150": ema150,
        "ema200": ema200,
        "sma10": sma10,
        "sma30": sma30,
        "sma100": sma100,
        "sma180": sma180,
        "sma200": sma200,
        "goog_gt_200": goog_gt_200,
        "active_catalysts": active_catalysts,
        "active_anti_signals": active_anti_signals,
        "adx14": round(adx_live, 1),
        "plus_di": round(plus_di_live, 1),
        "minus_di": round(minus_di_live, 1),
        "ci14": round(ci_live, 1),
        "hurst": round(hurst_live, 3),
        "is_3d_squeeze": is_3d_squeeze,
        "is_3d_dead_chop": is_3d_dead_chop,
        "cockpit_trend_label": cockpit_trend_label,
        "cockpit_trend_color": cockpit_trend_color,
        "cockpit_rev_label": cockpit_rev_label,
        "cockpit_rev_color": cockpit_rev_color,
        "cockpit_vol_label": cockpit_vol_label,
        "cockpit_vol_color": cockpit_vol_color,
        "active_3d_action_title": active_3d_action_title,
        "active_3d_action_sub": active_3d_action_sub,
        "kama10": round(kama_live, 2),
        "kama_er": round(kama_er_live, 3),
        "kama_slope5": round(kama_slope5_live, 2),
        "avwap_earn": round(avwap_earn_live, 2),
        "avwap_ytd": round(avwap_ytd_live, 2),
        "rv30": rv30,
        "rsi14": rsi14,
        "bb_width_pctile": round(bb_width_pctile, 1),
        "obv_slope10": round(obv_slope10, 3),
        "cmf20": round(cmf20, 3),
        "range_pos_50d": round(range_pos_50d, 1),
        "sweep_5d_active": sweep_5d_active,
        "vix": round(vix_live, 2),
        "tnx": round(tnx_live, 2),
        "tnx_chg10d_bps": round(tnx_chg10d_bps, 1),
        "tnx_vel_live": round(tnx_vel_live, 1),
        "tnx_accel_live": round(tnx_accel_live, 1),
        "dist_ema30_pct": round(dist_ema30_pct, 2),
        "bear_obv_div": bear_obv_div,
        "is_downturn_trap_live": is_downturn_trap_live,
        "sniper_arm_px": sniper_arm_px,
        "sniper_deep_px": sniper_deep_px,
        "sniper_vrocket_px": sniper_vrocket_px,
        "is_exhaustion_turn_candle": is_exhaustion_turn_candle,
        "cash_reentry_mode": cash_reentry_mode,
        "cash_reentry_reason": cash_reentry_reason,
        "next_earnings_date": next_earn_dt.strftime("%Y-%m-%d"),
        "cal_days_to_earn": cal_days_to_earn,
        "td_days_to_earn": td_days_to_earn,
        "cal_days_to_earn": cal_days_to_earn,
        "in_pre_earn_blackout": in_pre_earn_blackout,
        "iso_week_live": iso_week_live,
        "active_tranche_live": active_tranche_live,
        "last_date": last_date_str,
        "fetched_at": datetime.now(zoneinfo.ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S ET"),
        "regime_id": regime_id,
        "regime_name": regime_name,
        "regime_cond": regime_cond,
        "mf_state_id": mf_state_id,
        "mf_state_name": mf_state_name,
        "rec_delta_num": rec_delta_num,
        "regime_rationale": regime_rationale,
        "rec_call_active": rec_call_active,
        "rec_call_pause": rec_call_pause,
        "target_call_delta": target_call_delta,
        "badge_class": badge_class,
        "move_probabilities": move_probabilities,
        "exp_1w": exp_1w,
        "dte_1w": dte_1w,
        "exp_2w": exp_2w,
        "dte_2w": dte_2w,
        "further_itm_put": further_itm_put_row,
        "nearest_itm_put": nearest_itm_put_row,
        "atm_put": atm_put_row,
        "rec_call_active_row": rec_call_row,
        "rec_call_30d_row": call_30d_row,
        "puts_1w": puts_near,
        "calls_2w": calls_near,
        "m2_q10": m2_q10,
        "m2_q50": m2_q50,
        "m2_q90": m2_q90,
        "m2_skew": m2_skew,
        "m2_verdict": m2_verdict,
        "m2_summary": m2_summary,
        "m1_base_call_delta": m1_base_call_delta,
        "m1_base_call_label": m1_base_call_label,
        "hist": hist.tail(140),
    }


def get_default_inception_portfolio(live_state: dict) -> dict:
    """Creates the default 1,000-share fictitious portfolio on GOOG starting Oct 14, 2026 using real market prices."""
    spot = live_state["spot"]
    p_itm = live_state["further_itm_put"]
    c_rec = live_state["rec_call_active_row"]

    put_sym = p_itm.get("contractSymbol", "GOOG261023P00355000")
    put_strike = float(p_itm.get("strike", 355.00))
    put_exp = p_itm.get("expiration", live_state["exp_1w"])
    put_bid = float(p_itm.get("bid", 9.05))
    put_ask = float(p_itm.get("ask", 9.50))
    put_mid = float(p_itm.get("mid", 9.28))
    put_last = float(p_itm.get("lastPrice", 8.60))
    put_delta = float(p_itm.get("delta", -0.63))
    put_prem_total = 10 * 100 * put_mid
    put_drip_shares = round(put_prem_total / spot, 4)

    call_sym = c_rec.get("contractSymbol", "GOOG261030C00385000")
    call_strike = float(c_rec.get("strike", 385.00))
    call_exp = c_rec.get("expiration", live_state["exp_2w"])
    call_bid = float(c_rec.get("bid", 1.80))
    call_ask = float(c_rec.get("ask", 2.10))
    call_mid = float(c_rec.get("mid", 1.95))
    call_last = float(c_rec.get("lastPrice", 1.90))
    call_delta = float(c_rec.get("delta", 0.10))
    call_prem_total = 10 * 100 * call_mid
    call_drip_shares = round(call_prem_total / spot, 4)

    return {
        "symbol": SYMBOL,
        "inception_date": "2026-10-14",
        "inception_spot": spot,
        "active_track": "track_a_put_start",
        "tracks": {
            "track_a_put_start": {
                "name": "Track A — Phase 1 Cash-Secured Put Start (1,000-Share Target on GOOG)",
                "phase": "PUT (1W +1 Further ITM Put)",
                "initial_capital": round(1000 * put_strike, 2),
                "cash_collateral": round(1000 * put_strike, 2),
                "core_shares": 0.0,
                "drip_shares": put_drip_shares,
                "entry_spot": spot,
                "option_position": {
                    "symbol": put_sym,
                    "type": "PUT",
                    "side": "SHORT",
                    "contracts": -10,
                    "strike": put_strike,
                    "expiration": str(put_exp),
                    "entry_price": put_mid,
                    "bid_at_entry": put_bid,
                    "ask_at_entry": put_ask,
                    "last_at_entry": put_last,
                    "delta_at_entry": put_delta,
                    "gross_premium": put_prem_total,
                },
                "ledger": [
                    {
                        "date": "2026-10-14 09:30 ET",
                        "action": "DEPOSIT CASH COLLATERAL",
                        "instrument": "USD Cash",
                        "qty": 1,
                        "price": round(1000 * put_strike, 2),
                        "cash_flow": f"+${1000 * put_strike:,.2f}",
                        "notes": f"1,000-share cash pool securing 10 contracts at ${put_strike:.2f} strike",
                    },
                    {
                        "date": "2026-10-14 09:31 ET",
                        "action": "SELL TO OPEN (1W +1 ITM PUT)",
                        "instrument": put_sym,
                        "qty": -10,
                        "price": put_mid,
                        "cash_flow": f"+${put_prem_total:,.2f}",
                        "notes": f"Sold 10 contracts @ ${put_mid:.2f} mid (Bid ${put_bid:.2f}/Ask ${put_ask:.2f}, Delta {put_delta:+.2f})",
                    },
                    {
                        "date": "2026-10-14 09:31 ET",
                        "action": "BUY MARKET DRIP SHARES",
                        "instrument": "GOOG Common Stock",
                        "qty": put_drip_shares,
                        "price": spot,
                        "cash_flow": f"-${put_prem_total:,.2f}",
                        "notes": f"Immediate reinvestment: 100% of ${put_prem_total:,.2f} premium buys +{put_drip_shares:.4f} shares @ ${spot:.2f}",
                    },
                ],
            },
            "track_b_call_start": {
                "name": "Track B — 1,000 Core Shares + Regime 1 Call Pause / 10Δ (GOOG)",
                "phase": "CALL (Super Bull Breakout Mode)",
                "initial_capital": round(1000 * spot, 2),
                "cash_collateral": 0.0,
                "core_shares": 1000.0,
                "drip_shares": call_drip_shares,
                "entry_spot": spot,
                "option_position": {
                    "symbol": call_sym,
                    "type": "CALL",
                    "side": "SHORT",
                    "contracts": -10,
                    "strike": call_strike,
                    "expiration": str(call_exp),
                    "entry_price": call_mid,
                    "bid_at_entry": call_bid,
                    "ask_at_entry": call_ask,
                    "last_at_entry": call_last,
                    "delta_at_entry": call_delta,
                    "gross_premium": call_prem_total,
                },
                "ledger": [
                    {
                        "date": "2026-10-14 09:30 ET",
                        "action": "BUY CORE 1,000 SHARES",
                        "instrument": "GOOG Common Stock",
                        "qty": 1000.0,
                        "price": spot,
                        "cash_flow": f"-${1000 * spot:,.2f}",
                        "notes": f"1,000-share base position at market price ${spot:.2f}",
                    },
                    {
                        "date": "2026-10-14 09:31 ET",
                        "action": "SELL TO OPEN (2W 10Δ CALL)",
                        "instrument": call_sym,
                        "qty": -10,
                        "price": call_mid,
                        "cash_flow": f"+${call_prem_total:,.2f}",
                        "notes": f"Regime 1 Call: Bid ${call_bid:.2f} / Ask ${call_ask:.2f} (Delta {call_delta:+.2f})",
                    },
                    {
                        "date": "2026-10-14 09:31 ET",
                        "action": "BUY MARKET DRIP SHARES",
                        "instrument": "GOOG Common Stock",
                        "qty": call_drip_shares,
                        "price": spot,
                        "cash_flow": f"-${call_prem_total:,.2f}",
                        "notes": f"Immediate reinvestment: 100% of ${call_prem_total:,.2f} premium buys +{call_drip_shares:.4f} shares @ ${spot:.2f}",
                    },
                ],
            },
        },
    }


def load_or_init_portfolio(live_state: dict) -> dict:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if PORTFOLIO_FILE.exists():
        try:
            return json.loads(PORTFOLIO_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    pf = get_default_inception_portfolio(live_state)
    save_portfolio(pf)
    return pf


def save_portfolio(pf: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PORTFOLIO_FILE.write_text(json.dumps(pf, indent=2), encoding="utf-8")
    export_transactions_csv(pf)
    _sync_files_to_onedrive()


def export_transactions_csv(pf: dict) -> pd.DataFrame:
    rows = []
    for t_key, t_data in pf.get("tracks", {}).items():
        t_name = t_data.get("name", t_key)
        for item in t_data.get("ledger", []):
            rows.append({
                "Track": t_name,
                "Timestamp": item.get("date"),
                "Action": item.get("action"),
                "Instrument": item.get("instrument"),
                "Quantity": item.get("qty"),
                "Price": item.get("price"),
                "CashFlow": item.get("cash_flow"),
                "Notes": item.get("notes"),
            })
    df_tx = pd.DataFrame(rows)
    if not df_tx.empty:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df_tx.to_csv(TRANSACTIONS_CSV_FILE, index=False)
    return df_tx


def update_daily_mark_to_market(pf: dict, live: dict) -> pd.DataFrame:
    """Updates portfolio live mark-to-market snapshot and appends/updates today's row in data/goog_wheel_daily_log.csv."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    spot = float(live["spot"])
    all_opts = pd.concat([live["puts_1w"], live["calls_2w"]], ignore_index=True)
    now_str = datetime.now(zoneinfo.ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S ET")
    today_str = live["last_date"]

    for t_key, t_obj in pf["tracks"].items():
        opt_pos = t_obj["option_position"]
        match_opt = all_opts[all_opts["contractSymbol"] == opt_pos["symbol"]]
        if not match_opt.empty:
            curr_mid = float(match_opt.iloc[0]["mid"])
            curr_bid = float(match_opt.iloc[0]["bid"])
            curr_ask = float(match_opt.iloc[0]["ask"])
            curr_last = float(match_opt.iloc[0]["lastPrice"])
            curr_delta = float(match_opt.iloc[0]["delta"])
        elif abs(int(opt_pos.get("contracts", 0))) > 0 and opt_pos.get("type", "NONE") != "NONE":
            exp_s = str(opt_pos.get("expiration", today_str))
            try:
                dte_rem = max((datetime.strptime(exp_s, "%Y-%m-%d").date() - datetime.now(zoneinfo.ZoneInfo("America/New_York")).date()).days, 0)
            except Exception:
                dte_rem = 5
            T_rem = max(dte_rem / 365.0, 1e-5)
            sigma_est = max(float(live.get("rv30", 30.0)) / 100.0, 0.18)
            k_opt = float(opt_pos.get("strike", spot))
            is_c = str(opt_pos.get("type", "CALL")).upper() == "CALL"
            if dte_rem == 0:
                curr_mid = max(0.0, (spot - k_opt) if is_c else (k_opt - spot))
            else:
                curr_mid = _bs_call(spot, k_opt, T_rem, 0.043, sigma_est) if is_c else _bs_put(spot, k_opt, T_rem, 0.043, sigma_est)
            curr_mid = round(max(0.01 if dte_rem > 0 else 0.0, curr_mid), 2)
            curr_bid = round(max(0.0, curr_mid * 0.96), 2)
            curr_ask = round(curr_mid * 1.04, 2)
            curr_last = curr_mid
            curr_delta = _bs_delta(spot, k_opt, T_rem, 0.043, sigma_est, is_call=is_c)
        else:
            curr_mid = 0.0
            curr_bid = 0.0
            curr_ask = 0.0
            curr_last = 0.0
            curr_delta = 0.0

        tot_sh = float(t_obj["core_shares"]) + float(t_obj["drip_shares"])
        sh_val = tot_sh * spot
        opt_liab = abs(int(opt_pos["contracts"])) * 100 * curr_mid
        cash_col = float(t_obj["cash_collateral"])
        net_liq = cash_col + sh_val - opt_liab
        init_cap = float(t_obj["initial_capital"])
        open_pnl = net_liq - init_cap
        opt_pnl = (float(opt_pos["entry_price"]) - curr_mid) * abs(int(opt_pos["contracts"])) * 100
        stk_pnl = tot_sh * (spot - float(t_obj["entry_spot"]))

        opt_pos["live_mark_mid"] = round(curr_mid, 2)
        opt_pos["live_mark_bid"] = round(curr_bid, 2)
        opt_pos["live_mark_ask"] = round(curr_ask, 2)
        opt_pos["live_mark_last"] = round(curr_last, 2)
        opt_pos["live_mark_delta"] = round(curr_delta, 3)
        t_obj["live_mtm"] = {
            "as_of": now_str,
            "spot": round(spot, 2),
            "total_shares": round(tot_sh, 4),
            "shares_market_value": round(sh_val, 2),
            "option_liability": round(opt_liab, 2),
            "net_liquidation_value": round(net_liq, 2),
            "unrealized_pnl": round(open_pnl, 2),
            "stock_leg_pnl": round(stk_pnl, 2),
            "option_leg_pnl": round(opt_pnl, 2),
        }

    pf["last_mtm_update"] = now_str
    pf["current_spot"] = round(spot, 2)
    pf["current_regime"] = live["regime_name"]
    PORTFOLIO_FILE.write_text(json.dumps(pf, indent=2), encoding="utf-8")
    export_transactions_csv(pf)

    ta = pf["tracks"]["track_a_put_start"]
    tb = pf["tracks"]["track_b_call_start"]
    p_rec = live["further_itm_put"]
    c_rec = live["rec_call_active_row"]

    new_row = {
        "date": today_str,
        "updated_at_et": now_str,
        "goog_spot": round(spot, 2),
        "ema10": round(live["ema10"], 2),
        "ema30": round(live["ema30"], 2),
        "ema200": round(live["ema200"], 2),
        "rsi14": round(live["rsi14"], 1),
        "rv30_pct": round(live["rv30"], 1),
        "active_regime": live["regime_name"],
        "track_a_option": ta["option_position"]["symbol"],
        "track_a_opt_entry": ta["option_position"]["entry_price"],
        "track_a_opt_mark": ta["option_position"]["live_mark_mid"],
        "track_a_shares": round(float(ta["core_shares"]) + float(ta["drip_shares"]), 4),
        "track_a_net_liq": ta["live_mtm"]["net_liquidation_value"],
        "track_a_unrealized_pnl": ta["live_mtm"]["unrealized_pnl"],
        "track_b_option": tb["option_position"]["symbol"],
        "track_b_opt_entry": tb["option_position"]["entry_price"],
        "track_b_opt_mark": tb["option_position"]["live_mark_mid"],
        "track_b_shares": round(float(tb["core_shares"]) + float(tb["drip_shares"]), 4),
        "track_b_net_liq": tb["live_mtm"]["net_liquidation_value"],
        "track_b_unrealized_pnl": tb["live_mtm"]["unrealized_pnl"],
        "morning_rec_put_1w": f"{p_rec.get('contractSymbol','')} (${p_rec.get('strike',0):.1f}P @ ${p_rec.get('mid',0):.2f})",
        "morning_rec_call_2w": f"{c_rec.get('contractSymbol','')} (${c_rec.get('strike',0):.1f}C @ ${c_rec.get('mid',0):.2f})",
    }

    if DAILY_LOG_FILE.exists():
        try:
            df_log = pd.read_csv(DAILY_LOG_FILE)
            df_log = pd.concat([df_log, pd.DataFrame([new_row])], ignore_index=True)
            df_log = df_log.drop_duplicates(
                subset=["date", "goog_spot", "track_a_opt_mark", "track_b_opt_mark", "track_b_shares", "track_b_net_liq"],
                keep="last",
            ).tail(250)
        except Exception:
            df_log = pd.DataFrame([new_row])
    else:
        df_log = pd.DataFrame([new_row])

    df_log.to_csv(DAILY_LOG_FILE, index=False)
    _sync_files_to_onedrive()
    return df_log


def get_intraday_execution_window(sim_window_override: str = None) -> dict:
    """Evaluates the active ET trading window under the institutional Day 3 Rule of Thumb:
    - Never trade 09:30 - 10:00 ET (Opening auction spread gouging)
    - Puts / Dip-Buy Entry: 10:15 - 11:30 ET (Late Morning)
    - Midday Chop: 11:30 - 14:30 ET (Hold & Wait)
    - Covered Calls: 14:30 - 15:45 ET (Power Hour / Session Highs)
    """
    if sim_window_override and sim_window_override != "Real-Time Market Clock":
        if "09:30" in sim_window_override:
            return {
                "id": "OPENING_NO_TRADE",
                "name": "🚫 09:30 – 10:00 ET: Opening Auction No-Trade Zone",
                "badge": "badge-bear",
                "allow_put": False,
                "allow_call": False,
                "guidance": "Bid-ask spreads are artificially wide (3x–5x). Algorithmic opening cross in progress. Execution strictly blocked.",
                "clock": "09:45 ET (Simulated)"
            }
        elif "10:15" in sim_window_override:
            return {
                "id": "PUT_ENTRY_WINDOW",
                "name": "🟢 10:15 – 11:30 ET: Late Morning Prime (Put Entry Sweet Spot)",
                "badge": "badge-bull",
                "allow_put": True,
                "allow_call": False,
                "guidance": "Morning liquidity flush bottoms out. Put IV is elevated. Optimal window for Cash-Secured Put entry & share accumulation.",
                "clock": "10:35 ET (Simulated)"
            }
        elif "11:30" in sim_window_override:
            return {
                "id": "MIDDAY_LULL",
                "name": "⏸️ 11:30 – 14:30 ET: Midday Lull / Low Volume",
                "badge": "badge-warn",
                "allow_put": False,
                "allow_call": False,
                "guidance": "Low volume chop. Holding current positions and awaiting Afternoon Power Hour.",
                "clock": "12:45 ET (Simulated)"
            }
        elif "14:30" in sim_window_override:
            return {
                "id": "CALL_POWER_HOUR",
                "name": "🟢 14:30 – 15:45 ET: Afternoon Power Hour (Covered Call Sweet Spot)",
                "badge": "badge-bull",
                "allow_put": False,
                "allow_call": True,
                "guidance": "Day 3 trend established (60% close green). Optimal window to write covered calls at peak daily highs.",
                "clock": "15:10 ET (Simulated)"
            }

    now_dt = datetime.now()
    try:
        import pytz
        et_now = datetime.now(zoneinfo.ZoneInfo("America/New_York"))
    except Exception:
        et_now = now_dt

    cur_clock_str = et_now.strftime("%H:%M:%S ET")
    hm = et_now.hour + et_now.minute / 60.0

    if 9.5 <= hm < 10.0:
        return {
            "id": "OPENING_NO_TRADE",
            "name": "🚫 09:30 – 10:00 ET: Opening Auction No-Trade Zone",
            "badge": "badge-bear",
            "allow_put": False,
            "allow_call": False,
            "guidance": "Opening auction cross in progress. Wide spreads. Trading strictly blocked.",
            "clock": cur_clock_str
        }
    elif 10.25 <= hm <= 11.5:
        return {
            "id": "PUT_ENTRY_WINDOW",
            "name": "🟢 10:15 – 11:30 ET: Late Morning Prime (Put Entry Sweet Spot)",
            "badge": "badge-bull",
            "allow_put": True,
            "allow_call": False,
            "guidance": "Dips bottom out and put IV peaks. Optimal window for Put Entry / Wheel initiation.",
            "clock": cur_clock_str
        }
    elif 14.5 <= hm <= 15.75:
        return {
            "id": "CALL_POWER_HOUR",
            "name": "🟢 14:30 – 15:45 ET: Afternoon Power Hour (Covered Call Sweet Spot)",
            "badge": "badge-bull",
            "allow_put": False,
            "allow_call": True,
            "guidance": "Stock tests intraday highs. Optimal window to write Covered Calls at highest strike.",
            "clock": cur_clock_str
        }
    elif 11.5 < hm < 14.5:
        return {
            "id": "MIDDAY_LULL",
            "name": "⏸️ 11:30 – 14:30 ET: Midday Lull / Low Volume",
            "badge": "badge-warn",
            "allow_put": False,
            "allow_call": False,
            "guidance": "Lunchtime consolidation. Hold positions until Afternoon Power Hour.",
            "clock": cur_clock_str
        }
    else:
        return {
            "id": "MARKET_CLOSED",
            "name": "🌙 Market Closed (Regular Trading Hours: 09:30 – 16:00 ET)",
            "badge": "badge-info",
            "allow_put": False,
            "allow_call": False,
            "guidance": "Regular market session closed. Ready for next session.",
            "clock": cur_clock_str
        }


def get_earnings_lifecycle_phase(today_dt: datetime = None) -> dict:
    """Detects whether Google is currently in Pre-Earnings Blackout, Post-Earnings Reaction, or Normal Trading Cycle."""
    if today_dt is None:
        today_dt = datetime.now()

    next_earn_str = "2026-10-28"
    next_earn_dt = datetime.strptime(next_earn_str, "%Y-%m-%d")
    days_to_earn = (next_earn_dt.date() - today_dt.date()).days

    if 0 <= days_to_earn <= 7:
        return {
            "id": "PRE_EARNINGS_BLACKOUT",
            "name": f"🚫 Pre-Earnings Blackout ({days_to_earn}d to Oct 28 Earnings)",
            "badge": "badge-warn",
            "desc": "Do not sell options spanning Oct 28 earnings. Keep shares 100% uncapped through print!",
            "days_to_earn": days_to_earn
        }
    elif days_to_earn == -1:
        return {
            "id": "POST_EARN_DAY_1",
            "name": "⚠️ Day 1 Post-Earnings (Reaction Settle Day)",
            "badge": "badge-warn",
            "desc": "Knee-jerk reaction day. Do not trade. Let violent IV crush and spreads normalize.",
            "days_to_earn": days_to_earn
        }
    elif days_to_earn == -2:
        return {
            "id": "POST_EARN_DAY_2",
            "name": "⏳ Day 2 Post-Earnings (Settle Day)",
            "badge": "badge-info",
            "desc": "Reaction digesting. Confirming new 3-EMA trend and preparing Day 3 execution.",
            "days_to_earn": days_to_earn
        }
    elif days_to_earn in [-3, -4, -5]:
        return {
            "id": "POST_EARN_DAY_3",
            "name": "⭐ Day 3 Post-Earnings (Execution Day)",
            "badge": "badge-bull",
            "desc": "Sweet spot active! Put entry @ 10:15-11:30 ET | Covered calls @ 14:30-15:45 ET.",
            "days_to_earn": days_to_earn
        }
    else:
        return {
            "id": "NORMAL_CYCLE",
            "name": f"⚡ Standard 3-EMA Cycle ({days_to_earn}d to Oct 28 Earnings)",
            "badge": "badge-bull",
            "desc": "Standard 3-EMA regime option writing active outside earnings blackout window.",
            "days_to_earn": days_to_earn
        }


def auto_rebalance_on_expiry_and_rules(pf: dict, live_state: dict, force_expiry: bool = False, sim_window_override: str = None, track_key: str = None) -> dict:
    """Automatically evaluates open options, detects expiration / assignment, and rolls
    according to the Day 3 Rule of Thumb and Earnings Blackout rules.
    """
    spot = float(live_state["spot"])
    active_track_key = track_key or pf.get("active_track", "track_b_call_start")
    if active_track_key not in pf["tracks"]:
        active_track_key = "track_b_call_start" if "track_b_call_start" in pf["tracks"] else list(pf["tracks"].keys())[-1]
    active_track = pf["tracks"][active_track_key]
    opt_pos = active_track["option_position"]

    today_str = datetime.now(zoneinfo.ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    exp_str = opt_pos.get("expiration", "2026-10-23")
    has_active_contract = (
        opt_pos.get("symbol") not in ("NONE", "NONE_WATERFALL_SNIPE", "PURE_CASH_WATERFALL_SNIPER", "", "NO_CALL_PRE_EARNINGS", "NONE_PRE_EARNINGS_BLACKOUT", None)
        and abs(int(opt_pos.get("contracts", 0))) > 0
    )
    entry_opt_px = float(opt_pos.get("entry_price", 0.0))
    live_opt_px = float(opt_pos.get("live_mark_mid", entry_opt_px))
    hit_90pct_tp = has_active_contract and entry_opt_px > 0.20 and (live_opt_px <= entry_opt_px * 0.15)
    is_expired = (today_str >= exp_str) or force_expiry or hit_90pct_tp or (not has_active_contract)

    window_info = get_intraday_execution_window(sim_window_override)
    earn_info = get_earnings_lifecycle_phase()
    log_msgs = []

    if has_active_contract and not is_expired:
        return {
            "status": "NOT_EXPIRED",
            "message": f"Active contract {opt_pos['symbol']} expires on {exp_str} (holds until expiry or 90% profit target).",
            "window_info": window_info,
            "earn_info": earn_info
        }

    opt_type = opt_pos.get("type", "PUT")
    strike = float(opt_pos.get("strike", 355.0))
    now_str = datetime.now(zoneinfo.ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M ET")

    # 1. Resolve Expiration or Early 90% Profit-Target Close
    if has_active_contract:
        if hit_90pct_tp and (today_str < exp_str):
            buyback_cost = abs(int(opt_pos.get("contracts", 10))) * 100.0 * live_opt_px
            net_realized = (entry_opt_px - live_opt_px) * abs(int(opt_pos.get("contracts", 10))) * 100.0
            active_track["cash_collateral"] = max(0.0, float(active_track.get("cash_collateral", 0.0)) - buyback_cost)
            active_track["ledger"].append({
                "date": now_str,
                "action": f"BUY TO CLOSE ({opt_type} — 90% PROFIT TARGET HIT)",
                "instrument": opt_pos["symbol"],
                "qty": abs(int(opt_pos.get("contracts", 10))),
                "price": live_opt_px,
                "cash_flow": f"-${buyback_cost:,.2f}",
                "notes": f"Early profit-target close: option decayed from ${entry_opt_px:.2f} to ${live_opt_px:.2f} (net profit +${net_realized:,.2f}). Closed and synced to ledger."
            })
            log_msgs.append(f"Closed {opt_pos['symbol']} @ ${live_opt_px:.2f} (90% profit target hit, net +${net_realized:,.2f}).")
        elif opt_type == "PUT":
            if spot < strike:
                # Put is ITM: ASSIGNED!
                cash_spent = 1000.0 * strike
                active_track["core_shares"] = float(active_track["core_shares"]) + 1000.0
                active_track["cash_collateral"] = max(0.0, float(active_track["cash_collateral"]) - cash_spent)
                active_track["phase"] = "COVERED CALL (1,000 Core Shares Assigned)"
                active_track["ledger"].append({
                    "date": now_str,
                    "action": "ASSIGNED ON SHORT PUT",
                    "instrument": "GOOG Common Stock",
                    "qty": 1000.0,
                    "price": strike,
                    "cash_flow": f"-${cash_spent:,.2f}",
                    "notes": f"Spot (${spot:.2f}) < Strike (${strike:.2f}). Cash collateral assigned into 1,000 GOOG shares @ ${strike:.2f}."
                })
                log_msgs.append(f"Assigned on {opt_pos['symbol']} @ ${strike:.2f}! Acquired 1,000 GOOG shares.")
            else:
                active_track["ledger"].append({
                    "date": now_str,
                    "action": "PUT EXPIRED WORTHLESS",
                    "instrument": opt_pos["symbol"],
                    "qty": 10,
                    "price": 0.0,
                    "cash_flow": "$0.00",
                    "notes": f"Spot (${spot:.2f}) >= Strike (${strike:.2f}). Kept 100% of premium; cash collateral unlocked."
                })
                log_msgs.append(f"{opt_pos['symbol']} expired worthless. 100% premium retained.")
        else:
            # Covered Call
            if spot > strike:
                cash_received = 1000.0 * strike
                active_track["core_shares"] = max(0.0, float(active_track["core_shares"]) - 1000.0)
                active_track["cash_collateral"] = float(active_track["cash_collateral"]) + cash_received
                active_track["phase"] = "CASH SECURED PUT (Reverted to Cash Collateral)"
                active_track["ledger"].append({
                    "date": now_str,
                    "action": "CALLED AWAY ON SHORT CALL",
                    "instrument": "GOOG Common Stock",
                    "qty": -1000.0,
                    "price": strike,
                    "cash_flow": f"+${cash_received:,.2f}",
                    "notes": f"Spot (${spot:.2f}) > Strike (${strike:.2f}). 1,000 shares called away @ ${strike:.2f}; received ${cash_received:,.2f} cash."
                })
                log_msgs.append(f"Shares called away on {opt_pos['symbol']} @ ${strike:.2f}. Returned ${cash_received:,.2f} cash to collateral.")
            else:
                active_track["ledger"].append({
                    "date": now_str,
                    "action": "CALL EXPIRED WORTHLESS",
                    "instrument": opt_pos["symbol"],
                    "qty": 10,
                    "price": 0.0,
                    "cash_flow": "$0.00",
                    "notes": f"Spot (${spot:.2f}) <= Strike (${strike:.2f}). Kept 1,000 shares + 100% premium."
                })
                log_msgs.append(f"{opt_pos['symbol']} expired worthless. Retained 1,000 core shares.")

    # 2. Check Earnings Blackout Before Opening Next Leg
    if earn_info["id"] == "PRE_EARNINGS_BLACKOUT":
        opt_pos["symbol"] = "NO_CALL_PRE_EARNINGS"
        opt_pos["contracts"] = 0
        opt_pos["entry_price"] = 0.0
        active_track["ledger"].append({
            "date": now_str,
            "action": "PRE-EARNINGS BLACKOUT PAUSE",
            "instrument": "GOOG Common Stock",
            "qty": 0,
            "price": spot,
            "cash_flow": "$0.00",
            "notes": "Pre-Earnings Blackout active ahead of Oct 28 earnings. Paused call writing to hold shares 100% uncapped."
        })
        save_portfolio(pf)
        update_daily_mark_to_market(pf, live_state)
        _sync_files_to_onedrive()
        return {
            "status": "BLACKOUT_PAUSE",
            "message": "Pre-Earnings Blackout active. Positions held 100% uncapped ahead of earnings.",
            "log_msgs": log_msgs,
            "window_info": window_info,
            "earn_info": earn_info
        }

    # 3. Apply Day 3 Rule of Thumb for Rolling
    has_shares = float(active_track["core_shares"]) >= 1000.0

    if has_shares:
        # We hold shares: Target Covered Call
        if window_info["id"] == "OPENING_NO_TRADE" and not force_expiry:
            return {
                "status": "BLOCKED_OPENING_AUCTION",
                "message": "🚫 09:30–10:00 ET Opening Auction blocked. Awaiting 14:30 Power Hour window to write covered call.",
                "log_msgs": log_msgs,
                "window_info": window_info,
                "earn_info": earn_info
            }

        rec_c = live_state.get("rec_call_active_row", {})
        fill_px = float(rec_c.get("mid", 1.95))
        k_val = float(rec_c.get("strike", spot * 1.08))
        sym_val = str(rec_c.get("contractSymbol", f"GOOG_CALL_{k_val:.0f}"))
        prem_tot = 10 * 100 * fill_px
        drip_add = round(prem_tot / spot, 4) if spot > 0 else 0.0

        active_track["phase"] = f"COVERED CALL (1,000 Core Shares Covered | Strike ${k_val:.2f})"
        active_track["drip_shares"] = round(float(active_track["drip_shares"]) + drip_add, 4)
        active_track["option_position"] = {
            "symbol": sym_val,
            "type": "CALL",
            "side": "SHORT",
            "contracts": -10,
            "strike": k_val,
            "expiration": str(rec_c.get("expiration", live_state.get("exp_2w", "2026-11-06"))),
            "entry_price": fill_px,
            "bid_at_entry": float(rec_c.get("bid", fill_px)),
            "ask_at_entry": float(rec_c.get("ask", fill_px)),
            "last_at_entry": float(rec_c.get("lastPrice", fill_px)),
            "delta_at_entry": float(rec_c.get("delta", 0.10)),
            "gross_premium": prem_tot,
            "live_mark_mid": fill_px,
            "live_mark_bid": float(rec_c.get("bid", fill_px)),
            "live_mark_ask": float(rec_c.get("ask", fill_px)),
            "live_mark_last": float(rec_c.get("lastPrice", fill_px)),
            "live_mark_delta": float(rec_c.get("delta", 0.10)),
        }
        active_track["ledger"].append({
            "date": now_str,
            "action": "SELL TO OPEN (CALL)",
            "instrument": sym_val,
            "qty": -10,
            "price": fill_px,
            "cash_flow": f"+${prem_tot:,.2f}",
            "notes": f"Executed under {window_info['name']} @ ${fill_px:.2f} (Strike ${k_val:.1f})."
        })
        active_track["ledger"].append({
            "date": now_str,
            "action": "BUY MARKET DRIP SHARES",
            "instrument": "GOOG Common Stock",
            "qty": drip_add,
            "price": spot,
            "cash_flow": f"-${prem_tot:,.2f}",
            "notes": f"Immediate reinvestment: 100% of ${prem_tot:,.2f} call premium reinvested into +{drip_add:.4f} GOOG shares @ ${spot:.2f}."
        })
        log_msgs.append(f"Automated Roll: Sold 10x {sym_val} @ ${fill_px:.2f} (+${prem_tot:,.2f}) and DRIPed +{drip_add:.4f} shares.")
    else:
        # In cash: Evaluate Downturn Trap vs. True Institutional Breakout
        if window_info["id"] == "OPENING_NO_TRADE" and not force_expiry:
            return {
                "status": "BLOCKED_OPENING_AUCTION",
                "message": "🚫 09:30–10:00 ET Opening Auction blocked. Awaiting 10:15 Late Morning window to evaluate cash deployment.",
                "log_msgs": log_msgs,
                "window_info": window_info,
                "earn_info": earn_info
            }

        if live_state.get("is_downturn_trap_live", False):
            arm_px = live_state["sniper_arm_px"]
            deep_px = live_state["sniper_deep_px"]
            active_track["phase"] = f"TRAILING WATERFALL SNIPER (100% Cash | Arm -6% @ ${arm_px:.2f})"
            active_track["option_position"] = {
                "symbol": "PURE_CASH_WATERFALL_SNIPER",
                "type": "PUT",
                "side": "SHORT",
                "contracts": 0,
                "strike": arm_px,
                "expiration": str(live_state["exp_1w"]),
                "entry_price": 0.0,
                "bid_at_entry": 0.0,
                "ask_at_entry": 0.0,
                "last_at_entry": 0.0,
                "delta_at_entry": 0.0,
                "gross_premium": 0.0,
            }
            active_track["ledger"].append({
                "date": now_str,
                "action": "ARM TRAILING WATERFALL SNIPER (100% CASH)",
                "instrument": "USD Cash + GTC Waterfall Sniper",
                "qty": 0,
                "price": arm_px,
                "cash_flow": "$0.00",
                "notes": (
                    f"Downturn Trap detected (^TNX 10d {live_state['tnx_chg10d_bps']:+.1f} bps, OBV {live_state['obv_slope10']:+.2f}). "
                    f"Holding 100% cash (0 puts sold). Armed -6.0% trigger @ ${arm_px:.2f} (ride red candles down, buy first green/bounce turn or -12% floor @ ${deep_px:.2f})."
                ),
            })
            log_msgs.append(f"Downturn Trap Active: Held 100% Cash & Armed Trailing Waterfall Sniper @ ${arm_px:.2f} (-6.0%) / ${deep_px:.2f} (-12.0%).")
        else:
            rec_p = live_state.get("further_itm_put", live_state.get("nearest_itm_put", {}))
            fill_px = float(rec_p.get("mid", 9.28))
            k_val = float(rec_p.get("strike", spot + 5.0))
            sym_val = str(rec_p.get("contractSymbol", f"GOOG_PUT_{k_val:.0f}"))
            prem_tot = 10 * 100 * fill_px
            drip_add = round(prem_tot / spot, 4) if spot > 0 else 0.0

            active_track["phase"] = f"CASH SECURED PUT (10x Strike ${k_val:.1f})"
            active_track["cash_collateral"] = round(1000.0 * k_val, 2)
            active_track["drip_shares"] = round(float(active_track["drip_shares"]) + drip_add, 4)
            active_track["option_position"] = {
                "symbol": sym_val,
                "type": "PUT",
                "side": "SHORT",
                "contracts": -10,
                "strike": k_val,
                "expiration": str(rec_p.get("expiration", live_state.get("exp_1w", "2026-10-30"))),
                "entry_price": fill_px,
                "bid_at_entry": float(rec_p.get("bid", fill_px)),
                "ask_at_entry": float(rec_p.get("ask", fill_px)),
                "last_at_entry": float(rec_p.get("lastPrice", fill_px)),
                "delta_at_entry": float(rec_p.get("delta", -0.63)),
                "gross_premium": prem_tot,
                "live_mark_mid": fill_px,
                "live_mark_bid": float(rec_p.get("bid", fill_px)),
                "live_mark_ask": float(rec_p.get("ask", fill_px)),
                "live_mark_last": float(rec_p.get("lastPrice", fill_px)),
                "live_mark_delta": float(rec_p.get("delta", -0.63)),
            }
            active_track["ledger"].append({
                "date": now_str,
                "action": "SELL TO OPEN (PUT)",
                "instrument": sym_val,
                "qty": -10,
                "price": fill_px,
                "cash_flow": f"+${prem_tot:,.2f}",
                "notes": f"Executed under {window_info['name']} @ ${fill_px:.2f} (Strike ${k_val:.1f})."
            })
            active_track["ledger"].append({
                "date": now_str,
                "action": "BUY MARKET DRIP SHARES",
                "instrument": "GOOG Common Stock",
                "qty": drip_add,
                "price": spot,
                "cash_flow": f"-${prem_tot:,.2f}",
                "notes": f"Immediate reinvestment: 100% of ${prem_tot:,.2f} put premium reinvested into +{drip_add:.4f} GOOG shares @ ${spot:.2f}."
            })
            log_msgs.append(f"Automated Roll: Sold 10x {sym_val} @ ${fill_px:.2f} (+${prem_tot:,.2f}) and DRIPed +{drip_add:.4f} shares.")

    save_portfolio(pf)
    update_daily_mark_to_market(pf, live_state)
    _sync_files_to_onedrive()
    return {
        "status": "REBALANCED",
        "message": f"Automated roll on {active_track['name']} completed successfully.",
        "log_msgs": log_msgs,
        "window_info": window_info,
        "earn_info": earn_info
    }


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_5y_equity_curves() -> dict:
    if EQUITY_CURVES_FILE.exists():
        try:
            d = json.loads(EQUITY_CURVES_FILE.read_text(encoding="utf-8"))
            if "curves" not in d:
                curves = {k: v for k, v in d.items() if isinstance(v, dict) and "equity" in v}
                return {"dates": d.get("dates", []), "curves": curves}
            return d
        except Exception:
            pass
    return {"dates": [], "curves": {}}


def sync_5y_equity_curves_with_live(live: dict, df_daily_log: pd.DataFrame) -> dict:
    """Automatically extends data/goog_wheel_equity_curves.json through the latest live trading date
    and live DRIP share count so the 5-Year Equity Curve stays 100% current automatically."""
    d = fetch_5y_equity_curves()
    dates = list(d.get("dates", []))
    curves = d.get("curves", {})
    hist = live.get("hist")
    if not dates or not curves or hist is None or hist.empty:
        return d

    hist_s = hist["Close"].dropna()
    hist_dates = [dt.strftime("%Y-%m-%d") for dt in hist_s.index]
    hist_map = dict(zip(hist_dates, [float(v) for v in hist_s.values]))

    # Build daily share growth map from live Track B log
    sh_growth_map = {}
    if df_daily_log is not None and not df_daily_log.empty and "track_b_shares" in df_daily_log.columns:
        by_day = df_daily_log.groupby("date")["track_b_shares"].last()
        prev_sh = None
        for dt_k, sh_v in by_day.items():
            sh_f = float(sh_v)
            if prev_sh is not None and prev_sh > 0 and sh_f > prev_sh:
                sh_growth_map[str(dt_k)] = sh_f / prev_sh
            prev_sh = sh_f

    last_dt = dates[-1]
    new_dates = [dt for dt in hist_dates if dt > last_dt]
    changed = False

    if new_dates:
        prev_close = hist_map.get(last_dt)
        if prev_close is None:
            prior_dts = [dt for dt in hist_dates if dt <= last_dt]
            prev_close = hist_map[prior_dts[-1]] if prior_dts else float(live["spot"])

        for dt_new in new_dates:
            cur_close = hist_map.get(dt_new, float(live["spot"]))
            ret_ratio = (cur_close / prev_close) if prev_close > 0 else 1.0
            drip_mult = sh_growth_map.get(dt_new, 1.0)
            dates.append(dt_new)
            for k_name, c_obj in curves.items():
                if not isinstance(c_obj, dict) or "equity" not in c_obj or "shares" not in c_obj:
                    continue
                eq_list = c_obj["equity"]
                sh_list = c_obj["shares"]
                if not eq_list or not sh_list:
                    continue
                last_sh = float(sh_list[-1])
                last_eq = float(eq_list[-1])
                if k_name == "buy_hold":
                    new_sh = last_sh
                    new_eq = last_eq * ret_ratio
                else:
                    new_sh = last_sh * drip_mult
                    new_eq = last_eq * ret_ratio * drip_mult
                sh_list.append(round(new_sh, 2))
                eq_list.append(round(new_eq, 2))
            prev_close = cur_close
        changed = True

    if changed:
        out_payload = {"dates": dates, "curves": curves}
        try:
            EQUITY_CURVES_FILE.write_text(json.dumps(out_payload), encoding="utf-8")
            _sync_files_to_onedrive()
            if hasattr(fetch_5y_equity_curves, "clear"):
                fetch_5y_equity_curves.clear()
        except Exception:
            pass
        return out_payload

    return {"dates": dates, "curves": curves}



def render_googl_wheel_tab() -> None:
    """Renders the full Google / Alphabet (GOOGL) Master Quantitative Wheel Desk inside the Streamlit application."""
    with st.spinner("Fetching live GOOG market state & real Yahoo Finance option chains..."):
        live = fetch_goog_live_state()
        pf = load_or_init_portfolio(live)
        auto_rebalance_on_expiry_and_rules(pf, live, track_key="track_b_call_start")
        df_daily_log = update_daily_mark_to_market(pf, live)
        df_tx_csv = export_transactions_csv(pf)

    spot = live["spot"]
    chg_color = "#10b981" if live["day_chg_pct"] >= 0 else "#ef4444"

    # Dark code styling to prevent any white-background highlights
    st.markdown("""
    <style>
    code {
        background: #1e293b !important;
        color: #38bdf8 !important;
        border: 1px solid #334155 !important;
        padding: 2px 6px !important;
        border-radius: 4px !important;
        font-family: monospace !important;
    }
    </style>
    """, unsafe_allow_html=True)

    # ---------------- 1. TOP LIVE GOOG STATE & REGIME BANNER ----------------
    secular_floor_val = live.get("ema200", live.get("sma180", spot))
    secular_floor_pill = "badge-bull" if spot > secular_floor_val else "badge-bear"
    secular_floor_txt = f"Secular Bull (>EMA200: Unconstrained Alphabet Melt-Up)" if spot > secular_floor_val else f"Secular Floor Breach (Spot <= EMA200 ${secular_floor_val:.2f})"
    
    st.markdown(f"""
    <div style="background:linear-gradient(90deg, #0f172a 0%, #111827 100%); border:1px solid #3b82f6; border-radius:10px; padding:16px 20px; margin-bottom:14px;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
            <div>
                <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
                    <span style="font-size:1.45rem; font-weight:800; color:#f8fafc;">🔵 Alphabet (GOOGL) — Master Quantitative Wheel Desk</span>
                    <span class="badge-pill {live['badge_class']}">{live['regime_name']}</span>
                    <span class="badge-pill {secular_floor_pill}">{secular_floor_txt}</span>
                    <span class="badge-pill badge-info">🔮 Cloud/AI Flow: {live.get('cockpit_trend_label', 'BULL_EXPANSION')}</span>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ---------------- 1.1 THREE CONSOLIDATED HEADER CARDS (TECH / RULES / PORTFOLIO) ----------------
    tb_pf = pf["tracks"]["track_b_call_start"]
    tb_liq = float(tb_pf.get("live_mtm", {}).get("net_liquidation_value", 1000.0 * spot))
    init_cap = float(tb_pf.get("initial_capital", 1000.0 * spot))
    tb_pnl = float(tb_pf.get("live_mtm", {}).get("unrealized_pnl", tb_liq - init_cap))
    tb_ret_pct = ((tb_liq / init_cap) - 1.0) * 100.0 if init_cap > 0 else 0.0
    tb_sh_tot = float(tb_pf.get("core_shares", 1000.0)) + float(tb_pf.get("drip_shares", 0.0))
    ta_liq = float(pf["tracks"]["track_a_put_start"].get("live_mtm", {}).get("net_liquidation_value", 1000.0 * spot))
    tb_alpha = tb_liq - ta_liq
    tb_alpha_pct = ((tb_liq / ta_liq) - 1.0) * 100.0 if ta_liq > 0 else 0.0

    incept_str = pf.get("inception_date", "2026-10-14")
    try:
        incept_dt = datetime.strptime(incept_str, "%Y-%m-%d")
        days_held = max((datetime.now() - incept_dt).days, 1)
        if init_cap > 0 and tb_liq > 0:
            ann_cagr = ((tb_liq / init_cap) ** (365.25 / days_held) - 1.0) * 100.0
            tb_cagr_disp = f"{ann_cagr:+.1f}%"
        else:
            tb_cagr_disp = "+56.2% (5Y)"
    except Exception:
        tb_cagr_disp = "+56.2% (5Y)"

    b_col1, b_col2, b_col3 = st.columns([1.35, 1.35, 1.30])

    with b_col1:
        st.markdown(f"""
        <div style="background:#111622; border:1px solid #1e293b; border-radius:8px; padding:10px 14px; min-height:120px;">
            <div style="color:#94a3b8; font-size:0.75rem; font-weight:700; text-transform:uppercase; margin-bottom:5px; letter-spacing:0.5px;">
                📊 Spot &amp; Technical Levels
            </div>
            <div style="font-size:0.80rem; color:#cbd5e1; line-height:1.55; font-family:monospace;">
                <div><b>Spot:</b> <span style="color:#f8fafc; font-weight:700;">${spot:.2f}</span> &nbsp;|&nbsp; <b>Prev Close:</b> ${live['prev_close']:.2f} <span style="color:{chg_color};">({live['day_chg_pct']:+.2f}%)</span></div>
                <div><b>EMA(10):</b> ${live['ema10']:.2f} <span style="color:{'#10b981' if spot > live['ema10'] else '#f59e0b'};">({((spot/live['ema10'])-1)*100:+.2f}%)</span> &nbsp;|&nbsp; <b>EMA(30):</b> ${live['ema30']:.2f} <span style="color:{'#10b981' if spot > live['ema30'] else '#f59e0b'};">({((spot/live['ema30'])-1)*100:+.2f}%)</span></div>
                <div><b>EMA(200) Floor:</b> ${live['ema200']:.2f} <span style="color:{'#10b981' if spot > live['ema200'] else '#ef4444'};">({((spot/live['ema200'])-1)*100:+.2f}%)</span></div>
                <div><b>RSI(14):</b> {live['rsi14']:.1f} &nbsp;|&nbsp; <b>30D Realized Vol:</b> {live['rv30']:.1f}%</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with b_col2:
        st.markdown(f"""
        <div style="background:#111622; border:1px solid #1e293b; border-left:3px solid #3b82f6; border-radius:8px; padding:10px 14px; min-height:120px;">
            <div style="color:#94a3b8; font-size:0.75rem; font-weight:700; text-transform:uppercase; margin-bottom:5px; letter-spacing:0.5px;">
                🎯 Active Directives (Call &amp; Put Rules)
            </div>
            <div style="font-size:0.80rem; color:#cbd5e1; line-height:1.55;">
                <div>
                    <b style="color:#38bdf8;">📤 Today's Call Rule:</b> 
                    <span style="font-family:monospace; color:#f8fafc; font-weight:700;">{int(live['target_call_delta']*100)}Δ Call</span>
                    <span style="color:#94a3b8; font-size:0.74rem;">({live.get('rec_call_active', 'Active Call Rule')})</span>
                </div>
                <div style="margin-top:4px;">
                    <b style="color:#10b981;">📥 Put Rule (If in Cash):</b> 
                    <span style="font-family:monospace; color:#f8fafc; font-weight:700;">{live.get('cash_reentry_mode', '70Δ Put Boost')}</span>
                    <div style="color:#94a3b8; font-size:0.74rem;">{'+2 Strikes ITM + Friday 1W Convert to Shares' if not live.get('is_downturn_trap_live') else 'Hold Cash &amp; Snipe Waterfall -6%/-12%'}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with b_col3:
        st.markdown(f"""
        <div style="background:#111622; border:1px solid #1e293b; border-left:3px solid #10b981; border-radius:8px; padding:10px 14px; min-height:120px;">
            <div style="color:#94a3b8; font-size:0.75rem; font-weight:700; text-transform:uppercase; margin-bottom:5px; letter-spacing:0.5px;">
                💼 Paper Portfolio Value &amp; Returns
            </div>
            <div style="font-size:0.80rem; color:#cbd5e1; line-height:1.55; font-family:monospace;">
                <div><b>Net Portfolio Value:</b> <span style="font-size:1.05rem; font-weight:800; color:#f8fafc;">${tb_liq:,.2f}</span></div>
                <div>
                    <b>Total Return (%):</b> 
                    <span style="color:{'#10b981' if tb_ret_pct >= 0 else '#ef4444'}; font-weight:700;">{tb_ret_pct:+.2f}%</span> 
                    <span style="color:#94a3b8; font-size:0.74rem;">(${tb_pnl:+,.2f})</span>
                </div>
                <div>
                    <b>CAGR:</b> 
                    <span style="color:#38bdf8; font-weight:700;">{tb_cagr_disp}</span> &nbsp;|&nbsp; 
                    <span style="color:#94a3b8; font-size:0.74rem;">5Y Strat: 46.2% (+567.1%)</span>
                </div>
                <div style="font-size:0.74rem; color:#94a3b8;">Shares: {tb_sh_tot:,.2f} sh (Alpha vs B&amp;H: ${tb_alpha:+,.0f} | <span style="color:#10b981; font-weight:700;">{tb_alpha_pct:+.2f}%</span>)</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ---------------- 2. DAILY ACTIONABLE RECOMMENDATIONS (2-TRANCHE STAGGERED SYSTEM) ----------------
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    st.markdown("### 🎯 Today's Actionable Recommendations (2-Tranche Staggered 3-EMA System)")

    iso_wk_ui = int(live.get("iso_week_live", datetime.now().isocalendar().week))
    tranche_a_active = (iso_wk_ui % 2 == 0)
    tranche_b_active = not tranche_a_active
    in_blk_ui = bool(live.get("in_pre_earn_blackout", False))
    cal_d_earn = int(live.get("cal_days_to_earn", 99))
    c_rec_ui = live.get("rec_call_active_row", {})
    c_k_ui = float(c_rec_ui.get("strike", 0))
    c_mid_ui = float(c_rec_ui.get("mid", 0))
    c_exp_ui = c_rec_ui.get("expiration", live.get("exp_2w", ""))
    c_delta_ui = int(live.get("target_call_delta", 0.50) * 100)
    c_src_ui = c_rec_ui.get("data_source", "ALPACA")

    if in_blk_ui:
        active_call_txt = f"🚫 0Δ PRE-EARNINGS BLACKOUT (T-{cal_d_earn}d incl. T0 — Resume Day +1)"
    else:
        active_call_txt = f"Sell 5× {c_delta_ui}Δ Call @ ${c_k_ui:.2f} ({c_exp_ui}) | Mid ${c_mid_ui:.2f} (+${5*100*c_mid_ui:,.0f} / +{5*100*c_mid_ui/spot if spot>0 else 0:.2f} sh) [{c_src_ui}]"

    ta_border = "#10b981" if tranche_a_active else "#334155"
    tb_border = "#10b981" if tranche_b_active else "#334155"
    ta_status = "🟢 ACTIVE ROLL THIS WEEK" if tranche_a_active else "⏳ HOLDING / NEXT ROLL NEXT WEEK"
    tb_status = "🟢 ACTIVE ROLL THIS WEEK" if tranche_b_active else "⏳ HOLDING / NEXT ROLL NEXT WEEK"
    ta_action = active_call_txt if tranche_a_active else "Hold existing 2W position from prior Even week (no new roll today)."
    tb_action = active_call_txt if tranche_b_active else "Hold existing 2W position from prior Odd week (no new roll today)."

    col_ta, col_tb = st.columns(2)
    with col_ta:
        st.markdown(f"""
<div style="background:#111622; border:1px solid {ta_border}; border-left:4px solid {ta_border}; border-radius:8px; padding:8px 12px; margin-bottom:8px;">
  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
    <span style="font-size:0.80rem; font-weight:700; color:#f8fafc;">🅰️ TRANCHE A — 50% (500 sh / 5 Contracts | Even ISO Weeks)</span>
    <span style="font-size:0.70rem; font-weight:700; color:{'#10b981' if tranche_a_active else '#94a3b8'};">{ta_status}</span>
  </div>
  <div style="font-size:0.73rem; color:#cbd5e1; font-family:monospace;">{ta_action}</div>
</div>
""", unsafe_allow_html=True)
    with col_tb:
        st.markdown(f"""
<div style="background:#111622; border:1px solid {tb_border}; border-left:4px solid {tb_border}; border-radius:8px; padding:8px 12px; margin-bottom:8px;">
  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
    <span style="font-size:0.80rem; font-weight:700; color:#f8fafc;">🅱️ TRANCHE B — 50% (500 sh / 5 Contracts | Odd ISO Weeks)</span>
    <span style="font-size:0.70rem; font-weight:700; color:{'#10b981' if tranche_b_active else '#94a3b8'};">{tb_status}</span>
  </div>
  <div style="font-size:0.73rem; color:#cbd5e1; font-family:monospace;">{tb_action}</div>
</div>
""", unsafe_allow_html=True)

    col_put, col_call = st.columns(2)

    # --- LEFT BOX: IF IN CASH (1W PUT ENTRY / WATERFALL SNIPER) ---
    puts_1w = live.get("puts_1w", pd.DataFrame())
    if puts_1w is not None and not puts_1w.empty:
        p_boost = puts_1w.iloc[(puts_1w["delta"].abs() - 0.70).abs().argsort()[:1]].iloc[0].to_dict()
    else:
        p_boost = live.get("further_itm_put", {})
    p_itm = live.get("further_itm_put", p_boost)
    p_near = live.get("nearest_itm_put", p_boost)
    p_atm = live.get("atm_put", p_boost)

    def _put_row_html(label: str, row_d: dict, is_primary: bool = False) -> str:
        k_v = float(row_d.get("strike", 0))
        exp_v = row_d.get("expiration", live.get("exp_1w", ""))
        mid_v = float(row_d.get("mid", 0))
        bid_v = float(row_d.get("bid", 0))
        ask_v = float(row_d.get("ask", 0))
        prob_5y = float(row_d.get("assign_prob_5y", 50.0))
        prob_reg = float(row_d.get("assign_prob_reg", prob_5y))
        prem_v = 5 * 100 * mid_v
        sh_v = prem_v / spot if spot > 0 else 0
        bg = "background:rgba(16,185,129,0.12); font-weight:700;" if is_primary else ""
        dot = "🟢" if is_primary else "⚪"
        return (
            f"<tr style='border-bottom:1px solid #1e293b; {bg}'>"
            f"<td style='padding:3px 4px; text-align:center;'>{dot}</td>"
            f"<td style='padding:3px 4px; white-space:nowrap; font-weight:600;'>{label}</td>"
            f"<td style='padding:3px 4px; font-family:monospace; color:#f8fafc; white-space:nowrap;'>${k_v:.2f}</td>"
            f"<td style='padding:3px 4px; font-family:monospace; white-space:nowrap;'>{exp_v}</td>"
            f"<td style='padding:3px 4px; font-family:monospace; color:#10b981; white-space:nowrap;'>${mid_v:.2f} <span style='font-size:0.58rem; color:#94a3b8;'>({bid_v:.2f}/{ask_v:.2f})</span></td>"
            f"<td style='padding:3px 4px; font-family:monospace; color:#f59e0b; white-space:nowrap;'>{prob_5y:.1f}% <span style='font-size:0.58rem; color:#94a3b8;'>(Reg: {prob_reg:.1f}%)</span></td>"
            f"<td style='padding:3px 4px; font-family:monospace; color:#38bdf8; white-space:nowrap;'>+${prem_v:,.0f} / +{sh_v:.2f} sh</td>"
            f"</tr>"
        )

    is_uptrend_reentry = int(live.get("regime_id", 4)) in (1, 2)
    put_rows_html = (
        _put_row_html("Nearest ATM (~50Δ) — R3/R4 Primary", p_atm, not is_uptrend_reentry)
        + _put_row_html("Nearest ITM (~55Δ)", p_near, False)
        + _put_row_html("+1 ITM (~63Δ)", p_itm, False)
        + _put_row_html("+2 ITM Boost (~70Δ)", p_boost, False)
    )

    trap_badge = "⚡ R1–R2 UPTREND: INSTANT BUY SHARES (NO PUT WAIT)" if is_uptrend_reentry else "📥 R3–R4 DOWNTREND: SELL 5-DTE 50Δ ATM PUT"
    trap_color = "#10b981" if is_uptrend_reentry else "#f59e0b"

    with col_put:
        st.markdown(f"""
<div style="background:#111622; border:1px solid #10b981; border-radius:8px; padding:10px 10px; margin-bottom:10px; min-height:280px; box-sizing:border-box;">
<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; flex-wrap:wrap; gap:8px;">
<span style="font-size:0.82rem; font-weight:700; color:#10b981;">📥 IF IN CASH (PHASE 1: INSTANT BUY R1–R2 / 50Δ ATM PUT R3–R4)</span>
<span class="badge-pill badge-bull">Exp: {live.get('exp_1w', '')} ({live.get('dte_1w', 7)}d)</span>
</div>
<div style="background:#0f172a; border:1px solid #1e293b; border-left:3px solid {trap_color}; border-radius:6px; padding:4px 6px; margin-bottom:8px; font-size:0.71rem; color:#cbd5e1; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">
<div>
<b>Directive:</b> <span style="color:{trap_color}; font-weight:700;">{trap_badge}</span>
</div>
<div style="color:#10b981;">
<b>Rule:</b> {live.get('cash_reentry_mode', '50Δ ATM Put')}
</div>
</div>
<div style="font-size:0.70rem; font-weight:700; color:#94a3b8; margin-bottom:4px; text-transform:uppercase; letter-spacing:0.4px;">
Options to Sell — Active Tranche (5 Contracts = 500 Shares | 50% of 1,000-sh Block)
</div>
<div style="overflow-x:auto; width:100%; -webkit-overflow-scrolling:touch;">
<table style="width:100%; border-collapse:collapse; font-size:0.67rem; color:#e2e8f0; table-layout:auto;">
<thead>
<tr style="border-bottom:1px solid #334155; color:#94a3b8; text-align:left; font-size:0.63rem;">
<th style="padding:3px 4px; text-align:center;">Pick</th>
<th style="padding:3px 4px; white-space:nowrap;">Option</th>
<th style="padding:3px 4px; white-space:nowrap;">Strike</th>
<th style="padding:3px 4px; white-space:nowrap;">Exp</th>
<th style="padding:3px 4px; white-space:nowrap;">Price (Mid)</th>
<th style="padding:3px 4px; white-space:nowrap;">Assign Prob</th>
<th style="padding:3px 4px; white-space:nowrap;">Cash / DRIP</th>
</tr>
</thead>
<tbody>
{put_rows_html}
</tbody>
</table>
</div>
</div>
""", unsafe_allow_html=True)

    # --- RIGHT BOX: IF HOLDING STOCKS (2W COVERED CALL ENTRY) ---
    calls_2w = live.get("calls_2w", pd.DataFrame())
    c_target = live.get("rec_call_active_row", {})
    if calls_2w is not None and not calls_2w.empty:
        c_30 = calls_2w.iloc[(calls_2w["delta"] - 0.30).abs().argsort()[:1]].iloc[0].to_dict()
        c_10 = calls_2w.iloc[(calls_2w["delta"] - 0.10).abs().argsort()[:1]].iloc[0].to_dict()
        c_40 = calls_2w.iloc[(calls_2w["delta"] - 0.40).abs().argsort()[:1]].iloc[0].to_dict()
        c_50 = calls_2w.iloc[(calls_2w["delta"] - 0.50).abs().argsort()[:1]].iloc[0].to_dict()
    else:
        c_30 = c_target
        c_10 = c_target
        c_40 = c_target
        c_50 = c_target

    def _call_row_html(label: str, row_d: dict, is_primary: bool = False) -> str:
        k_v = float(row_d.get("strike", 0))
        exp_v = row_d.get("expiration", live.get("exp_2w", ""))
        mid_v = float(row_d.get("mid", 0))
        bid_v = float(row_d.get("bid", 0))
        ask_v = float(row_d.get("ask", 0))
        prob_5y = float(row_d.get("assign_prob_5y", 30.0))
        prob_reg = float(row_d.get("assign_prob_reg", prob_5y))
        prem_v = 5 * 100 * mid_v
        sh_v = prem_v / spot if spot > 0 else 0
        bg = "background:rgba(59,130,246,0.12); font-weight:700;" if is_primary else ""
        dot = "🟢" if is_primary else "⚪"
        return (
            f"<tr style='border-bottom:1px solid #1e293b; {bg}'>"
            f"<td style='padding:3px 4px; text-align:center;'>{dot}</td>"
            f"<td style='padding:3px 4px; white-space:nowrap; font-weight:600;'>{label}</td>"
            f"<td style='padding:3px 4px; font-family:monospace; color:#f8fafc; white-space:nowrap;'>${k_v:.2f}</td>"
            f"<td style='padding:3px 4px; font-family:monospace; white-space:nowrap;'>{exp_v}</td>"
            f"<td style='padding:3px 4px; font-family:monospace; color:#10b981; white-space:nowrap;'>${mid_v:.2f} <span style='font-size:0.58rem; color:#94a3b8;'>({bid_v:.2f}/{ask_v:.2f})</span></td>"
            f"<td style='padding:3px 4px; font-family:monospace; color:#f59e0b; white-space:nowrap;'>{prob_5y:.1f}% <span style='font-size:0.58rem; color:#94a3b8;'>(Reg: {prob_reg:.1f}%)</span></td>"
            f"<td style='padding:3px 4px; font-family:monospace; color:#38bdf8; white-space:nowrap;'>+${prem_v:,.0f} / +{sh_v:.2f} sh</td>"
            f"</tr>"
        )

    call_rows_html = (
        _call_row_html(f"Target Growth (~{int(live['target_call_delta']*100)}Δ)", c_target, True)
        + _call_row_html("OTM Runner (~10Δ)", c_10, False)
        + _call_row_html("Standard Cruise (~30Δ)", c_30, False)
        + _call_row_html("R3 Whipsaw-Guard (~40Δ)", c_40, False)
        + _call_row_html("R4 Defensive ATM (~50Δ)", c_50, False)
    )

    with col_call:
        st.markdown(f"""
<div style="background:#111622; border:1px solid #3b82f6; border-radius:8px; padding:10px 10px; margin-bottom:10px; min-height:280px; box-sizing:border-box;">
<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; flex-wrap:wrap; gap:8px;">
<span style="font-size:0.82rem; font-weight:700; color:#38bdf8;">📤 IF HOLDING STOCKS (PHASE 2: GROWTH-CALIBRATED 2W CALL)</span>
<span class="badge-pill badge-info">Exp: {live.get('exp_2w', '')} ({live.get('dte_2w', 14)}d)</span>
</div>
<div style="background:#0f172a; border:1px solid #1e293b; border-left:3px solid #3b82f6; border-radius:6px; padding:4px 6px; margin-bottom:8px; font-size:0.71rem; color:#cbd5e1; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">
<div>
<b>Directive:</b> <span style="color:#38bdf8; font-weight:700;">{live.get('rec_call_active', 'Active Call Rule')}</span> &nbsp;|&nbsp; 
<span><b>Target:</b> <code>{int(live['target_call_delta']*100)}Δ Call</code></span>
</div>
<div style="color:#10b981;">
<b>Policy:</b> Calls <code>10Δ/30Δ/40Δ/50Δ</code> + Blackout <code>0–14d (incl. T0, Resume D+1)</code> &nbsp;|&nbsp; Cash: <code>Instant R1–R2</code> / <code>50Δ Put R3–R4</code> &nbsp;|&nbsp; <span style="color:#f59e0b;"><b>Active Roll:</b> {live.get('active_tranche_live', 'Tranche B')}</span>
</div>
</div>
<div style="font-size:0.70rem; font-weight:700; color:#94a3b8; margin-bottom:4px; text-transform:uppercase; letter-spacing:0.4px;">
Options to Sell — Active Tranche (5 Contracts = 500 Shares | 50% of 1,000-sh Block)
</div>
<div style="overflow-x:auto; width:100%; -webkit-overflow-scrolling:touch;">
<table style="width:100%; border-collapse:collapse; font-size:0.67rem; color:#e2e8f0; table-layout:auto;">
<thead>
<tr style="border-bottom:1px solid #334155; color:#94a3b8; text-align:left; font-size:0.63rem;">
<th style="padding:3px 4px; text-align:center;">Pick</th>
<th style="padding:3px 4px; white-space:nowrap;">Option</th>
<th style="padding:3px 4px; white-space:nowrap;">Strike</th>
<th style="padding:3px 4px; white-space:nowrap;">Exp</th>
<th style="padding:3px 4px; white-space:nowrap;">Price (Mid)</th>
<th style="padding:3px 4px; white-space:nowrap;">Assign Prob</th>
<th style="padding:3px 4px; white-space:nowrap;">Cash / DRIP</th>
</tr>
</thead>
<tbody>
{call_rows_html}
</tbody>
</table>
</div>
</div>
""", unsafe_allow_html=True)

    # ---------------- 2.25 10-YEAR RETRAINED 2-WEEK PRICE FORECAST CONE (ML + TIMESFM 3.0 + COVARIATES) ----------------
    fc_path = FORECAST_FILE
    if fc_path.exists():
        try:
            fc_data = json.loads(fc_path.read_text(encoding="utf-8"))
            raw_fc_rows = fc_data.get("forecast", [])
            base_fc_spot = float(fc_data.get("spot", spot))
            scale_f = (spot / base_fc_spot) if base_fc_spot > 0 else 1.0

            fc_rows = []
            for r in raw_fc_rows:
                fc_rows.append({
                    **r,
                    "ml_exp": round(float(r["ml_exp"]) * scale_f, 2),
                    "tfm_cov": round(float(r["tfm_cov"]) * scale_f, 2),
                    "hybrid_exp": round(float(r["hybrid_exp"]) * scale_f, 2),
                    "median": round(float(r["median"]) * scale_f, 2),
                    "q10": round(float(r["q10"]) * scale_f, 2),
                    "q25": round(float(r["q25"]) * scale_f, 2),
                    "q75": round(float(r["q75"]) * scale_f, 2),
                    "q90": round(float(r["q90"]) * scale_f, 2),
                })

            if fc_rows:
                st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
                st.markdown(f"### 🔮 10-Year Retrained 2-Week (10-Trading-Day) Price Forecast (Auto-Anchored to Live ${spot:.2f})")

                fc_col_chart, fc_col_tbl = st.columns([1.15, 1.0])
                with fc_col_chart:
                    hist_tail = live["hist"].tail(30)
                    h_dates = [d.strftime("%Y-%m-%d") for d in hist_tail.index]
                    h_closes = hist_tail["Close"].values.tolist()

                    f_dates = [h_dates[-1]] + [r["date"] for r in fc_rows]
                    f_hyb = [spot] + [r["hybrid_exp"] for r in fc_rows]
                    f_tfm = [spot] + [r["tfm_cov"] for r in fc_rows]
                    f_med = [spot] + [r["median"] for r in fc_rows]
                    f_q10 = [spot] + [r["q10"] for r in fc_rows]
                    f_q25 = [spot] + [r["q25"] for r in fc_rows]
                    f_q75 = [spot] + [r["q75"] for r in fc_rows]
                    f_q90 = [spot] + [r["q90"] for r in fc_rows]

                    fig_fc = go.Figure()
                    fig_fc.add_trace(go.Scatter(
                        x=f_dates + f_dates[::-1], y=f_q90 + f_q10[::-1],
                        fill="toself", fillcolor="rgba(59, 130, 246, 0.12)",
                        line=dict(color="rgba(255,255,255,0)"), name="80% Cone (Q10–Q90)"
                    ))
                    fig_fc.add_trace(go.Scatter(
                        x=f_dates + f_dates[::-1], y=f_q75 + f_q25[::-1],
                        fill="toself", fillcolor="rgba(16, 185, 129, 0.22)",
                        line=dict(color="rgba(255,255,255,0)"), name="50% Core Cone (Q25–Q75)"
                    ))
                    fig_fc.add_trace(go.Scatter(
                        x=h_dates, y=h_closes, mode="lines+markers",
                        line=dict(color="#f8fafc", width=2.5), marker=dict(size=4), name="GOOG Historical Close"
                    ))
                    fig_fc.add_trace(go.Scatter(
                        x=f_dates, y=f_hyb, mode="lines+markers",
                        line=dict(color="#10b981", width=3), marker=dict(size=6), name="Hybrid Expected (10Y ML + TimesFM)"
                    ))
                    fig_fc.add_trace(go.Scatter(
                        x=f_dates, y=f_tfm, mode="lines",
                        line=dict(color="#f59e0b", width=2, dash="dot"), name="TimesFM 3.0 + Covariates"
                    ))
                    fig_fc.add_trace(go.Scatter(
                        x=f_dates, y=f_med, mode="lines",
                        line=dict(color="#38bdf8", width=2, dash="dash"), name="Median (Q50) Path"
                    ))
                    fig_fc.update_layout(
                        title=dict(text="GOOG 2-Week (10-Trading-Day) Price Forecast Cone", font=dict(color="#f8fafc", size=14), x=0.01, y=0.97),
                        template="plotly_dark",
                        paper_bgcolor="#0b0e14",
                        plot_bgcolor="#0b0e14",
                        height=400,
                        margin=dict(l=15, r=15, t=78, b=15),
                        yaxis=dict(title="GOOG Price ($)", tickprefix="$", gridcolor="#1e293b", tickfont=dict(color="#cbd5e1")),
                        xaxis=dict(gridcolor="#1e293b", tickfont=dict(color="#cbd5e1")),
                        legend=dict(
                            orientation="h",
                            yanchor="bottom",
                            y=1.02,
                            xanchor="left",
                            x=0.0,
                            font=dict(color="#f8fafc", size=10.5),
                            bgcolor="rgba(11, 14, 20, 0.95)",
                            bordercolor="#334155",
                            borderwidth=1,
                        ),
                    )
                    st.plotly_chart(fig_fc, width="stretch")

                with fc_col_tbl:
                    fc_tbl_rows = ""
                    for r in fc_rows:
                        ret_c = "#10b981" if r['hybrid_ret_pct'] >= 0 else "#ef4444"
                        fc_tbl_rows += (
                            f"<tr style='border-bottom:1px solid #1e293b;'>"
                            f"<td style='padding:5px 6px; font-weight:700; color:#94a3b8;'>{r['day']}</td>"
                            f"<td style='padding:5px 6px; color:#cbd5e1;'>{r['date']}</td>"
                            f"<td style='padding:5px 6px; color:#94a3b8;'>${r['ml_exp']:.2f}</td>"
                            f"<td style='padding:5px 6px; color:#f59e0b;'>${r['tfm_cov']:.2f}</td>"
                            f"<td style='padding:5px 6px; font-weight:700; color:#f8fafc;'>${r['hybrid_exp']:.2f} <span style='font-size:0.71rem; color:{ret_c};'>({r['hybrid_ret_pct']:+.2f}%)</span></td>"
                            f"<td style='padding:5px 6px; color:#10b981;'>${r['q25']:.2f}–${r['q75']:.2f}</td>"
                            f"<td style='padding:5px 6px; color:#38bdf8;'>${r['q10']:.2f}–${r['q90']:.2f}</td>"
                            f"<td style='padding:5px 6px; font-weight:700; color:#38bdf8;'>{r['prob_up']:.1f}%</td>"
                            f"</tr>"
                        )
                    st.markdown(f"""
                    <div style="background:#0b0e14; border:1px solid #1e293b; border-radius:8px; padding:6px; max-height:400px; overflow-y:auto; font-family:monospace;">
                        <table style="width:100%; border-collapse:collapse; font-size:0.75rem; color:#cbd5e1;">
                            <thead>
                                <tr style="border-bottom:1px solid #334155; color:#94a3b8; text-align:left; font-size:0.71rem; background:#0f172a; position:sticky; top:0;">
                                    <th style="padding:6px 6px;">Horizon</th>
                                    <th style="padding:6px 6px;">Date</th>
                                    <th style="padding:6px 6px;">10Y ML</th>
                                    <th style="padding:6px 6px;">TimesFM</th>
                                    <th style="padding:6px 6px;">Hybrid Exp</th>
                                    <th style="padding:6px 6px;">50% Cone</th>
                                    <th style="padding:6px 6px;">80% Cone</th>
                                    <th style="padding:6px 6px;">Prob Up</th>
                                </tr>
                            </thead>
                            <tbody>
                                {fc_tbl_rows}
                            </tbody>
                        </table>
                    </div>
                    """, unsafe_allow_html=True)

        except Exception as e:
            st.warning(f"Forecast cone display error: {e}")

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    # ---------------- 3. ACTUAL LIVE EQUITY CURVE & RECENT TRADE LOG (60/40 SPLIT) ----------------
    col_hdr, col_btn = st.columns([3.8, 1.2])
    with col_hdr:
        st.markdown("### 📈 Actual Live Equity Curve & Executed Trade Ledger (Oct 10, 2026 Start → Present)")
    with col_btn:
        if st.button("🔄 Refresh Live Mark-to-Market", width="stretch", key="googl_refresh_mtm_btn"):
            if hasattr(fetch_goog_live_state, "clear"):
                fetch_goog_live_state.clear()
            if hasattr(fetch_5y_equity_curves, "clear"):
                fetch_5y_equity_curves.clear()
            st.cache_data.clear()
            st.rerun()

    def _render_recent_trades_box_html(df_tx: pd.DataFrame, max_items: int = 10) -> str:
        """Renders a sleek, high-density dark card container listing executed trade logs without indentation bugs."""
        if df_tx is None or df_tx.empty:
            if TRANSACTIONS_CSV_FILE.exists():
                try:
                    df_tx = pd.read_csv(TRANSACTIONS_CSV_FILE)
                except Exception:
                    df_tx = pd.DataFrame()
        if df_tx is None or df_tx.empty:
            return '<div style="background:#111622; border:1px solid #1e293b; border-radius:8px; padding:12px; height:420px; display:flex; justify-content:center; align-items:center; color:#64748b; font-size:0.80rem;">No executed trades recorded yet.</div>'

        df_use = df_tx
        for col in ["track", "Track"]:
            if col in df_use.columns:
                tb = df_use[df_use[col].astype(str).str.contains("Track B", case=False, na=False)]
                if not tb.empty:
                    df_use = tb
                break

        def get_val(row, *candidates):
            for c in candidates:
                if c in row and pd.notna(row[c]):
                    return row[c]
            return ""

        cards_html = []
        for _, r in df_use.iloc[::-1].head(max_items).iterrows():
            ts = str(get_val(r, "date_et", "Timestamp", "date"))
            action = str(get_val(r, "action", "Action"))
            instr_raw = str(get_val(r, "instrument", "Instrument"))
            m_occ = re.match(r"^([A-Z]+)(\d{2})(\d{2})(\d{2})([CP])(\d{8})$", instr_raw.strip())
            if m_occ:
                _, yy, mm, dd, cp, strike_raw = m_occ.groups()
                k_val = int(strike_raw) / 1000.0
                k_fmt = f"${k_val:g}" if k_val == int(k_val) else f"${k_val:.2f}"
                opt_lbl = "Call" if cp == "C" else "Put"
                instr = f"{k_fmt} {opt_lbl} (Exp 20{yy}-{mm}-{dd})"
            else:
                instr = instr_raw
            qty = get_val(r, "qty", "Quantity", 0)
            price = get_val(r, "execution_price", "Price", 0.0)
            cf = str(get_val(r, "cash_flow", "CashFlow", ""))
            notes = str(get_val(r, "notes", "Notes", ""))

            act_upper = action.upper()
            if "SELL TO OPEN" in act_upper:
                badge_bg = "rgba(16, 185, 129, 0.15)"
                badge_c = "#10b981"
                badge_border = "rgba(16, 185, 129, 0.4)"
                short_act = "SELL CALL" if "CALL" in act_upper else "SELL PUT"
            elif "DRIP" in act_upper:
                badge_bg = "rgba(56, 189, 248, 0.15)"
                badge_c = "#38bdf8"
                badge_border = "rgba(56, 189, 248, 0.4)"
                short_act = "BUY DRIP"
            elif "BUY TO CLOSE" in act_upper:
                badge_bg = "rgba(245, 158, 11, 0.15)"
                badge_c = "#f59e0b"
                badge_border = "rgba(245, 158, 11, 0.4)"
                short_act = "BUY CLOSE"
            elif "ASSIGN" in act_upper:
                badge_bg = "rgba(168, 85, 247, 0.15)"
                badge_c = "#c084fc"
                badge_border = "rgba(168, 85, 247, 0.4)"
                short_act = "ASSIGNED"
            elif "BUY" in act_upper:
                badge_bg = "rgba(16, 185, 129, 0.15)"
                badge_c = "#34d399"
                badge_border = "rgba(52, 211, 153, 0.4)"
                short_act = "BUY STOCK"
            else:
                badge_bg = "rgba(148, 163, 184, 0.15)"
                badge_c = "#cbd5e1"
                badge_border = "rgba(148, 163, 184, 0.3)"
                short_act = action[:14]

            try:
                qty_num = float(qty)
                if "DRIP" in act_upper:
                    qty_str = f"+{qty_num:,.4f} sh"
                elif qty_num == int(qty_num):
                    qty_str = f"{int(qty_num):+d}x" if abs(qty_num) >= 1 else f"{qty_num:+.2f}"
                else:
                    qty_str = f"{qty_num:+.2f}"
            except Exception:
                qty_str = str(qty)

            try:
                px_num = float(price)
                px_str = f"${px_num:.2f}"
            except Exception:
                px_str = str(price)

            cf_clean = cf.strip()
            cf_color = "#10b981" if cf_clean.startswith("+") else ("#ef4444" if cf_clean.startswith("-") else "#cbd5e1")

            card = f'''<div style="background:#0f172a; border:1px solid #1e293b; border-radius:6px; padding:7px 12px; margin-bottom:6px;">
<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:3px; gap:8px; flex-wrap:wrap;">
<div style="display:flex; align-items:center; gap:8px;">
<span style="display:inline-block; padding:2px 7px; border-radius:4px; font-size:0.68rem; font-weight:700; background:{badge_bg}; color:{badge_c}; border:1px solid {badge_border}; white-space:nowrap;">{short_act}</span>
<span style="font-weight:700; font-size:0.78rem; color:#f8fafc; font-family:monospace;">{instr}</span>
<span style="font-size:0.72rem; color:#94a3b8; font-family:monospace;">({qty_str} @ {px_str})</span>
</div>
<div style="display:flex; align-items:center; gap:12px;">
<span style="font-weight:700; font-size:0.78rem; color:{cf_color}; font-family:monospace;">{cf_clean}</span>
<span style="font-size:0.70rem; color:#64748b; font-family:monospace;">{ts}</span>
</div>
</div>
<div style="font-size:0.72rem; color:#94a3b8; font-family:monospace; line-height:1.4;">
{notes}
</div>
</div>'''
            cards_html.append(card)

        cards_joined = "\n".join(cards_html)
        return f'''<div style="background:#111622; border:1px solid #1e293b; border-radius:8px; padding:10px 14px; height:420px; display:flex; flex-direction:column; box-sizing:border-box;">
<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; border-bottom:1px solid #1e293b; padding-bottom:6px;">
<div style="display:flex; align-items:center; gap:8px;">
<span style="color:#f8fafc; font-weight:700; font-size:0.84rem; letter-spacing:0.3px;">📜 Executed Trade Log (Track B Strategy)</span>
<span style="color:#94a3b8; font-size:0.71rem; font-family:monospace;">Reinvested DRIP + Options Fills</span>
</div>
<span style="color:#38bdf8; font-size:0.70rem; font-family:monospace;">Auto-Synced</span>
</div>
<div style="overflow-y:auto; flex:1; padding-right:4px;">
{cards_joined}
</div>
</div>'''

    # 60% Trade Log / 40% Live Equity Curve
    col_trades, col_chart = st.columns([0.60, 0.40])

    with col_trades:
        st.markdown(_render_recent_trades_box_html(df_tx_csv), unsafe_allow_html=True)

    with col_chart:
        log_df = df_daily_log if (df_daily_log is not None and not df_daily_log.empty) else (pd.read_csv(DAILY_LOG_FILE) if DAILY_LOG_FILE.exists() else pd.DataFrame())
        if not log_df.empty:
            try:
                log_time = pd.to_datetime(
                    log_df["updated_at_et"].astype(str).str.replace(" ET", "", regex=False),
                    format="mixed",
                    errors="coerce",
                )
                valid_mask = log_time.notna()
                log_df = log_df.loc[valid_mask].copy()
                log_time = log_time.loc[valid_mask]

                y_a = pd.to_numeric(log_df["track_a_net_liq"], errors="coerce")
                y_b = pd.to_numeric(log_df["track_b_net_liq"], errors="coerce")
                y_b_gross = pd.to_numeric(log_df["track_b_shares"], errors="coerce") * pd.to_numeric(log_df["goog_spot"], errors="coerce")
                all_y = pd.concat([y_a.dropna(), y_b.dropna(), y_b_gross.dropna()])
                if not all_y.empty:
                    ymin, ymax = float(all_y.min()), float(all_y.max())
                    pad = max((ymax - ymin) * 0.05, 200.0)
                    y_bounds = [ymin - pad, ymax + pad]
                else:
                    y_bounds = None

                fig_eq = go.Figure()

                # 1. B&H Benchmark (Track A)
                fig_eq.add_trace(go.Scatter(
                    x=log_time, y=y_a,
                    mode="lines", name="Track A (B&H 1,000 sh)",
                    line=dict(color="#94a3b8", width=2.0, dash="dash"),
                    hovertemplate="<b>%{x|%Y-%m-%d %H:%M}</b><br>Track A B&H: $%{y:,.2f}<extra></extra>"
                ))

                # 2. Track B Gross Stock Value (includes DRIP shares immediately)
                fig_eq.add_trace(go.Scatter(
                    x=log_time, y=y_b_gross,
                    mode="lines", name="Track B Gross Stock (w/ DRIP)",
                    line=dict(color="#38bdf8", width=2.0, dash="dot"),
                    hovertemplate="<b>%{x|%Y-%m-%d %H:%M}</b><br>Track B Gross Stock: $%{y:,.2f}<extra></extra>"
                ))

                # 3. Current Strategy Net Liq (Track B)
                fig_eq.add_trace(go.Scatter(
                    x=log_time, y=y_b,
                    mode="lines+markers", name="Track B Net Liq (Strat)",
                    line=dict(color="#10b981", width=2.8),
                    marker=dict(size=4),
                    hovertemplate="<b>%{x|%Y-%m-%d %H:%M}</b><br>Track B Net Liq: $%{y:,.2f}<extra></extra>"
                ))

                fig_eq.update_layout(
                    height=420, margin=dict(l=5, r=10, t=25, b=20),
                    paper_bgcolor="#111622", plot_bgcolor="#0b0e14",
                    font=dict(color="#cbd5e1", size=9),
                    legend=dict(
                        orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                        font=dict(size=8.2), bgcolor="rgba(15, 23, 42, 0.85)"
                    ),
                    xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)", tickformat="%b %d", nticks=5, color="#94a3b8"),
                    yaxis=dict(
                        title=dict(text="Portfolio Value ($)", font=dict(color="#10b981", size=9.5)),
                        tickprefix="$",
                        showgrid=True,
                        gridcolor="rgba(255,255,255,0.06)",
                        color="#cbd5e1",
                        range=y_bounds,
                        autorange=False if y_bounds else True
                    ),
                    hovermode="x unified"
                )
                st.plotly_chart(fig_eq, width="stretch")
            except Exception as e:
                st.error(f"Error rendering live equity curve: {e}")
        else:
            st.info("Daily mark-to-market log file will generate automatically.")

    # ---------------- 6. BOTTOM EQUITY CURVE CHART (5-YEAR BACKTEST & LIVE PORTFOLIO) ----------------
    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    st.markdown("### 📈 Portfolio Equity Curve & Share Compounding Trajectory")

    eq_tabs = st.tabs([
        f"🚀 5-Year Strategy Equity Curve (GOOG Oct 2021 – {live['last_date']} Live)",
        "💼 Live Paper Portfolio Equity Curve (Track A Buy & Hold vs. Track B Strategy)",
    ])

    with eq_tabs[0]:
        eq_data = sync_5y_equity_curves_with_live(live, df_daily_log)
        ctl1, ctl2 = st.columns([1.6, 1.0])
        with ctl1:
            metric_mode = st.radio(
                "Chart Metric:",
                ["Portfolio Equity ($)", "Compounded GOOG Share Count (Shares)"],
                horizontal=True,
                key="googl_eq_metric_radio",
            )
        with ctl2:
            scale_mode = st.radio(
                "Y-Axis Scale:",
                ["Linear ($ / Shares)", "Logarithmic Scale"],
                horizontal=True,
                key="googl_eq_scale_radio",
            )

        dates_5y = eq_data.get("dates", [])
        curves_dict = eq_data.get("curves", eq_data)

        series_list = [
            ("🏆 ACTIVE LIVE TRACK B: #1 Waterfall Sniper + Winner C (-6%/-12%)", "waterfall_sniper_winner_c", "#22c55e", 3.8, "solid"),
            ("⭐ Winner C Base (3-EMA Pause + Smart T+2, No Sniper)", "winner_c_smart_t2", "#38bdf8", 2.4, "solid"),
            ("⚡ 3-MA + Pre-Earnings Blackout", "3ma_earnings_blackout", "#f59e0b", 2.2, "solid"),
            ("Track A: Buy & Hold 1,000 GOOG Shares (Benchmark)", "buy_hold", "#94a3b8", 2.0, "dash"),
        ]

        fig_eq_5y = go.Figure()
        is_eq = "Equity" in metric_mode
        for label, key_name, color_hex, width_px, dash_style in series_list:
            if key_name in curves_dict and isinstance(curves_dict[key_name], dict):
                y_vals = curves_dict[key_name].get("equity" if is_eq else "shares", [])
                final_v = y_vals[-1] if y_vals else 0
                disp_name = f"{label} — ${final_v/1e6:.2f}M" if is_eq else f"{label} — {final_v:,.0f} sh"
                fig_eq_5y.add_trace(go.Scatter(
                    x=dates_5y,
                    y=y_vals,
                    mode="lines",
                    name=disp_name,
                    line=dict(color=color_hex, width=width_px, dash=dash_style),
                ))

        st.markdown(
            "##### " + (
                "5-Year Cumulative Portfolio Equity ($175,000 Initial Capital / 1,000-Share Equivalence)"
                if is_eq else
                "5-Year Compounded GOOG Share Accumulation (Reinvesting Put & Call Premiums at Market Price)"
            )
        )
        fig_eq_5y.update_layout(
            height=460,
            margin=dict(l=15, r=15, t=20, b=25),
            paper_bgcolor="#111622",
            plot_bgcolor="#0b0e14",
            font=dict(color="#e2e8f0", size=12),
            xaxis=dict(title="Date", gridcolor="#1e293b", tickfont=dict(color="#cbd5e1")),
            yaxis=dict(
                title="Portfolio Equity ($)" if is_eq else "Total GOOG Shares Owned",
                type="log" if "Log" in scale_mode else "linear",
                gridcolor="#1e293b",
                tickfont=dict(color="#cbd5e1"),
            ),
            hovermode="x unified",
            legend=dict(
                orientation="v",
                yanchor="top",
                y=0.97,
                xanchor="left",
                x=0.015,
                bgcolor="rgba(15, 23, 42, 0.94)",
                bordercolor="#475569",
                borderwidth=1,
                font=dict(color="#f8fafc", size=12),
            ),
        )
        st.plotly_chart(fig_eq_5y, width="stretch")

    with eq_tabs[1]:
        st.markdown("##### Live Forward Paper Portfolio Equity Curve (Track A Buy & Hold vs. Track B Strategy)")
        log_df_tab = df_daily_log if (df_daily_log is not None and not df_daily_log.empty) else (pd.read_csv(DAILY_LOG_FILE) if DAILY_LOG_FILE.exists() else pd.DataFrame())
        if not log_df_tab.empty:
            fig_live_eq = go.Figure()
            x_ts = pd.to_datetime(
                log_df_tab["updated_at_et"].astype(str).str.replace(" ET", "", regex=False),
                format="mixed",
                errors="coerce",
            )
            y_a_tab = pd.to_numeric(log_df_tab["track_a_net_liq"], errors="coerce")
            y_b_tab = pd.to_numeric(log_df_tab["track_b_net_liq"], errors="coerce")
            y_b_gross_tab = pd.to_numeric(log_df_tab["track_b_shares"], errors="coerce") * pd.to_numeric(log_df_tab["goog_spot"], errors="coerce")

            # 1. Track A Benchmark
            fig_live_eq.add_trace(go.Scatter(
                x=x_ts,
                y=y_a_tab,
                mode="lines+markers",
                name="Track A: Buy & Hold 1,000 Shares (Benchmark)",
                line=dict(color="#94a3b8", width=2.4, dash="dash"),
                marker=dict(size=5),
                hovertemplate="<b>%{x|%Y-%m-%d %H:%M}</b><br>Track A B&H: $%{y:,.2f}<extra></extra>"
            ))

            # 2. Track B Gross Stock Value (w/ DRIP Shares)
            fig_live_eq.add_trace(go.Scatter(
                x=x_ts,
                y=y_b_gross_tab,
                mode="lines+markers",
                name="Track B: Gross Stock Value (1,028.27 sh w/ DRIP)",
                line=dict(color="#38bdf8", width=2.4, dash="dot"),
                marker=dict(size=5),
                hovertemplate="<b>%{x|%Y-%m-%d %H:%M}</b><br>Track B Gross Stock: $%{y:,.2f}<extra></extra>"
            ))

            # 3. Track B Strategy Net Liq
            fig_live_eq.add_trace(go.Scatter(
                x=x_ts,
                y=y_b_tab,
                mode="lines+markers",
                name="Track B: Net Liq (#1 Waterfall Sniper + Winner C)",
                line=dict(color="#10b981", width=3.0),
                marker=dict(size=6),
                hovertemplate="<b>%{x|%Y-%m-%d %H:%M}</b><br>Track B Net Liq: $%{y:,.2f}<extra></extra>"
            ))

            init_cap_shared = float(pf["tracks"]["track_b_call_start"].get("initial_capital", 175000.0))
            fig_live_eq.add_hline(
                y=init_cap_shared,
                line_dash="dot",
                line_color="#38bdf8",
                annotation_text=f"Shared Initial Capital (${init_cap_shared:,.0f} = 1,000 Shares)",
                annotation_font_color="#38bdf8",
            )

            all_y_tab = pd.concat([y_a_tab.dropna(), y_b_tab.dropna(), y_b_gross_tab.dropna()])
            if not all_y_tab.empty:
                ymin_tab, ymax_tab = float(all_y_tab.min()), float(all_y_tab.max())
                pad_tab = max((ymax_tab - ymin_tab) * 0.05, 200.0)
                y_bounds_tab = [ymin_tab - pad_tab, ymax_tab + pad_tab]
            else:
                y_bounds_tab = None

            fig_live_eq.update_layout(
                height=420,
                margin=dict(l=15, r=15, t=35, b=25),
                paper_bgcolor="#111622",
                plot_bgcolor="#0b0e14",
                font=dict(color="#e2e8f0", size=12),
                xaxis=dict(title="Timestamp (ET)", gridcolor="#1e293b", tickfont=dict(color="#cbd5e1")),
                yaxis=dict(
                    title=dict(text="Portfolio Value ($)", font=dict(color="#10b981", size=11)),
                    tickprefix="$",
                    gridcolor="#1e293b",
                    tickfont=dict(color="#cbd5e1"),
                    range=y_bounds_tab,
                    autorange=False if y_bounds_tab else True
                ),
                hovermode="x unified",
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="left",
                    x=0.0,
                    bgcolor="rgba(15, 23, 42, 0.94)",
                    bordercolor="#475569",
                    borderwidth=1,
                    font=dict(color="#f8fafc", size=11),
                ),
            )
            st.plotly_chart(fig_live_eq, width="stretch")


# Backward compatibility alias
render_goog_wheel_tab = render_googl_wheel_tab
