import zoneinfo
"""
NVDA 3-MA Regime-Adaptive Wheel Desk
Provides daily live NVDA state classification (SMA 10/30/100), real option chain pricing,
daily actionable trade recommendations, and a live mark-to-market 1,000-share fictitious portfolio
with persistent JSON + CSV transaction and daily mark-to-market logging.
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
PORTFOLIO_FILE = DATA_DIR / "nvda_wheel_portfolio.json"
TRANSACTIONS_CSV = DATA_DIR / "nvda_wheel_transactions.csv"
DAILY_LOG_CSV = DATA_DIR / "nvda_wheel_daily_log.csv"
EQUITY_CURVES_FILE = DATA_DIR / "nvda_wheel_equity_curves.json"

ONEDRIVE_DATA_DIR = DATA_DIR
DOCS_DATA_DIR = DATA_DIR
HIST_DIR = DATA_DIR / "historical"


def get_m123_wheel_overlay_state(spot: float) -> dict:
    """Computes the live M1/M2/M3 Macro Conjunction & Quantile Overlay state for the NVDA Wheel."""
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

        smh_lead = float(last_q.get("smh_qqq_ret_63d", 0.0))
        vrp_spy = float(last_q.get("vrp_spy", 0.0))

        # Quantile targets from Multi-Horizon backtest
        q10_target = round(spot * 0.9176, 2)  # -8.24% downside support (~$196.49)
        q50_target = round(spot * 1.0155, 2)  # +1.55% median target (~$217.44)
        q90_target = round(spot * 1.1226, 2)  # +12.26% bull extension (~$240.39)

        allow_put = m1_is_green
        put_strike = q10_target

        if m1_is_green and smh_lead > 0.01:
            call_regime = "UNCAPPED_BULL_Q90"
            call_target_delta = 0.05
            call_strike = q90_target
            call_label = f"q90 Bull Extension (${q90_target:.2f} — Uncapped AI Momentum)"
            call_rationale = f"M1 Green & Semis Leading Nasdaq (+{smh_lead*100:.1f}%). Set call strike at q90 (${q90_target:.2f}) or PAUSE to participate in 100% of monster AI breakouts without early assignment."
        elif m1_is_green:
            call_regime = "RANGE_BOUND_Q50"
            call_target_delta = 0.25
            call_strike = q50_target
            call_label = f"q50 Median Target (${q50_target:.2f} — Range Bound Theta)"
            call_rationale = f"M1 Green, Normal Macro Range. Set call strike at q50 (${q50_target:.2f}) for optimal theta harvesting with ~85% survival rate."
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
            "smh_lead": smh_lead,
            "vrp_spy": vrp_spy,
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


@st.cache_data(ttl=120, show_spinner=False)
def fetch_nvda_live_state() -> dict:
    """Fetches real NVDA 5-year daily history, moving averages, regime state, and live option chains."""
    ticker = yf.Ticker("NVDA")
    hist = ticker.history(period="5y").dropna(subset=["Close"])
    hist.index = pd.to_datetime(hist.index).tz_localize(None)

    hist["SMA10"] = hist["Close"].rolling(10).mean().bfill()
    hist["SMA30"] = hist["Close"].rolling(30).mean().bfill()
    hist["SMA100"] = hist["Close"].rolling(100).mean().bfill()
    hist["LogRet"] = np.log(hist["Close"] / hist["Close"].shift(1))
    hist["RV30"] = hist["LogRet"].rolling(21).std() * np.sqrt(252)

    # Historical 3-MA Regime classification across all 5 years for empirical assignment lookup
    c_s = hist["Close"]
    s10_s = hist["SMA10"]
    s30_s = hist["SMA30"]
    s100_s = hist["SMA100"]
    hist["RegimeID"] = np.select(
        [
            (c_s > s10_s) & (s10_s > s30_s),
            c_s > s30_s,
            c_s > s100_s,
        ],
        [1, 2, 3],
        default=4,
    )

    delta_p = hist["Close"].diff()
    gain = delta_p.clip(lower=0).rolling(14).mean()
    loss = (-delta_p.clip(upper=0)).rolling(14).mean().replace(0, 1e-6)
    hist["RSI14"] = 100.0 - (100.0 / (1.0 + gain / loss))

    # Velocity & Acceleration indicators for Enhanced 3-SMA Rule
    s10_30_sp = (hist["SMA10"] / hist["SMA30"]) - 1.0
    s30_100_sp = (hist["SMA30"] / hist["SMA100"]) - 1.0
    hist["SMA10_30_Vel5"] = s10_30_sp.diff(5).fillna(0.0)
    hist["SMA10_30_Accel5"] = hist["SMA10_30_Vel5"].diff(5).fillna(0.0)
    hist["SMA30_100_Vel5"] = s30_100_sp.diff(5).fillna(0.0)

    vol_ma5 = hist["Volume"].rolling(5).mean()
    vol_ma20 = hist["Volume"].rolling(20).mean().replace(0, 1e-6)
    hist["VolSurge"] = (vol_ma5 / vol_ma20).fillna(1.0)
    signed_v = np.sign(hist["Close"].pct_change(1).fillna(0.0)) * (hist["Volume"] / vol_ma20)
    sv_5d = signed_v.rolling(5).mean()
    hist["SignedVolAccel3"] = sv_5d.diff(3).diff(3).fillna(0.0)
    hist["BB_Z20"] = ((hist["Close"] - hist["Close"].rolling(20).mean()) / hist["Close"].rolling(20).std().replace(0, 1e-6)).fillna(0.0)
    obv_s = (np.sign(hist["Close"].diff().fillna(0.0)) * hist["Volume"]).cumsum()
    hist["OBV_Slope10"] = (obv_s.diff(10) / (vol_ma20 * 10.0)).fillna(0.0)
    hist["Dist_SMA30"] = ((hist["Close"] / hist["SMA30"]) - 1.0).fillna(0.0)

    # Compute Cross-Asset Macro, Volatility & Growth Predictors
    tnx_5d_chg = 0.0
    tnx_10d_chg = 0.0
    tnx_20d_chg = 0.0
    vix_spot = 20.0
    vix_5d_chg = 0.0
    soxx_rsi14 = 50.0
    qqq_ret10 = 0.0
    qqq_gt_200 = True
    spy_ret10 = 0.0
    rs_nvda_spy = 0.0

    try:
        macro_raw = yf.download(["SOXX", "QQQ", "SPY", "^TNX", "^VIX"], period="3mo", interval="1d", progress=False)
        def _get_m(col_name, ticker_sym):
            try:
                s = macro_raw[col_name][ticker_sym].dropna()
                s.index = pd.to_datetime(s.index).tz_localize(None)
                return s
            except Exception:
                return pd.Series(dtype=float)

        tnx_s = _get_m("Close", "^TNX")
        if len(tnx_s) >= 21:
            tnx_5d_chg = float(tnx_s.iloc[-1] - tnx_s.iloc[-6])
            tnx_10d_chg = float(tnx_s.iloc[-1] - tnx_s.iloc[-11])
            tnx_20d_chg = float(tnx_s.iloc[-1] - tnx_s.iloc[-21])
        elif len(tnx_s) >= 11:
            tnx_10d_chg = float(tnx_s.iloc[-1] - tnx_s.iloc[-11])

        vix_s = _get_m("Close", "^VIX")
        if len(vix_s) >= 6:
            vix_spot = float(vix_s.iloc[-1])
            vix_5d_chg = float(vix_s.iloc[-1] - vix_s.iloc[-6])

        soxx_s = _get_m("Close", "SOXX")
        if len(soxx_s) >= 15:
            d_soxx = soxx_s.diff()
            g_soxx = d_soxx.clip(lower=0).rolling(14).mean()
            l_soxx = (-d_soxx.clip(upper=0)).rolling(14).mean().replace(0, 1e-6)
            soxx_rsi14 = float(100.0 - (100.0 / (1.0 + g_soxx.iloc[-1] / l_soxx.iloc[-1])))

        qqq_s = _get_m("Close", "QQQ")
        if len(qqq_s) >= 11:
            qqq_ret10 = float((qqq_s.iloc[-1] / qqq_s.iloc[-11]) - 1.0)
            qqq_sma200 = float(qqq_s.rolling(200, min_periods=20).mean().iloc[-1])
            qqq_gt_200 = float(qqq_s.iloc[-1]) > qqq_sma200

        spy_s = _get_m("Close", "SPY")
        if len(spy_s) >= 11:
            spy_ret10 = float((spy_s.iloc[-1] / spy_s.iloc[-11]) - 1.0)
            nvda_ret10 = float((hist["Close"].iloc[-1] / hist["Close"].iloc[-11]) - 1.0)
            rs_nvda_spy = nvda_ret10 - spy_ret10
    except Exception:
        pass

    hist["SMA200"] = hist["Close"].rolling(200, min_periods=30).mean().bfill()
    nvda_gt_200 = float(hist["Close"].iloc[-1]) > float(hist["SMA200"].iloc[-1])

    # Institutional Up-Volume Ratio, Bearish Divergence & SMC Sweep
    up_v = np.where(hist["Close"] > hist["Close"].shift(1), hist["Volume"], 0.0)
    upvol_ratio10 = float((pd.Series(up_v, index=hist.index).rolling(10).sum() / hist["Volume"].rolling(10).sum().replace(0, 1e-6)).iloc[-1])
    bb_w_series = (4.0 * hist["Close"].rolling(20).std().replace(0, 1e-6)) / hist["SMA30"]
    bb_width_pctile = float(bb_w_series.rolling(252, min_periods=30).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False).iloc[-1])
    bear_obv_div = int((hist["Close"].iloc[-1] > hist["Close"].iloc[-11]) and (hist["OBV_Slope10"].iloc[-1] < 0.0))

    roll_min20 = hist["Low"].shift(1).rolling(20).min()
    rng_d = (hist["High"] - hist["Low"]).replace(0, 1e-6)
    smc_ssl_sweep = int((((hist["Low"] < roll_min20) & (hist["Close"] > hist["Low"] + 0.5 * rng_d)).rolling(3).max() > 0).iloc[-1])

    last_row = hist.iloc[-1]
    prev_row = hist.iloc[-2] if len(hist) >= 2 else last_row
    spot = float(last_row["Close"])
    prev_close = float(prev_row["Close"])
    day_chg_pct = ((spot / prev_close) - 1.0) * 100.0
    sma10 = float(last_row["SMA10"])
    sma30 = float(last_row["SMA30"])
    sma100 = float(last_row["SMA100"])
    rv30 = float(last_row["RV30"]) * 100.0
    rsi14 = float(last_row["RSI14"])
    vel_30_100 = float(last_row["SMA30_100_Vel5"])
    vel_10_30 = float(last_row["SMA10_30_Vel5"])
    accel_10_30 = float(last_row["SMA10_30_Accel5"])
    svol_accel = float(last_row["SignedVolAccel3"])
    vol_surge = float(last_row["VolSurge"])
    bb_z20 = float(last_row["BB_Z20"])
    obv_slope10 = float(last_row["OBV_Slope10"])
    dist_sma30 = float(last_row["Dist_SMA30"])
    last_date_str = hist.index[-1].strftime("%Y-%m-%d")

    # Model 2: TimesFM 3.0 Conformal Uncertainty & Quantile Filter
    fc_path_nvda = DATA_DIR / "nvda_2week_forecast.json"
    m2_q10 = round(spot * 0.92, 2)
    m2_q50 = round(spot * 1.03, 2)
    m2_q90 = round(spot * 1.14, 2)
    m2_skew = 1.0
    m2_verdict = "TRANSITIONAL"
    m2_summary = "TimesFM Conformal Filter Standby"
    if fc_path_nvda.exists():
        try:
            fc_data_nvda = json.loads(fc_path_nvda.read_text(encoding="utf-8"))
            fc_rows_nvda = fc_data_nvda.get("forecast", [])
            if len(fc_rows_nvda) >= 10:
                d10_n = fc_rows_nvda[9]
                m2_q10 = float(d10_n.get("q10", spot * 0.92))
                m2_q50 = float(d10_n.get("median", d10_n.get("hybrid_exp", spot * 1.03)))
                m2_q90 = float(d10_n.get("q90", spot * 1.14))
                dn_diff = max(spot - m2_q10, 0.01)
                up_diff = max(m2_q90 - spot, 0.0)
                m2_skew = round(up_diff / dn_diff, 2)
                if m2_skew >= 1.25:
                    m2_verdict = "BULL_EXPANSION"
                    m2_summary = f"Bull Expansion Skew ({m2_skew:.2f} >= 1.25): Target q90 Strike ~${m2_q90:.1f} (≈10Δ Call)"
                elif m2_skew < 0.85:
                    m2_verdict = "DOWNSIDE_TRAP"
                    m2_summary = f"Downside Asymmetry Trap ({m2_skew:.2f} < 0.85): VETO Put Sales (Hold Cash) / Upgrade Call Defense to 60Δ ITM"
                elif 0.85 <= m2_skew <= 1.15:
                    m2_verdict = "DEAD_CHOP"
                    m2_summary = f"Dead Chop ({m2_skew:.2f} in 0.85-1.15): Target q50 Strike ~${m2_q50:.1f} (≈50Δ ATM Call)"
                else:
                    m2_verdict = "TRANSITIONAL"
                    m2_summary = f"Balanced Conformal Cone (Skew {m2_skew:.2f}): Model 1 Primary"
        except Exception:
            pass

    # Master Blueprint Phase 1: Persisted 3-Factor Cash-Entry Trap Separator & Trailing Waterfall Sniper (-6%/-12%)
    is_v_bottom = (tnx_10d_chg <= -0.10) and (dist_sma30 < 0.0 or obv_slope10 >= 0.35)
    if is_v_bottom:
        is_downturn_trap = False
        trap_reason = f"V-Bottom Breakout Guard Active (TNX 10D {tnx_10d_chg:+.2f}, OBV Slope {obv_slope10:+.2f})"
    elif tnx_10d_chg >= 0.12:
        is_downturn_trap = True
        trap_reason = f"Macro Rate Shock (10Y Yield 10D Chg {tnx_10d_chg:+.2f} >= +0.12)"
    elif obv_slope10 <= 0.02 and tnx_10d_chg > -0.10:
        is_downturn_trap = True
        trap_reason = f"Institutional OBV Stall/Distribution (OBV 10D Slope {obv_slope10:+.2f} <= +0.02)"
    elif rsi14 >= 73.0 and dist_sma30 >= 0.075:
        is_downturn_trap = True
        trap_reason = f"Climax Overextension (RSI {rsi14:.1f} >= 73 & Dist SMA30 {dist_sma30*100:+.1f}% >= +7.5%)"
    elif vel_30_100 <= -0.010 and rsi14 >= 64.0:
        is_downturn_trap = True
        trap_reason = f"Decelerating Medium Trend (SMA30-100 Vel {vel_30_100*100:+.2f}% <= -1.0% & RSI {rsi14:.1f} >= 64)"
    else:
        is_downturn_trap = False
        trap_reason = f"True Institutional Breakout (OBV Slope {obv_slope10:+.2f} > +0.02, TNX 10D {tnx_10d_chg:+.2f})"

    # Secular Floor Model 2 Veto: Active strictly when Spot <= SMA100
    if spot <= sma100 and m2_verdict == "DOWNSIDE_TRAP":
        is_downturn_trap = True
        trap_reason = (
            f"Secular Floor Breakdown (Spot ${spot:.2f} <= SMA100 ${sma100:.2f}) + Model 2 Conformal Skew VETO "
            f"(Skew {m2_skew:.2f} < 0.85 | q10: ${m2_q10:.2f}, q90: ${m2_q90:.2f}). Put selling strictly VETOED. Hold 100% Pure Cash."
        )

    waterfall_arm_px = round(spot * 0.94, 2)
    waterfall_deep_px = round(spot * 0.88, 2)

    # Enhanced Phase 1 Put Rule (70Δ Put Boost / 60Δ Base / 50Δ Waterfall Protection)
    if vel_30_100 > 0 or svol_accel > 0:
        target_put_delta = 0.70
        put_rule_label = "70Δ (+2 Strikes ITM Put Boost + 1W Convert)"
        put_rule_reason = f"SMA30-100 5D Vel ({vel_30_100*100:+.2f}%) > 0 or Signed Vol Accel ({svol_accel:+.2f}) > 0"
    elif vel_30_100 < -0.005 and svol_accel < -0.2:
        target_put_delta = 0.50
        put_rule_label = "50Δ (ATM Waterfall Protection)"
        put_rule_reason = f"SMA30-100 5D Vel ({vel_30_100*100:+.2f}%) < -0.5% & Signed Vol Accel ({svol_accel:+.2f}) < -0.2"
    else:
        target_put_delta = 0.60
        put_rule_label = "60Δ (+1 Strike ITM Standard + 1W Convert)"
        put_rule_reason = "Neutral velocity/volume acceleration"

    # ---------------- 2-WEEK GROWTH PROBABILITY & FINE-TUNED CALL ENGINE V2 ----------------
    # 4 High-Probability 2-Week Snapback Catalysts (53%-65% >+5% Win Rate)
    cat_soxx_washout = (soxx_rsi14 <= 36.0) and nvda_gt_200
    cat_vix_crush = (vix_spot >= 23.0) and (vix_5d_chg <= -1.5)
    cat_yield_plunge = (tnx_10d_chg <= -0.12 and nvda_gt_200) or (tnx_20d_chg >= 0.20 and tnx_5d_chg <= -0.05)
    cat_qqq_spring = (qqq_ret10 <= -0.04) and qqq_gt_200 and nvda_gt_200
    has_snapback_catalyst = cat_soxx_washout or cat_vix_crush or cat_yield_plunge or cat_qqq_spring

    active_catalysts = []
    if cat_soxx_washout:
        active_catalysts.append(f"SOXX Oversold Washout (RSI {soxx_rsi14:.1f} <= 36)")
    if cat_vix_crush:
        active_catalysts.append(f"VIX Fear Crush (VIX {vix_spot:.1f} >= 23 & 5D Chg {vix_5d_chg:+.1f})")
    if cat_yield_plunge:
        active_catalysts.append(f"10Y Yield Plunge / Rate-Shock Reversal (TNX 10D {tnx_10d_chg:+.2f})")
    if cat_qqq_spring:
        active_catalysts.append(f"QQQ Secular Bull Spring (QQQ 10D {qqq_ret10*100:+.1f}%)")

    # 2 Anti-Growth / Stalling Top Signals (Only 7.9%-8.1% >+10% Win Rate)
    anti_decel_top = (vel_10_30 < 0 and accel_10_30 < 0 and bb_z20 > 1.0) or (rsi14 > 74 and bb_width_pctile > 0.60)
    anti_spy_flush = (spy_ret10 <= -0.030) and (vix_5d_chg > 0.5) and (rs_nvda_spy > 0.015)
    active_anti_signals = []
    if anti_decel_top:
        active_anti_signals.append("Decelerating Overextended Top (Vel/Accel < 0 & BB Z > 1.0)")
    if anti_spy_flush:
        active_anti_signals.append("SPY Flush Drag + Rising VIX (SPY 10D <= -3% & VIX Rising)")

    # Baseline & Calibrated 2-Week Growth Probabilities
    base_p3, base_p5, base_p7, base_p10 = 46.88, 37.30, 29.39, 18.29
    lift_mult = 1.0
    if cat_soxx_washout:
        lift_mult = max(lift_mult, 1.42)
    if cat_vix_crush:
        lift_mult = max(lift_mult, 1.44)
    if cat_yield_plunge:
        lift_mult = max(lift_mult, 1.50)
    if cat_qqq_spring:
        lift_mult = max(lift_mult, 1.25)
    if anti_decel_top or anti_spy_flush:
        lift_mult = min(lift_mult, 0.44)

    prob_growth_3 = min(85.0, round(base_p3 * (1.38 if lift_mult > 1.0 else (0.75 if lift_mult < 1.0 else 1.0)), 1))
    prob_growth_5 = min(80.0, round(base_p5 * (lift_mult if lift_mult > 1.0 else (0.65 if lift_mult < 1.0 else 1.0)), 1))
    prob_growth_7 = min(70.0, round(base_p7 * (lift_mult if lift_mult > 1.0 else (0.60 if lift_mult < 1.0 else 1.0)), 1))
    prob_growth_10 = min(55.0, round(base_p10 * (1.65 if lift_mult > 1.0 else (0.44 if lift_mult < 1.0 else 1.0)), 1))

    # Dynamic NVDA Pre-Earnings Blackout (0 <= cal_days <= 14 incl. T0, Resume Day +1)
    nvda_in_blk = False
    nvda_days_to_earn = 99
    nvda_next_earn_str = "TBD"
    try:
        ed_nv = ticker.get_earnings_dates(limit=12)
        if ed_nv is not None and len(ed_nv) > 0:
            ed_idx = pd.to_datetime(ed_nv.index).tz_localize(None).normalize()
            cur_d_nv = pd.to_datetime(last_date_str).normalize()
            fut_nv = ed_idx[ed_idx >= cur_d_nv]
            if len(fut_nv) > 0:
                nvda_days_to_earn = int((fut_nv.min() - cur_d_nv).days)
                nvda_next_earn_str = fut_nv.min().strftime("%Y-%m-%d")
                nvda_in_blk = (0 <= nvda_days_to_earn <= 14)
    except Exception:
        pass

    # Determine 3-SMA Regime (10Δ / 35Δ / 30Δ / 40Δ) + 0-14D Pre-Earnings Blackout
    if spot > sma10 and sma10 > sma30:
        regime_id = 1
        regime_name = "REGIME 1: SUPER BULL BREAKOUT"
        regime_cond = f"Spot (${spot:.2f}) > SMA10 (${sma10:.2f}) > SMA30 (${sma30:.2f})"
        badge_class = "badge-bull"
        target_call_delta = 0.10
        r_call_label = "10Δ Far OTM Call (3-SMA Super-Bull Cruise)"
        r_rationale = f"3-SMA Regime 1 (Spot > SMA10 > SMA30): sell 10Δ far-OTM call (+25% richer real Alpaca skew, 5.1%–13.3% assignment)."

    elif spot > sma30:
        regime_id = 2
        regime_name = "REGIME 2: MILD BULL CONSOLIDATION"
        regime_cond = f"SMA30 (${sma30:.2f}) < Spot (${spot:.2f}) <= SMA10 (${sma10:.2f})"
        badge_class = "badge-info"
        target_call_delta = 0.35
        r_call_label = "35Δ Moderate OTM Call (3-SMA Consolidation)"
        r_rationale = f"3-SMA Regime 2 (SMA30 < Spot <= SMA10): harvest consolidation theta with 35Δ call."

    elif spot > sma100:
        regime_id = 3
        regime_name = "REGIME 3: BULL-MARKET PULLBACK / DIP"
        regime_cond = f"SMA100 (${sma100:.2f}) < Spot (${spot:.2f}) <= SMA30 (${sma30:.2f})"
        badge_class = "badge-warn"
        target_call_delta = 0.30
        r_call_label = "30Δ OTM Call (Whipsaw-Reduced Pullback — Down from 50Δ)"
        r_rationale = "3-SMA Regime 3 (SMA100 < Spot <= SMA30): sell 30Δ OTM call (cuts real-Alpaca R3 assignment from 66.7% to 20.0% and boosts CAGR from -3.8% to +13.8%)."

    else:
        regime_id = 4
        sma200_val = float(hist["SMA200"].iloc[-1])
        regime_name = "REGIME 4A: 100MA SPRINGBOARD DIP" if nvda_gt_200 else "REGIME 4B: CONFIRMED MACRO BEAR"
        regime_cond = f"Spot (${spot:.2f}) <= SMA100 (${sma100:.2f})"
        badge_class = "badge-info" if nvda_gt_200 else "badge-bear"
        target_call_delta = 0.40
        r_call_label = "40Δ Near-OTM Call (Whipsaw-Reduced Bear Defense — Down from 60Δ)"
        r_rationale = f"3-SMA Regime 4 (Spot <= SMA100 ${sma100:.2f}): sell 40Δ call (cuts real-Alpaca R4 assignment from 78.6% to 30.8%, +$9.0M over 10Y vs old 60Δ ITM)."

    # Enforce Dynamic 0-14D Pre-Earnings Call Blackout (incl. T0, Resume Day +1)
    if nvda_in_blk:
        target_call_delta = 0.0
        r_call_label = f"0Δ Pre-Earnings Blackout Pause (T-{nvda_days_to_earn}d to {nvda_next_earn_str} — Resume Day +1)"
        r_rationale = f"Dynamic 0–14D Pre-Earnings Blackout active (T-{nvda_days_to_earn}d to {nvda_next_earn_str}, incl. T0). Hold 100% uncapped through NVDA print; resume Day +1."

    rec_call_active = f"2W {int(target_call_delta*100)}-Delta Call ({r_call_label})"
    rec_call_pause = "NoCall (Hold Shares Uncapped)"
    regime_rationale = r_rationale


    # Fetch live option chains
    exps = list(ticker.options) if ticker.options else []
    today_dt = pd.to_datetime(last_date_str)

    # Pick ~1W out expiration (5-12 calendar days) and ~2W out expiration (13-21 calendar days)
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
            a_puts, a_calls, a_src = fetch_alpaca_option_chain_df(SYMBOL, exp_str, spot, strike_window=60.0)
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
        for kind, df_o in [("PUT", puts_df), ("CALL", calls_df)]:
            if df_o.empty:
                continue
            df_o["bid"] = df_o["bid"].fillna(0.0)
            df_o["ask"] = df_o["ask"].fillna(df_o["lastPrice"])
            df_o["mid"] = np.where(
                (df_o["bid"] > 0) & (df_o["ask"] > 0),
                ((df_o["bid"] + df_o["ask"]) / 2.0).round(2),
                df_o["lastPrice"].round(2),
            )
            df_o["dte"] = dte_days
            df_o["expiration"] = exp_str
            if "delta_alpaca" in df_o.columns:
                df_o["delta"] = [
                    round(float(d_a), 3) if pd.notna(d_a) else round(_bs_delta(spot, float(r_k), T, 0.0425, max(float(r_iv) if pd.notna(r_iv) else 0.45, 0.15), kind), 3)
                    for d_a, r_k, r_iv in zip(df_o["delta_alpaca"], df_o["strike"], df_o["impliedVolatility"])
                ]
            else:
                df_o["delta"] = [
                    round(_bs_delta(spot, float(r_k), T, 0.0425, max(float(r_iv) if pd.notna(r_iv) else 0.45, 0.15), kind), 3)
                    for r_k, r_iv in zip(df_o["strike"], df_o["impliedVolatility"])
                ]
            # Empirical Probability of Assignment
            if kind == "PUT":
                df_o["assign_prob_5y"] = [
                    round(float((fwd_ret_all <= ((float(r_k) / spot) - 1.0)).mean() * 100.0), 1)
                    for r_k in df_o["strike"]
                ]
                df_o["assign_prob_reg"] = [
                    round(float((fwd_ret_reg <= ((float(r_k) / spot) - 1.0)).mean() * 100.0), 1)
                    for r_k in df_o["strike"]
                ]
            else:
                df_o["assign_prob_5y"] = [
                    round(float((fwd_ret_all >= ((float(r_k) / spot) - 1.0)).mean() * 100.0), 1)
                    for r_k in df_o["strike"]
                ]
                df_o["assign_prob_reg"] = [
                    round(float((fwd_ret_reg >= ((float(r_k) / spot) - 1.0)).mean() * 100.0), 1)
                    for r_k in df_o["strike"]
                ]
        return puts_df, calls_df, dte_days

    puts_1w, calls_1w, dte_1w = process_chain(exp_1w)
    puts_2w, calls_2w, dte_2w = process_chain(exp_2w)

    # Identify recommended 1W Puts (Nearest ATM, Nearest ITM, +1 Strike Further ITM, +2 Strikes ITM Put Boost)
    puts_near = puts_1w[(puts_1w["strike"] >= spot - 15) & (puts_1w["strike"] <= spot + 25)].sort_values("strike").reset_index(drop=True)
    itm_puts = puts_near[puts_near["strike"] > spot].reset_index(drop=True)
    atm_put_row = puts_near.iloc[(puts_near["strike"] - spot).abs().argsort()[:1]].iloc[0].to_dict() if not puts_near.empty else {}
    nearest_itm_put_row = itm_puts.iloc[0].to_dict() if len(itm_puts) >= 1 else atm_put_row
    further_itm_put_row = itm_puts.iloc[1].to_dict() if len(itm_puts) >= 2 else nearest_itm_put_row
    put_boost_70d_row = itm_puts.iloc[2].to_dict() if len(itm_puts) >= 3 else further_itm_put_row

    # Identify recommended 2W Calls by Delta
    calls_near = calls_2w[(calls_2w["strike"] >= spot - 15) & (calls_2w["strike"] <= spot + 35)].sort_values("strike").reset_index(drop=True)
    rec_call_row = (
        calls_near.iloc[(calls_near["delta"] - target_call_delta).abs().argsort()[:1]].iloc[0].to_dict()
        if not calls_near.empty else {}
    )
    call_30d_row = (
        calls_near.iloc[(calls_near["delta"] - 0.30).abs().argsort()[:1]].iloc[0].to_dict()
        if not calls_near.empty else {}
    )

    return {
        "spot": spot,
        "prev_close": prev_close,
        "day_chg_pct": day_chg_pct,
        "last_date": last_date_str,
        "fetched_at": datetime.now(zoneinfo.ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S ET"),
        "sma10": sma10,
        "sma30": sma30,
        "sma100": sma100,
        "rv30": rv30,
        "rsi14": rsi14,
        "vel_30_100": vel_30_100,
        "vel_10_30": vel_10_30,
        "accel_10_30": accel_10_30,
        "svol_accel": svol_accel,
        "vol_surge": vol_surge,
        "bb_z20": bb_z20,
        "obv_slope10": obv_slope10,
        "tnx_10d_chg": tnx_10d_chg,
        "is_downturn_trap": is_downturn_trap,
        "trap_reason": trap_reason,
        "waterfall_arm_px": waterfall_arm_px,
        "waterfall_deep_px": waterfall_deep_px,
        "target_put_delta": target_put_delta,
        "put_rule_label": put_rule_label,
        "put_rule_reason": put_rule_reason,
        "soxx_rsi14": soxx_rsi14,
        "vix_spot": vix_spot,
        "vix_5d_chg": vix_5d_chg,
        "tnx_5d_chg": tnx_5d_chg,
        "tnx_20d_chg": tnx_20d_chg,
        "qqq_ret10": qqq_ret10,
        "spy_ret10": spy_ret10,
        "rs_nvda_spy": rs_nvda_spy,
        "active_catalysts": active_catalysts,
        "active_anti_signals": active_anti_signals,
        "prob_growth_3": prob_growth_3,
        "prob_growth_5": prob_growth_5,
        "prob_growth_7": prob_growth_7,
        "prob_growth_10": prob_growth_10,
        "r_call_label": r_call_label,
        "r1_enh_delta": target_call_delta,
        "r1_enh_label": r_call_label,
        "regime_id": regime_id,
        "regime_name": regime_name,
        "regime_cond": regime_cond,
        "regime_rationale": regime_rationale,
        "rec_call_active": rec_call_active,
        "rec_call_pause": rec_call_pause,
        "target_call_delta": target_call_delta,
        "badge_class": badge_class,
        "exp_1w": exp_1w,
        "dte_1w": dte_1w,
        "exp_2w": exp_2w,
        "dte_2w": dte_2w,
        "atm_put": atm_put_row,
        "nearest_itm_put": nearest_itm_put_row,
        "further_itm_put": further_itm_put_row,
        "put_boost_70d": put_boost_70d_row,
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
        "hist": hist.tail(140),
    }


def get_default_inception_portfolio(live_state: dict) -> dict:
    """Creates the default 1,000-share fictitious portfolio starting Oct 14, 2026:
    - Track A: Buy & Hold 1,000 Shares Benchmark ($228,520 initial capital)
    - Track B: Master Strategy — Multi-Factor + Smart T+2 Bridge + Trailing Waterfall Sniper & 1W Put Convert ($228,520 initial capital)
    """
    spot = live_state["spot"]
    c_rec = live_state["rec_call_active_row"]

    call_sym = c_rec.get("contractSymbol", "NVDA261030C00235000")
    call_strike = float(c_rec.get("strike", 235.00))
    call_exp = c_rec.get("expiration", "2026-10-30")
    call_bid = float(c_rec.get("bid", 3.65))
    call_ask = float(c_rec.get("ask", 3.75))
    call_mid = float(c_rec.get("mid", 3.70))
    call_last = float(c_rec.get("lastPrice", 3.69))
    call_delta = float(c_rec.get("delta", 0.369))
    call_prem_total = 10 * 100 * call_mid
    call_drip_shares = round(call_prem_total / spot, 4)

    return {
        "inception_date": "2026-10-14",
        "inception_spot": spot,
        "active_track": "Track B — Master Quantitative Wheel Strategy",
        "tracks": {
            "track_a_put_start": {
                "name": "Track A — Buy & Hold 1,000 Shares Benchmark",
                "phase": "BUY & HOLD (1,000 Uncapped Shares)",
                "initial_capital": round(1000 * spot, 2),
                "cash_collateral": 0.0,
                "core_shares": 1000.0,
                "drip_shares": 0.0,
                "entry_spot": spot,
                "option_position": {
                    "symbol": "NONE (Buy & Hold)",
                    "type": "NONE",
                    "side": "NONE",
                    "contracts": 0,
                    "strike": spot,
                    "expiration": "N/A",
                    "entry_price": 0.0,
                    "bid_at_entry": 0.0,
                    "ask_at_entry": 0.0,
                    "last_at_entry": 0.0,
                    "delta_at_entry": 0.0,
                    "gross_premium": 0.0,
                },
                "ledger": [
                    {
                        "date": "2026-10-14 09:30 ET",
                        "action": "BUY & HOLD 1,000 SHARES",
                        "instrument": "NVDA Common Stock",
                        "qty": 1000.0,
                        "price": spot,
                        "cash_flow": f"-${1000 * spot:,.2f}",
                        "notes": f"Pure 1,000-share Buy & Hold benchmark @ real spot ${spot:.2f} (zero options written)",
                    },
                ],
            },
            "track_b_call_start": {
                "name": "Track B — Master Quantitative Wheel Strategy",
                "phase": f"CALL (2W {int(live_state['target_call_delta']*100)}Δ Call)",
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
                    "expiration": call_exp,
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
                        "instrument": "NVDA Common Stock",
                        "qty": 1000.0,
                        "price": spot,
                        "cash_flow": f"-${1000 * spot:,.2f}",
                        "notes": f"1,000-share base position at real market price ${spot:.2f}",
                    },
                    {
                        "date": "2026-10-14 09:31 ET",
                        "action": f"SELL TO OPEN (2W {int(live_state['target_call_delta']*100)}Δ CALL)",
                        "instrument": call_sym,
                        "qty": -10,
                        "price": call_mid,
                        "cash_flow": f"+${call_prem_total:,.2f}",
                        "notes": f"Real chain quote: Bid ${call_bid:.2f} / Ask ${call_ask:.2f} / Last ${call_last:.2f} (Delta {call_delta:+.3f})",
                    },
                    {
                        "date": "2026-10-14 09:31 ET",
                        "action": "BUY MARKET DRIP SHARES",
                        "instrument": "NVDA Common Stock",
                        "qty": call_drip_shares,
                        "price": spot,
                        "cash_flow": f"-${call_prem_total:,.2f}",
                        "notes": f"Immediate reinvestment of ${call_prem_total:,.2f} accrued call premium @ real spot ${spot:.2f}",
                    },
                ],
            },
        },
    }


def _sync_files_to_onedrive() -> None:
    """Mirrors the persistent portfolio JSON and CSV transaction/daily logs to the OneDrive and Documents workspaces."""
    for dest in [ONEDRIVE_DATA_DIR, DOCS_DATA_DIR]:
        try:
            dest.mkdir(parents=True, exist_ok=True)
            for fpath in [PORTFOLIO_FILE, TRANSACTIONS_CSV, DAILY_LOG_CSV]:
                if fpath.exists():
                    shutil.copy2(fpath, dest / fpath.name)
        except Exception:
            pass


def export_transactions_csv(pf: dict) -> pd.DataFrame:
    """Exports all executed transactions across both tracks to data/nvda_wheel_transactions.csv."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for track_key, track_obj in pf.get("tracks", {}).items():
        track_label = "Track A (Buy & Hold 1,000 Shares)" if "track_a" in track_key else "Track B (Current 3-SMA Strategy)"
        for entry in track_obj.get("ledger", []):
            rows.append({
                "date_et": entry.get("date", ""),
                "track": track_label,
                "action": entry.get("action", ""),
                "instrument": entry.get("instrument", ""),
                "qty": entry.get("qty", 0),
                "execution_price": round(float(entry.get("price", 0.0)), 4),
                "cash_flow": entry.get("cash_flow", ""),
                "core_shares": track_obj.get("core_shares", 0.0),
                "drip_shares_cum": track_obj.get("drip_shares", 0.0),
                "notes": entry.get("notes", ""),
            })
    df_tx = pd.DataFrame(rows)
    df_tx.to_csv(TRANSACTIONS_CSV, index=False)
    _sync_files_to_onedrive()
    return df_tx


def save_portfolio(pf: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PORTFOLIO_FILE.write_text(json.dumps(pf, indent=2), encoding="utf-8")
    export_transactions_csv(pf)
    _sync_files_to_onedrive()


def update_daily_mark_to_market(pf: dict, live: dict) -> pd.DataFrame:
    """Updates portfolio live mark-to-market snapshot and appends/updates today's row in data/nvda_wheel_daily_log.csv."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    spot = float(live["spot"])
    all_opts = pd.concat([live["puts_1w"], live["calls_2w"]], ignore_index=True)
    now_str = datetime.now(zoneinfo.ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S ET")
    today_str = live["last_date"]

    mtm_summary = {}
    for t_key, t_obj in pf["tracks"].items():
        opt_pos = t_obj["option_position"]
        if int(opt_pos.get("contracts", 0)) == 0 or opt_pos.get("type", "NONE") == "NONE":
            curr_mid = 0.0
            curr_bid = 0.0
            curr_ask = 0.0
            curr_last = 0.0
            curr_delta = 0.0
        else:
            match_opt = all_opts[all_opts["contractSymbol"] == opt_pos["symbol"]]
            if not match_opt.empty:
                curr_mid = float(match_opt.iloc[0]["mid"])
                curr_bid = float(match_opt.iloc[0]["bid"])
                curr_ask = float(match_opt.iloc[0]["ask"])
                curr_last = float(match_opt.iloc[0]["lastPrice"])
                curr_delta = float(match_opt.iloc[0]["delta"])
            else:
                try:
                    k_opt = float(opt_pos.get("strike", spot))
                    exp_dt_opt = pd.to_datetime(opt_pos.get("expiration", today_str))
                    dte_opt = max(1, (exp_dt_opt - pd.to_datetime(today_str)).days)
                    T_opt = dte_opt / 365.0
                    iv_opt = max(0.25, float(live.get("rv30", 40.0)) / 100.0)
                    kind_opt = str(opt_pos.get("type", "CALL")).upper()
                    bs_px = _bs_call(spot, k_opt, T_opt, 0.0435, iv_opt) if kind_opt == "CALL" else _bs_put(spot, k_opt, T_opt, 0.0435, iv_opt)
                    curr_mid = round(max(0.02, float(bs_px)), 2)
                    curr_bid = round(max(0.01, curr_mid * 0.95), 2)
                    curr_ask = round(curr_mid * 1.05, 2)
                    curr_last = curr_mid
                    curr_delta = round(float(_bs_delta(spot, k_opt, T_opt, 0.0435, iv_opt, kind_opt)), 3)
                except Exception:
                    curr_mid = float(opt_pos["entry_price"])
                    curr_bid = float(opt_pos["bid_at_entry"])
                    curr_ask = float(opt_pos["ask_at_entry"])
                    curr_last = float(opt_pos.get("last_at_entry", curr_mid))
                    curr_delta = float(opt_pos["delta_at_entry"])

        tot_sh = float(t_obj["core_shares"]) + float(t_obj["drip_shares"])
        sh_val = tot_sh * spot
        opt_liab = abs(int(opt_pos["contracts"])) * 100 * curr_mid
        cash_col = float(t_obj["cash_collateral"])
        net_liq = cash_col + sh_val - opt_liab
        init_cap = float(t_obj["initial_capital"])
        open_pnl = net_liq - init_cap
        opt_pnl = (float(opt_pos["entry_price"]) - curr_mid) * abs(int(opt_pos["contracts"])) * 100
        stk_pnl = tot_sh * (spot - float(t_obj["entry_spot"]))

        # Store latest live mark inside the portfolio JSON itself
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
        mtm_summary[t_key] = t_obj["live_mtm"]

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
        "nvda_spot": round(spot, 2),
        "day_chg_pct": round(live["day_chg_pct"], 2),
        "sma10": round(live["sma10"], 2),
        "sma30": round(live["sma30"], 2),
        "sma100": round(live["sma100"], 2),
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

    if DAILY_LOG_CSV.exists():
        try:
            df_log = pd.read_csv(DAILY_LOG_CSV)
            # Keep historical rows and update or append today's snapshot
            df_log = pd.concat([df_log, pd.DataFrame([new_row])], ignore_index=True)
            # Deduplicate if same minute, but keep distinct morning/closing checks
            df_log = df_log.drop_duplicates(subset=["date", "nvda_spot", "track_a_opt_mark", "track_b_opt_mark"], keep="last").tail(200)
        except Exception:
            df_log = pd.DataFrame([new_row])
    else:
        df_log = pd.DataFrame([new_row])

    df_log.to_csv(DAILY_LOG_CSV, index=False)
    _sync_files_to_onedrive()
    return df_log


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


def get_nvda_intraday_execution_window(sim_window_override: str = None) -> dict:
    """Evaluates the active ET trading window under the institutional Day 3 Rule of Thumb for NVDA:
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
                "guidance": "Day 3 trend established. Optimal window to write covered calls at peak daily highs.",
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


def get_nvda_earnings_lifecycle_phase(today_dt: datetime = None) -> dict:
    """Detects whether NVDA is currently in Pre-Earnings Blackout, Post-Earnings Reaction, or Normal Trading Cycle."""
    if today_dt is None:
        today_dt = datetime.now()

    next_earn_str = "2026-11-17"
    next_earn_dt = datetime.strptime(next_earn_str, "%Y-%m-%d")
    days_to_earn = (next_earn_dt.date() - today_dt.date()).days

    if 0 <= days_to_earn <= 7:
        return {
            "id": "PRE_EARNINGS_BLACKOUT",
            "name": f"🚫 Pre-Earnings Blackout ({days_to_earn}d to Nov 17 Earnings)",
            "badge": "badge-warn",
            "desc": "Do not sell options spanning Nov 17 earnings. Keep shares 100% uncapped through print!",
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
            "desc": "Reaction digesting. Confirming new 3-MA trend and preparing Day 3 execution.",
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
            "name": f"⚡ Standard 3-MA Cycle ({days_to_earn}d to Nov 17 Earnings)",
            "badge": "badge-bull",
            "desc": "Standard 3-MA regime option writing active outside earnings blackout window.",
            "days_to_earn": days_to_earn
        }


def auto_rebalance_on_expiry_and_rules(pf: dict, live_state: dict, force_expiry: bool = False, sim_window_override: str = None) -> dict:
    """Automatically evaluates open NVDA options on Track B (Current Strategy), detects expiration / assignment, and rolls
    according to the Day 3 Rule of Thumb and Earnings Blackout rules. Track A (Buy & Hold 1,000 Shares) remains 100% passive.
    """
    spot = float(live_state["spot"])
    active_track_key = "track_b_call_start"
    if active_track_key not in pf["tracks"]:
        active_track_key = list(pf["tracks"].keys())[-1]

    active_track = pf["tracks"][active_track_key]
    opt_pos = active_track["option_position"]

    today_str = datetime.now(zoneinfo.ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    exp_str = opt_pos.get("expiration", "2026-10-21")
    has_active_contract = (
        opt_pos.get("symbol") not in ("NONE", "NONE_WATERFALL_SNIPE", "", "NO_CALL_PRE_EARNINGS", None)
        and abs(int(opt_pos.get("contracts", 0))) > 0
    )
    entry_opt_px = float(opt_pos.get("entry_price", 0.0) or 0.0)
    live_opt_px = float(opt_pos.get("live_mark_mid", entry_opt_px) or entry_opt_px)
    hit_90pct_tp = has_active_contract and entry_opt_px >= 0.25 and live_opt_px <= (entry_opt_px * 0.15)
    is_expired = (today_str >= exp_str) or force_expiry or (not has_active_contract) or hit_90pct_tp

    window_info = get_nvda_intraday_execution_window(sim_window_override)
    earn_info = get_nvda_earnings_lifecycle_phase()
    log_msgs = []

    if has_active_contract and not is_expired:
        return {
            "status": "NOT_EXPIRED",
            "message": f"Active contract {opt_pos['symbol']} expires on {exp_str} (holds until expiry).",
            "window_info": window_info,
            "earn_info": earn_info
        }

    opt_type = opt_pos.get("type", "PUT")
    strike = float(opt_pos.get("strike", 232.5))
    now_str = datetime.now(zoneinfo.ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M ET")

    # 1. Resolve Expiration or 90% Take-Profit Early Close Settlement
    if has_active_contract and hit_90pct_tp and (today_str < exp_str):
        btc_cost = round(10 * 100 * live_opt_px, 2)
        net_gain = round(10 * 100 * (entry_opt_px - live_opt_px), 2)
        active_track["ledger"].append({
            "date": now_str,
            "action": f"BUY TO CLOSE ({opt_type} · 90% PROFIT TARGET HIT)",
            "instrument": opt_pos["symbol"],
            "qty": 10,
            "price": live_opt_px,
            "cash_flow": f"-${btc_cost:,.2f}",
            "notes": f"Closed {opt_pos['symbol']} early at ${live_opt_px:.2f} vs ${entry_opt_px:.2f} entry (+${net_gain:,.2f} / +{((entry_opt_px-live_opt_px)/entry_opt_px)*100:.1f}% realized profit). Rolling into fresh cycle."
        })
        log_msgs.append(f"Closed {opt_pos['symbol']} early at ${live_opt_px:.2f} (+${net_gain:,.2f} realized profit) and synced to ledger.")
    elif has_active_contract:
        if opt_type == "PUT":
            if spot < strike:
                # Put is ITM: ASSIGNED!
                cash_spent = 1000.0 * strike
                active_track["core_shares"] = float(active_track["core_shares"]) + 1000.0
                active_track["cash_collateral"] = max(0.0, float(active_track["cash_collateral"]) - cash_spent)
                active_track["phase"] = "COVERED CALL (1,000 Core Shares Assigned)"
                active_track["ledger"].append({
                    "date": now_str,
                    "action": "ASSIGNED ON SHORT PUT",
                    "instrument": "NVDA Common Stock",
                    "qty": 1000.0,
                    "price": strike,
                    "cash_flow": f"-${cash_spent:,.2f}",
                    "notes": f"Spot (${spot:.2f}) < Strike (${strike:.2f}). Cash collateral assigned into 1,000 NVDA shares @ ${strike:.2f}."
                })
                log_msgs.append(f"Assigned on {opt_pos['symbol']} @ ${strike:.2f}! Acquired 1,000 NVDA shares.")
            else:
                # 1W Put Expired OTM: Master Blueprint Breakout Conversion Rule!
                # Keep 100% of put premium (already DRIPed) and convert unlocked cash collateral into shares to eliminate upside lag!
                collateral = float(active_track["cash_collateral"])
                conv_shares = round(collateral / spot, 4) if spot > 0 else 1000.0
                active_track["core_shares"] = float(active_track["core_shares"]) + conv_shares
                active_track["cash_collateral"] = 0.0
                active_track["phase"] = "COVERED CALL (Breakout Converted from Cash Collateral)"
                active_track["ledger"].append({
                    "date": now_str,
                    "action": "1W PUT BREAKOUT SHARE CONVERSION",
                    "instrument": "NVDA Common Stock",
                    "qty": conv_shares,
                    "price": spot,
                    "cash_flow": f"-${collateral:,.2f}",
                    "notes": f"Spot (${spot:.2f}) >= Put Strike (${strike:.2f}). Kept 100% put premium; converted ${collateral:,.2f} cash collateral into +{conv_shares:,.4f} shares to prevent upside lag."
                })
                log_msgs.append(f"{opt_pos['symbol']} expired unassigned. Executed 1W Put Breakout Conversion: converted cash into +{conv_shares:,.4f} NVDA shares @ ${spot:.2f}.")
        else:
            # Covered Call
            if spot > strike:
                cash_received = 1000.0 * strike
                active_track["core_shares"] = max(0.0, float(active_track["core_shares"]) - 1000.0)
                active_track["cash_collateral"] = float(active_track["cash_collateral"]) + cash_received
                
                # Master Blueprint 3-Factor Downturn Trap Separator
                is_trap = bool(live_state.get("is_downturn_trap", False))
                if is_trap:
                    arm_p = round(spot * 0.94, 2)
                    deep_p = round(spot * 0.88, 2)
                    active_track["phase"] = "WATERFALL SNIPER ARMED (Arm -6.0% / Deep -12.0%)"
                    active_track["waterfall_ref_spot"] = spot
                    active_track["waterfall_arm_px"] = arm_p
                    active_track["waterfall_deep_px"] = deep_p
                    active_track["ledger"].append({
                        "date": now_str,
                        "action": "CALLED AWAY -> ARMED WATERFALL SNIPER",
                        "instrument": "NVDA Cash Collateral",
                        "qty": -1000.0,
                        "price": strike,
                        "cash_flow": f"+${cash_received:,.2f}",
                        "notes": f"Spot (${spot:.2f}) > Strike (${strike:.2f}). 3-Factor Downturn Trap detected ({live_state.get('trap_reason', '')}). Holding 100% cash; armed Trailing Waterfall Sniper (Arm ${arm_p:.2f} / Deep ${deep_p:.2f})."
                    })
                    log_msgs.append(f"Shares called away @ ${strike:.2f}. Downturn Trap detected: holding cash and armed Trailing Waterfall Sniper (Arm ${arm_p:.2f} / Deep ${deep_p:.2f}).")
                else:
                    active_track["phase"] = "CASH SECURED PUT (1W 70Δ Put Boost + Convert)"
                    active_track["ledger"].append({
                        "date": now_str,
                        "action": "CALLED AWAY ON SHORT CALL",
                        "instrument": "NVDA Common Stock",
                        "qty": -1000.0,
                        "price": strike,
                        "cash_flow": f"+${cash_received:,.2f}",
                        "notes": f"Spot (${spot:.2f}) > Strike (${strike:.2f}). True Institutional Breakout confirmed ({live_state.get('trap_reason', '')}). Ready for 1W 70Δ Put Boost + Convert."
                    })
                    log_msgs.append(f"Shares called away @ ${strike:.2f}. Breakout confirmed: rolling into 1W 70Δ Put Boost + Convert.")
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
            "instrument": "NVDA Common Stock",
            "qty": 0,
            "price": spot,
            "cash_flow": "$0.00",
            "notes": "Pre-Earnings Blackout active ahead of Nov 17 earnings. Paused call writing to hold shares 100% uncapped."
        })
        save_portfolio(pf)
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
        fill_px = float(rec_c.get("mid", 1.04))
        k_val = float(rec_c.get("strike", 235.0))
        sym_val = str(rec_c.get("contractSymbol", f"NVDA261113C00235000"))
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
            "expiration": str(rec_c.get("expiration", live_state.get("exp_2w", "2026-11-13"))),
            "entry_price": fill_px,
            "bid_at_entry": float(rec_c.get("bid", fill_px)),
            "ask_at_entry": float(rec_c.get("ask", fill_px)),
            "last_at_entry": float(rec_c.get("lastPrice", fill_px)),
            "delta_at_entry": float(rec_c.get("delta", live_state.get("target_call_delta", 0.15))),
            "gross_premium": prem_tot,
            "live_mark_mid": fill_px,
            "live_mark_bid": float(rec_c.get("bid", fill_px)),
            "live_mark_ask": float(rec_c.get("ask", fill_px)),
            "live_mark_last": float(rec_c.get("lastPrice", fill_px)),
            "live_mark_delta": float(rec_c.get("delta", 0.15)),
        }
        active_track["ledger"].append({
            "date": now_str,
            "action": "SELL TO OPEN (CALL)",
            "instrument": sym_val,
            "qty": -10,
            "price": fill_px,
            "cash_flow": f"+${prem_tot:,.2f}",
            "notes": f"Executed under {live_state.get('regime_name', 'Regime 3')} @ ${fill_px:.2f} (Strike ${k_val:.1f}, Exp {rec_c.get('expiration', '2026-11-13')}). Delta {rec_c.get('delta', 0.15):.2f}."
        })
        active_track["ledger"].append({
            "date": now_str,
            "action": "BUY MARKET DRIP SHARES",
            "instrument": "NVDA Common Stock",
            "qty": drip_add,
            "price": spot,
            "cash_flow": f"-${prem_tot:,.2f}",
            "notes": f"Immediate reinvestment: 100% of ${prem_tot:,.2f} call premium reinvested into +{drip_add:.4f} NVDA shares @ ${spot:.2f}."
        })
        log_msgs.append(f"Automated Roll: Sold 10x {sym_val} @ ${fill_px:.2f} (+${prem_tot:,.2f}) and DRIPed +{drip_add:.4f} shares.")
    else:
        # In cash: Check if Waterfall Sniper is actively armed
        if "WATERFALL SNIPER ARMED" in str(active_track.get("phase", "")):
            arm_p = float(active_track.get("waterfall_arm_px", spot * 0.94))
            deep_p = float(active_track.get("waterfall_deep_px", spot * 0.88))
            if spot <= arm_p:
                cash_avail = float(active_track["cash_collateral"])
                fill_px = min(spot, arm_p)
                bought_sh = round(cash_avail / fill_px, 4) if fill_px > 0 else 1000.0
                active_track["core_shares"] = float(active_track["core_shares"]) + bought_sh
                active_track["cash_collateral"] = 0.0
                active_track["phase"] = "COVERED CALL (Re-entered via Waterfall Sniper)"
                active_track["option_position"] = {
                    "symbol": "NONE_WATERFALL_SNIPE",
                    "type": "NONE",
                    "side": "NONE",
                    "contracts": 0,
                    "strike": 0.0,
                    "expiration": "N/A",
                    "entry_price": 0.0,
                    "bid_at_entry": 0.0,
                    "ask_at_entry": 0.0,
                    "last_at_entry": 0.0,
                    "delta_at_entry": 0.0,
                    "gross_premium": 0.0,
                }
                active_track["ledger"].append({
                    "date": now_str,
                    "action": "WATERFALL SNIPER REBUY EXECUTED",
                    "instrument": "NVDA Common Stock",
                    "qty": bought_sh,
                    "price": fill_px,
                    "cash_flow": f"-${cash_avail:,.2f}",
                    "notes": f"Spot (${spot:.2f}) <= Arm Trigger (${arm_p:.2f}). Rebought +{bought_sh:,.4f} shares at discount from exit reference (${active_track.get('waterfall_ref_spot', spot):.2f})."
                })
                log_msgs.append(f"🎯 Trailing Waterfall Sniper executed: bought +{bought_sh:,.4f} shares @ ${fill_px:.2f} (discount fill!).")
                save_portfolio(pf)
                return {
                    "status": "WATERFALL_SNIPED",
                    "message": f"🎯 Trailing Waterfall Sniper executed! Acquired +{bought_sh:,.4f} NVDA shares @ ${fill_px:.2f}.",
                    "log_msgs": log_msgs,
                    "window_info": window_info,
                    "earn_info": earn_info
                }
            else:
                return {
                    "status": "WATERFALL_WAITING",
                    "message": f"🌊 Trailing Waterfall Sniper armed: Spot (${spot:.2f}) > Arm Trigger (${arm_p:.2f}). Holding cash in money-market yield.",
                    "log_msgs": log_msgs,
                    "window_info": window_info,
                    "earn_info": earn_info
                }

        # Otherwise Branch A: Target Put Entry
        if window_info["id"] == "OPENING_NO_TRADE":
            return {
                "status": "BLOCKED_OPENING_AUCTION",
                "message": "🚫 09:30–10:00 ET Opening Auction blocked. Awaiting 10:15 Late Morning window to write put.",
                "log_msgs": log_msgs,
                "window_info": window_info,
                "earn_info": earn_info
            }

        rec_p = live_state.get("further_itm_put", live_state.get("nearest_itm_put", {}))
        fill_px = float(rec_p.get("mid", 6.50))
        k_val = float(rec_p.get("strike", spot + 4.0))
        sym_val = str(rec_p.get("contractSymbol", f"NVDA_PUT_{k_val:.0f}"))
        prem_tot = 10 * 100 * fill_px
        drip_add = round(prem_tot / spot, 4) if spot > 0 else 0.0

        active_track["cash_collateral"] = round(1000.0 * k_val, 2)
        active_track["drip_shares"] = round(float(active_track["drip_shares"]) + drip_add, 4)
        active_track["option_position"] = {
            "symbol": sym_val,
            "type": "PUT",
            "side": "SHORT",
            "contracts": -10,
            "strike": k_val,
            "expiration": str(rec_p.get("expiration", live_state["exp_1w"])),
            "entry_price": fill_px,
            "bid_at_entry": float(rec_p.get("bid", fill_px)),
            "ask_at_entry": float(rec_p.get("ask", fill_px)),
            "last_at_entry": float(rec_p.get("lastPrice", fill_px)),
            "delta_at_entry": float(rec_p.get("delta", -0.63)),
            "gross_premium": prem_tot
        }
        active_track["ledger"].append({
            "date": now_str,
            "action": "AUTO-ROLL CASH-SECURED PUT (LATE MORNING)",
            "instrument": sym_val,
            "qty": -10,
            "price": fill_px,
            "cash_flow": f"+${prem_tot:,.2f}",
            "notes": f"Executed in {window_info['name']} @ ${fill_px:.2f} (Strike ${k_val:.1f}). Reinvested 100% premium into +{drip_add:.4f} DRIP shares."
        })
        log_msgs.append(f"Automated Roll: Sold 10x {sym_val} @ ${fill_px:.2f} (+${prem_tot:,.2f}) and DRIPed +{drip_add:.4f} shares.")

    save_portfolio(pf)
    return {
        "status": "REBALANCED",
        "message": "Automated expiry & Day-3 rule roll completed successfully.",
        "log_msgs": log_msgs,
        "window_info": window_info,
        "earn_info": earn_info
    }


def render_nvda_wheel_tab() -> None:
    """Renders the full NVDA 3-MA Adaptive Wheel Desk inside the Streamlit application."""
    with st.spinner("Fetching live NVDA market state & real Yahoo Finance option chains..."):
        live = fetch_nvda_live_state()
        pf = load_or_init_portfolio(live)
        df_daily_log = update_daily_mark_to_market(pf, live)
        reb_res = auto_rebalance_on_expiry_and_rules(pf, live)
        if reb_res.get("status") == "REBALANCED":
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

    # ---------------- 1. TOP LIVE NVDA STATE & REGIME BANNER ----------------
    secular_floor_pill = "badge-bull" if spot > live['sma100'] else "badge-bear"
    secular_floor_txt = "Secular Bull (>SMA100: Unconstrained AI Run)" if spot > live['sma100'] else f"Secular Floor Breach (Spot <= SMA100 ${live['sma100']:.2f})"
    st.markdown(f"""
    <div style="background:linear-gradient(90deg, #0f172a 0%, #111827 100%); border:1px solid #10b981; border-radius:10px; padding:16px 20px; margin-bottom:14px;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
            <div>
                <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
                    <span style="font-size:1.45rem; font-weight:800; color:#f8fafc;">🟢 NVIDIA (NVDA) — Master Quantitative Wheel Desk</span>
                    <span class="badge-pill {live['badge_class']}">{live['regime_name']}</span>
                    <span class="badge-pill {secular_floor_pill}">{secular_floor_txt}</span>
                    <span class="badge-pill badge-info">🔮 M2 Skew: {live.get('m2_skew', 1.0):.2f} ({live.get('m2_verdict', 'TRANSITIONAL')})</span>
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
            tb_cagr_disp = "+75.2% (5Y)"
    except Exception:
        tb_cagr_disp = "+75.2% (5Y)"

    b_col1, b_col2, b_col3 = st.columns([1.35, 1.35, 1.30])

    with b_col1:
        st.markdown(f"""
        <div style="background:#111622; border:1px solid #1e293b; border-radius:8px; padding:10px 14px; min-height:120px;">
            <div style="color:#94a3b8; font-size:0.75rem; font-weight:700; text-transform:uppercase; margin-bottom:5px; letter-spacing:0.5px;">
                📊 Spot &amp; Technical Levels
            </div>
            <div style="font-size:0.80rem; color:#cbd5e1; line-height:1.55; font-family:monospace;">
                <div><b>Spot:</b> <span style="color:#f8fafc; font-weight:700;">${spot:.2f}</span> &nbsp;|&nbsp; <b>Prev Close:</b> ${live['prev_close']:.2f} <span style="color:{chg_color};">({live['day_chg_pct']:+.2f}%)</span></div>
                <div><b>SMA(10):</b> ${live['sma10']:.2f} <span style="color:{'#10b981' if spot > live['sma10'] else '#f59e0b'};">({((spot/live['sma10'])-1)*100:+.2f}%)</span> &nbsp;|&nbsp; <b>SMA(30):</b> ${live['sma30']:.2f} <span style="color:{'#10b981' if spot > live['sma30'] else '#f59e0b'};">({((spot/live['sma30'])-1)*100:+.2f}%)</span></div>
                <div><b>SMA(100) Floor:</b> ${live['sma100']:.2f} <span style="color:{'#10b981' if spot > live['sma100'] else '#ef4444'};">({((spot/live['sma100'])-1)*100:+.2f}%)</span></div>
                <div><b>RSI(14):</b> {live['rsi14']:.1f} &nbsp;|&nbsp; <b>30D Realized Vol:</b> {live['rv30']:.1f}%</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with b_col2:
        st.markdown(f"""
        <div style="background:#111622; border:1px solid #1e293b; border-left:3px solid #38bdf8; border-radius:8px; padding:10px 14px; min-height:120px;">
            <div style="color:#94a3b8; font-size:0.75rem; font-weight:700; text-transform:uppercase; margin-bottom:5px; letter-spacing:0.5px;">
                🎯 Active Directives (Call &amp; Put Rules)
            </div>
            <div style="font-size:0.80rem; color:#cbd5e1; line-height:1.55;">
                <div>
                    <b style="color:#38bdf8;">📤 Today's Call Rule:</b> 
                    <span style="font-family:monospace; color:#f8fafc; font-weight:700;">{int(live['target_call_delta']*100)}Δ Call</span>
                    <span style="color:#94a3b8; font-size:0.74rem;">({live.get('r_call_label', live['rec_call_active'])})</span>
                </div>
                <div style="margin-top:4px;">
                    <b style="color:#10b981;">📥 Put Rule (If in Cash):</b> 
                    <span style="font-family:monospace; color:#f8fafc; font-weight:700;">{live.get('put_rule_label', '70Δ Put Boost')}</span>
                    <div style="color:#94a3b8; font-size:0.74rem;">{'+2 Strikes ITM + Friday 1W Convert to Shares' if not live.get('is_downturn_trap') else 'Hold Cash &amp; Snipe Waterfall -6%/-12%'}</div>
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
                    <span style="color:#94a3b8; font-size:0.74rem;">5Y Strat: 75.2%</span>
                </div>
                <div style="font-size:0.74rem; color:#94a3b8;">Shares: {tb_sh_tot:,.2f} sh (Alpha vs B&amp;H: ${tb_alpha:+,.0f} | <span style="color:#10b981; font-weight:700;">{tb_alpha_pct:+.2f}%</span>)</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ---------------- 2. DAILY ACTIONABLE RECOMMENDATIONS (REAL QUOTES) ----------------
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    st.markdown("### 🎯 Today's Actionable Recommendations (Master Multi-Factor + Trailing Waterfall Sniper & 1W Put Convert)")

    col_put, col_call = st.columns(2)

    # --- LEFT BOX: IF IN CASH (1W PUT ENTRY / WATERFALL SNIPER) ---
    p_boost = live.get("put_boost_70d", live["further_itm_put"])
    p_itm = live["further_itm_put"]
    p_near = live["nearest_itm_put"]
    p_atm = live["atm_put"]

    def _put_row_html(label: str, row_d: dict, is_primary: bool = False) -> str:
        k_v = float(row_d.get("strike", 0))
        exp_v = row_d.get("expiration", live["exp_1w"])
        mid_v = float(row_d.get("mid", 0))
        bid_v = float(row_d.get("bid", 0))
        ask_v = float(row_d.get("ask", 0))
        prob_5y = float(row_d.get("assign_prob_5y", 50.0))
        prob_reg = float(row_d.get("assign_prob_reg", prob_5y))
        prem_v = 10 * 100 * mid_v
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

    put_rows_html = (
        _put_row_html("+2 ITM Boost (~70Δ)", p_boost, True)
        + _put_row_html("+1 ITM Base (~60Δ)", p_itm, False)
        + _put_row_html("Nearest ITM (~55Δ)", p_near, False)
        + _put_row_html("Nearest ATM (~50Δ)", p_atm, False)
    )

    trap_active = bool(live.get("is_downturn_trap", False))
    trap_badge = "🌊 TRAP ARMED: HOLD CASH & SNIPE -6%/-12%" if trap_active else "🚀 BREAKOUT: SELL 1W PUT + CONVERT"
    trap_color = "#f59e0b" if trap_active else "#10b981"

    with col_put:
        st.markdown(f"""
<div style="background:#111622; border:1px solid #10b981; border-radius:8px; padding:10px 10px; margin-bottom:10px; min-height:280px; box-sizing:border-box;">
<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; flex-wrap:wrap; gap:8px;">
<span style="font-size:0.82rem; font-weight:700; color:#10b981;">📥 IF IN CASH (PHASE 1: WATERFALL SNIPER + 1W PUT ENTRY)</span>
<span class="badge-pill badge-bull">Exp: {live['exp_1w']} ({live['dte_1w']}d)</span>
</div>
<div style="background:#0f172a; border:1px solid #1e293b; border-left:3px solid {trap_color}; border-radius:6px; padding:4px 6px; margin-bottom:8px; font-size:0.71rem; color:#cbd5e1; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">
<div>
<b>Branch:</b> <span style="color:{trap_color}; font-weight:700;">{trap_badge}</span> &nbsp;|&nbsp; 
<span style="color:#38bdf8;"><b>Waterfall:</b> Arm <code>-6% (${live.get('waterfall_arm_px', spot*0.94):.2f})</code> &nbsp;|&nbsp; Panic <code>-12% (${live.get('waterfall_deep_px', spot*0.88):.2f})</code></span>
</div>
<div style="color:#10b981;">
<b>Rule:</b> {live.get('put_rule_label', '70Δ Put Boost')} (Convert Friday if unassigned)
</div>
</div>
<div style="font-size:0.70rem; font-weight:700; color:#94a3b8; margin-bottom:4px; text-transform:uppercase; letter-spacing:0.4px;">
Options to Sell (10 Contracts = 1,000 Shares)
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
        c_50 = calls_2w.iloc[(calls_2w["delta"] - 0.50).abs().argsort()[:1]].iloc[0].to_dict()
    else:
        c_30 = c_target
        c_10 = c_target
        c_50 = c_target

    def _call_row_html(label: str, row_d: dict, is_primary: bool = False) -> str:
        k_v = float(row_d.get("strike", 0))
        exp_v = row_d.get("expiration", live["exp_2w"])
        mid_v = float(row_d.get("mid", 0))
        bid_v = float(row_d.get("bid", 0))
        ask_v = float(row_d.get("ask", 0))
        prob_5y = float(row_d.get("assign_prob_5y", 30.0))
        prob_reg = float(row_d.get("assign_prob_reg", prob_5y))
        prem_v = 10 * 100 * mid_v
        sh_v = prem_v / spot if spot > 0 else 0
        bg = "background:rgba(56,189,248,0.12); font-weight:700;" if is_primary else ""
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
        + _call_row_html("Standard Cruise (~30Δ)", c_30, False)
        + _call_row_html("OTM Runner (~10Δ)", c_10, False)
        + _call_row_html("ATM Call (~50Δ)", c_50, False)
    )

    with col_call:
        st.markdown(f"""
<div style="background:#111622; border:1px solid #38bdf8; border-radius:8px; padding:10px 10px; margin-bottom:10px; min-height:280px; box-sizing:border-box;">
<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; flex-wrap:wrap; gap:8px;">
<span style="font-size:0.82rem; font-weight:700; color:#38bdf8;">📤 IF HOLDING STOCKS (PHASE 2: GROWTH-CALIBRATED 2W CALL)</span>
<span class="badge-pill badge-info">Exp: {live['exp_2w']} ({live['dte_2w']}d)</span>
</div>
<div style="background:#0f172a; border:1px solid #1e293b; border-left:3px solid #38bdf8; border-radius:6px; padding:4px 6px; margin-bottom:8px; font-size:0.71rem; color:#cbd5e1; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">
<div>
<b>Directive:</b> <span style="color:#38bdf8; font-weight:700;">{live.get('r_call_label', '20Δ Active Call')}</span> &nbsp;|&nbsp; 
<span><b>Target:</b> <code>{int(live['target_call_delta']*100)}Δ Call</code></span>
</div>
<div style="color:#10b981;">
<b>Macro Floor:</b> Bounce Odds 70.5% (Spot > SMA100)
</div>
</div>
<div style="font-size:0.70rem; font-weight:700; color:#94a3b8; margin-bottom:4px; text-transform:uppercase; letter-spacing:0.4px;">
Options to Sell (10 Contracts = 1,000 Shares)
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
    fc_path = DATA_DIR / "nvda_2week_forecast.json"
    if fc_path.exists():
        try:
            fc_data = json.loads(fc_path.read_text(encoding="utf-8"))
            raw_fc_rows = fc_data.get("forecast", [])
            diag = fc_data.get("diagnostics", {})
            base_fc_spot = float(fc_data.get("spot", spot))
            scale_f = (spot / base_fc_spot) if base_fc_spot > 0 else 1.0

            # Dynamically re-anchor look-forward dollar levels to live NVDA spot so the table never goes stale intraday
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
                hdr_c1, hdr_c2 = st.columns([2.8, 1.2])
                with hdr_c1:
                    st.markdown(f"### 🔮 10-Year Retrained 2-Week (10-Trading-Day) Price Forecast (Auto-Anchored to Live ${spot:.2f})")
                with hdr_c2:
                    if st.button("🔄 Recalculate Forecast Cone & Table", width="stretch", key="nvda_recalc_fc_btn"):
                        import subprocess, sys
                        script_p = PROJECT_ROOT / "scripts" / "refresh_daily_forecasts_and_cones.py"
                        if script_p.exists():
                            with st.spinner("Recalculating 10-day look-forward forecast cone & conformal quantiles..."):
                                subprocess.run([sys.executable, str(script_p), "--force", "--symbol", "NVDA"], cwd=str(PROJECT_ROOT), timeout=60)
                                _sync_files_to_onedrive()
                                st.rerun()
                    st.caption("📅 Auto-Refreshes daily at 16:05 ET after market close.")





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
                        fill="toself", fillcolor="rgba(56, 189, 248, 0.12)",
                        line=dict(color="rgba(255,255,255,0)"), name="80% Cone (Q10–Q90)"
                    ))
                    fig_fc.add_trace(go.Scatter(
                        x=f_dates + f_dates[::-1], y=f_q75 + f_q25[::-1],
                        fill="toself", fillcolor="rgba(16, 185, 129, 0.22)",
                        line=dict(color="rgba(255,255,255,0)"), name="50% Core Cone (Q25–Q75)"
                    ))
                    fig_fc.add_trace(go.Scatter(
                        x=h_dates, y=h_closes, mode="lines+markers",
                        line=dict(color="#f8fafc", width=2.5), marker=dict(size=4), name="NVDA Historical Close"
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
                        title=dict(text="NVDA 2-Week (10-Trading-Day) Price Forecast Cone", font=dict(color="#f8fafc", size=14), x=0.01, y=0.97),
                        template="plotly_dark",
                        paper_bgcolor="#0b0e14",
                        plot_bgcolor="#0b0e14",
                        height=400,
                        margin=dict(l=15, r=15, t=78, b=15),
                        yaxis=dict(title="NVDA Price ($)", tickprefix="$", gridcolor="#1e293b", tickfont=dict(color="#cbd5e1")),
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
        st.markdown("### 📈 Actual Live Equity Curve & Executed Trade Ledger (Oct 14, 2026 Start → Present)")
    with col_btn:
        if st.button("🔄 Refresh Live Mark-to-Market", width="stretch", key="nvda_refresh_mtm_btn"):
            fetch_nvda_live_state.clear()
            fetch_5y_equity_curves.clear()
            st.rerun()

    def _render_recent_trades_box_html(df_tx: pd.DataFrame, max_items: int = 10) -> str:
        """Renders a sleek, high-density dark card container listing executed trade logs without indentation bugs."""
        if df_tx is None or df_tx.empty:
            if TRANSACTIONS_CSV.exists():
                try:
                    df_tx = pd.read_csv(TRANSACTIONS_CSV)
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
        if DAILY_LOG_CSV.exists():
            try:
                log_df = pd.read_csv(DAILY_LOG_CSV)
                if not log_df.empty:
                    log_time = pd.to_datetime(log_df["updated_at_et"].astype(str).str.replace(" ET", "", regex=False), format="mixed", errors="coerce")

                    y_a = pd.to_numeric(log_df["track_a_net_liq"], errors="coerce").dropna()
                    y_b = pd.to_numeric(log_df["track_b_net_liq"], errors="coerce").dropna()
                    all_y = pd.concat([y_a, y_b])
                    if not all_y.empty:
                        ymin, ymax = float(all_y.min()), float(all_y.max())
                        pad = max((ymax - ymin) * 0.05, 200.0)
                        y_bounds = [ymin - pad, ymax + pad]
                    else:
                        y_bounds = None

                    fig_eq = go.Figure()

                    # 1. B&H Benchmark (Track A)
                    fig_eq.add_trace(go.Scatter(
                        x=log_time, y=pd.to_numeric(log_df["track_a_net_liq"], errors="coerce"),
                        mode="lines", name="Track A (B&H)",
                        line=dict(color="#94a3b8", width=2.2, dash="dash"),
                        hovertemplate="<b>%{x|%Y-%m-%d %H:%M}</b><br>Track A B&H: $%{y:,.2f}<extra></extra>"
                    ))

                    # 2. Current Strategy (Track B)
                    fig_eq.add_trace(go.Scatter(
                        x=log_time, y=pd.to_numeric(log_df["track_b_net_liq"], errors="coerce"),
                        mode="lines+markers", name="Track B (Strat)",
                        line=dict(color="#10b981", width=2.8),
                        marker=dict(size=4),
                        hovertemplate="<b>%{x|%Y-%m-%d %H:%M}</b><br>Track B Strat: $%{y:,.2f}<extra></extra>"
                    ))

                    fig_eq.update_layout(
                        height=420, margin=dict(l=5, r=10, t=25, b=20),
                        paper_bgcolor="#111622", plot_bgcolor="#0b0e14",
                        font=dict(color="#cbd5e1", size=9),
                        legend=dict(
                            orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                            font=dict(size=8.5), bgcolor="rgba(15, 23, 42, 0.85)"
                        ),
                        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)", tickformat="%b %d", nticks=4, color="#94a3b8"),
                        yaxis=dict(
                            title=dict(text="Net Liq ($)", font=dict(color="#10b981", size=9.5)),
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
                else:
                    st.info("No daily log records found yet.")
            except Exception as e:
                st.error(f"Error rendering live equity curve: {e}")
        else:
            st.info("Daily mark-to-market log file will generate automatically.")

    # ---------------- 6. BOTTOM EQUITY CURVE CHART (5-YEAR BACKTEST & LIVE PORTFOLIO) ----------------
    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    st.markdown("### 📈 Portfolio Equity Curve & Share Compounding Trajectory")

    eq_tabs = st.tabs([
        "🚀 5-Year Strategy Equity Curve (NVDA Oct 2021 – Oct 2026)",
        "💼 Live Paper Portfolio Equity Curve (Track A Buy & Hold vs. Track B Current Strategy)",
    ])

    with eq_tabs[0]:
        eq_data = fetch_5y_equity_curves()
        ctl1, ctl2 = st.columns([1.6, 1.0])
        with ctl1:
            metric_mode = st.radio(
                "Chart Metric:",
                ["Portfolio Equity ($)", "Compounded NVDA Share Count (Shares)"],
                horizontal=True,
                key="nvda_eq_metric_radio",
            )
        with ctl2:
            scale_mode = st.radio(
                "Y-Axis Scale:",
                ["Linear ($ / Shares)", "Logarithmic Scale"],
                horizontal=True,
                key="nvda_eq_scale_radio",
            )

        dates_5y = eq_data.get("dates", [])
        curves_dict = eq_data.get("curves", {})
        
        # Clean 4-curve focus by default: #1, #2 (ACTIVE), #3, and Buy & Hold Benchmark
        series_list = [
            ("⭐ ACTIVE LIVE TRACK B: #2 Master MF + Smart T+2 + 1W Put Convert", "master_mf_t2_put_convert", "#38bdf8", 4.2, "solid"),
            ("🏆 #1 Master MF + Trailing Waterfall Sniper (-6%/-12%)", "master_mf_waterfall_sniper", "#22c55e", 2.6, "solid"),
            ("⚡ #3 3-MA + Pre-Earnings Blackout (100% Uncapped)", "3ma_earnings_blackout", "#f59e0b", 2.2, "solid"),
            ("Track A: Buy & Hold 1,000 NVDA Shares (Benchmark)", "buy_hold", "#94a3b8", 2.0, "dash"),
        ]

        show_all = st.checkbox("Show all 11 experimental research curves", value=False, key="nvda_show_all_curves_cb")
        if show_all:
            series_list.extend([
                ("🛡️ M1/M2/M3 Quant-Adaptive Strategy (q90/q50/ATM + M1 Veto)", "m123_quant_adaptive", "#06b6d4", 2.0, "dot"),
                ("🚀 Fine-Tuned Growth Call V2 (Continuous) + Waterfall Sniper", "growth_call_v2_continuous_sniper", "#818cf8", 2.0, "dot"),
                ("🚀 Fine-Tuned Growth Call V2 + Smart T+2 + Sniper + 1W Put Convert", "growth_call_v2_t2_convert", "#c084fc", 2.0, "dot"),
                ("⚡ Enhanced 3-SMA + Accel (70Δ Put / 5-10-25Δ R1 Call)", "3ma_enhanced", "#10b981", 1.8, "dot"),
                ("3-MA (10/30/100) Bull-Pause (NoCall/30Δ/30Δ/60Δ)", "3ma_pause", "#64748b", 1.6, "dot"),
                ("3-MA (10/30/100) Always-Active Baseline (10Δ/35Δ/50Δ/60Δ)", "3ma_active", "#0284c7", 1.6, "dot"),
                ("Static 2W 30Δ Wheel (+1 ITM Put + 2W 30Δ Call)", "static_30d", "#475569", 1.5, "dot"),
            ])

        fig_eq = go.Figure()
        is_eq = "Equity" in metric_mode
        for label, key_name, color_hex, width_px, dash_style in series_list:
            if key_name in curves_dict:
                y_vals = curves_dict[key_name]["equity" if is_eq else "shares"]
                final_v = y_vals[-1] if y_vals else 0
                disp_name = f"{label} — ${final_v/1e6:.2f}M" if is_eq else f"{label} — {final_v:,.0f} sh"
                fig_eq.add_trace(go.Scatter(
                    x=dates_5y,
                    y=y_vals,
                    mode="lines",
                    name=disp_name,
                    line=dict(color=color_hex, width=width_px, dash=dash_style),
                ))

        st.markdown(
            "##### " + (
                "5-Year Cumulative Portfolio Equity ($228,520 Initial Capital / 1,000-Share Equivalence)"
                if is_eq else
                "5-Year Compounded NVDA Share Accumulation (Reinvesting Put & Call Premiums at Market Price)"
            )
        )
        fig_eq.update_layout(
            height=460,
            margin=dict(l=15, r=15, t=20, b=25),
            paper_bgcolor="#111622",
            plot_bgcolor="#0b0e14",
            font=dict(color="#e2e8f0", size=12),
            xaxis=dict(title="Date", gridcolor="#1e293b", tickfont=dict(color="#cbd5e1")),
            yaxis=dict(
                title="Portfolio Equity ($)" if is_eq else "Total NVDA Shares Owned",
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
        st.plotly_chart(fig_eq, width="stretch")

    with eq_tabs[1]:
        st.markdown("##### Live Forward Paper Portfolio Equity Curve (Track A Buy & Hold vs. Track B Strategy)")
        if not df_daily_log.empty:
            fig_live_eq = go.Figure()
            x_ts = df_daily_log["updated_at_et"] if len(df_daily_log) > 1 else df_daily_log["date"]
            
            # 1. Track A Benchmark
            fig_live_eq.add_trace(go.Scatter(
                x=x_ts,
                y=df_daily_log["track_a_net_liq"],
                mode="lines+markers",
                name="Track A: Buy & Hold 1,000 Shares (Benchmark)",
                line=dict(color="#94a3b8", width=2.4, dash="dash"),
                marker=dict(size=6),
                hovertemplate="<b>%{x}</b><br>Track A B&H: $%{y:,.2f}<extra></extra>"
            ))
            
            # 2. Track B Strategy - Takes whole height (no tozeroy)
            fig_live_eq.add_trace(go.Scatter(
                x=x_ts,
                y=df_daily_log["track_b_net_liq"],
                mode="lines+markers",
                name="Track B: Current Strategy (Enhanced 3-SMA Wheel)",
                line=dict(color="#10b981", width=3.0),
                marker=dict(size=7),
                hovertemplate="<b>%{x}</b><br>Track B Strategy: $%{y:,.2f}<extra></extra>"
            ))

            init_cap_shared = float(pf["tracks"]["track_b_call_start"]["initial_capital"])
            fig_live_eq.add_hline(
                y=init_cap_shared,
                line_dash="dot",
                line_color="#38bdf8",
                annotation_text=f"Shared Initial Capital (${init_cap_shared:,.0f} = 1,000 Shares @ $228.52)",
                annotation_font_color="#38bdf8",
            )

            y_a = pd.to_numeric(df_daily_log["track_a_net_liq"], errors="coerce").dropna()
            y_b = pd.to_numeric(df_daily_log["track_b_net_liq"], errors="coerce").dropna()
            all_y = pd.concat([y_a, y_b])
            if not all_y.empty:
                ymin, ymax = float(all_y.min()), float(all_y.max())
                pad = max((ymax - ymin) * 0.05, 200.0)
                y_bounds = [ymin - pad, ymax + pad]
            else:
                y_bounds = None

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
                    range=y_bounds,
                    autorange=False if y_bounds else True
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


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_5y_equity_curves() -> dict:
    """Computes and caches the 5-year daily equity and share curves for the 3-MA Adaptive Wheel vs benchmarks."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if EQUITY_CURVES_FILE.exists():
        try:
            return json.loads(EQUITY_CURVES_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass

    ticker = yf.Ticker("NVDA")
    df = ticker.history(period="5y").dropna(subset=["Close"])
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df["LogRet"] = np.log(df["Close"] / df["Close"].shift(1))
    df["RV30"] = df["LogRet"].rolling(21).std() * np.sqrt(252)
    df["IV"] = (df["RV30"].bfill().fillna(0.45) * 1.10).clip(lower=0.32, upper=1.10)
    for w in [10, 30, 100]:
        df[f"SMA_{w}"] = df["Close"].rolling(w).mean().bfill()

    closes = df["Close"].values
    ivs = df["IV"].values
    dates_str = [d.strftime("%Y-%m-%d") for d in df.index]
    rs = np.array([0.002 if d.year <= 2021 else (0.025 if d.year == 2022 else (0.05 if d.year in (2023, 2024) else 0.0425)) for d in df.index])
    cap = 228520.0
    ppf_cache = {d: float(norm.ppf(d / 100.0)) for d in [10, 25, 30, 35, 50, 60]}

    def get_inc(p):
        return 0.5 if p < 50 else (1.0 if p < 100 else (2.5 if p < 200 else 5.0))

    def rnd_strike(p, mode="nearest"):
        inc = get_inc(p)
        near = round(p / inc) * inc
        if mode == "nearest":
            return float(round(near, 2))
        if mode == "next_higher":
            return float(round(np.floor(p / inc) * inc + inc, 2))
        if mode == "further_itm_put":
            return float(round(np.floor(p / inc) * inc + 2 * inc, 2))
        if mode == "one_lower_itm":
            return float(round(max(inc, near - inc), 2))
        return float(round(near, 2))

    def bs_p(S, K, T, r, sig):
        if T <= 0:
            return max(K - S, 0.0)
        d1 = (np.log(S / K) + (r + 0.5 * sig**2) * T) / (sig * np.sqrt(T))
        d2 = d1 - sig * np.sqrt(T)
        return float(K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1))

    def bs_c(S, K, T, r, sig):
        if T <= 0:
            return max(S - K, 0.0)
        d1 = (np.log(S / K) + (r + 0.5 * sig**2) * T) / (sig * np.sqrt(T))
        d2 = d1 - sig * np.sqrt(T)
        return float(S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))

    def k_from_d(S, T, r, sig, d_code):
        if d_code == 0:
            return None
        if d_code == 50:
            return rnd_strike(S, "nearest")
        if d_code == 60:
            return rnd_strike(S, "one_lower_itm")
        d1 = ppf_cache[d_code]
        k_ex = S * np.exp((r + 0.5 * sig**2) * T - d1 * sig * np.sqrt(T))
        return max(rnd_strike(k_ex, "nearest"), rnd_strike(S, "next_higher"))

    f_arr = df["SMA_10"].values
    m_arr = df["SMA_30"].values
    s_arr = df["SMA_100"].values

    def sim_curve(d1_c, d2_c, d3_c, d4_c):
        cash = float(cap)
        shares = 0.0
        state = "PUT"
        i = 0
        n = len(closes)
        eq_c = []
        sh_c = []
        while i < n - 1:
            S = float(closes[i])
            sig = float(ivs[i])
            r = float(rs[i])
            if state == "PUT":
                step = min(5, n - 1 - i)
                T = step / 252.0
                K = rnd_strike(S, "further_itm_put")
                contracts = int(cash // (K * 100))
                prem = contracts * 100 * bs_p(S, K, T, r, sig)
                shares += prem / S
                exp_idx = i + step
                S_exp = float(closes[exp_idx])
                for idx in range(i, exp_idx):
                    s_c = float(closes[idx])
                    t_r = (exp_idx - idx) / 252.0
                    liab = contracts * 100 * bs_p(s_c, K, t_r, r, float(ivs[idx]))
                    eq_c.append(round(cash + shares * s_c - liab, 2))
                    sh_c.append(round(shares + (cash - liab) / s_c, 2))
                if S_exp <= K and contracts > 0:
                    cash -= contracts * 100 * K
                    shares += contracts * 100
                    if cash > 0:
                        shares += cash / S_exp
                        cash = 0.0
                    state = "CALL"
                i = exp_idx
            else:
                step = min(10, n - 1 - i)
                T = step / 252.0
                if S > f_arr[i] and f_arr[i] > m_arr[i]:
                    d_code = d1_c
                elif S > m_arr[i]:
                    d_code = d2_c
                elif S > s_arr[i]:
                    d_code = d3_c
                else:
                    d_code = d4_c
                K = k_from_d(S, T, r, sig, d_code)
                exp_idx = i + step
                S_exp = float(closes[exp_idx])
                contracts = int(shares // 100) if K is not None else 0
                if K is not None and contracts > 0:
                    prem = contracts * 100 * bs_c(S, K, T, r, sig)
                    shares += prem / S
                for idx in range(i, exp_idx):
                    s_c = float(closes[idx])
                    t_r = (exp_idx - idx) / 252.0
                    liab = contracts * 100 * bs_c(s_c, K, t_r, r, float(ivs[idx])) if K is not None else 0.0
                    eq_c.append(round(cash + shares * s_c - liab, 2))
                    sh_c.append(round(shares, 2))
                if K is not None and S_exp >= K and contracts > 0:
                    shares -= contracts * 100
                    cash += contracts * 100 * K
                    state = "PUT"
                i = exp_idx
        s_fin = float(closes[-1])
        eq_c.append(round(cash + shares * s_fin, 2))
        sh_c.append(round((cash + shares * s_fin) / s_fin, 2))
        return {"equity": eq_c, "shares": sh_c}

    bh_shares = cap / float(closes[0])
    bh_eq = [round(bh_shares * float(c), 2) for c in closes]
    bh_sh = [round(bh_shares, 2) for _ in closes]

    out = {
        "dates": dates_str,
        "curves": {
            "3ma_pause": sim_curve(0, 30, 30, 60),
            "3ma_active": sim_curve(10, 35, 50, 60),
            "2ma_active": sim_curve(10, 35, 60, 60),
            "static_30d": sim_curve(30, 30, 30, 30),
            "buy_hold": {"equity": bh_eq, "shares": bh_sh},
        },
    }
    EQUITY_CURVES_FILE.write_text(json.dumps(out), encoding="utf-8")
    return out

