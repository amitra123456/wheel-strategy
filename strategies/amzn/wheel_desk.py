import zoneinfo
"""
Amazon (AMZN) 3-EMA Regime-Adaptive Wheel Desk
Provides daily live Amazon (AMZN) state classification (EMA 10/50/200 & EMA 10/30/200), real option chain pricing,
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

SYMBOL = "AMZN"
PORTFOLIO_FILE = DATA_DIR / "amzn_wheel_portfolio.json"
DAILY_LOG_FILE = DATA_DIR / "amzn_wheel_daily_log.csv"
TRANSACTIONS_CSV_FILE = DATA_DIR / "amzn_wheel_transactions.csv"
EQUITY_CURVES_FILE = DATA_DIR / "amzn_wheel_equity_curves.json"
FORECAST_FILE = DATA_DIR / "amzn_2week_forecast.json"

ONEDRIVE_DATA_DIR = DATA_DIR
ONEDRIVE_TRADING_DIR = TICKER_DIR
DOCS_DATA_DIR = DATA_DIR
DOCS_TRADING_DIR = TICKER_DIR


def _sync_files_to_onedrive() -> None:
    """Mirrors updated AMZN JSON/CSV tracking files and python source across OneDrive and Documents workspaces."""
    try:
        for target_data_dir in [ONEDRIVE_DATA_DIR, DOCS_DATA_DIR]:
            target_data_dir.mkdir(parents=True, exist_ok=True)
            for f in [PORTFOLIO_FILE, TRANSACTIONS_CSV_FILE, DAILY_LOG_FILE, EQUITY_CURVES_FILE, FORECAST_FILE]:
                if f.exists() and f.resolve() != (target_data_dir / f.name).resolve():
                    shutil.copy2(f, target_data_dir / f.name)
        src_py = Path(__file__).resolve()
        for target_trading_dir in [ONEDRIVE_TRADING_DIR, DOCS_TRADING_DIR]:
            target_trading_dir.mkdir(parents=True, exist_ok=True)
            if src_py.exists() and src_py != (target_trading_dir / src_py.name).resolve():
                shutil.copy2(src_py, target_trading_dir / src_py.name)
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
def fetch_amzn_live_state() -> dict:
    """Fetches real AMZN 5-year daily history, EMA 10/30/50/200, regime state, and live option chains."""
    ticker = yf.Ticker(SYMBOL)
    hist = ticker.history(period="5y").dropna(subset=["Close"])
    hist.index = pd.to_datetime(hist.index).tz_localize(None)

    hist["EMA10"] = hist["Close"].ewm(span=10, adjust=False).mean()
    hist["EMA30"] = hist["Close"].ewm(span=30, adjust=False).mean()
    hist["EMA50"] = hist["Close"].ewm(span=50, adjust=False).mean()
    hist["EMA150"] = hist["Close"].ewm(span=150, adjust=False).mean()
    hist["SMA180"] = hist["Close"].rolling(180).mean()
    hist["SMA200"] = hist["Close"].rolling(200).mean()
    hist["EMA200"] = hist["Close"].ewm(span=200, adjust=False).mean()
    hist["LogRet"] = np.log(hist["Close"] / hist["Close"].shift(1))
    hist["RV30"] = hist["LogRet"].rolling(21).std() * np.sqrt(252)

    # Historical 3-EMA (10/50/200) Regime classification across all 5 years for empirical assignment lookup
    c_s = hist["Close"]
    e10_s = hist["EMA10"]
    e50_s = hist["EMA50"]
    e200_s = hist["EMA200"]
    hist["RegimeID"] = np.select(
        [
            (c_s > e10_s) & (e10_s > e50_s),
            c_s > e50_s,
            c_s > e200_s,
        ],
        [1, 2, 3],
        default=4,
    )

    delta_p = hist["Close"].diff()
    gain = delta_p.clip(lower=0).rolling(14).mean()
    loss = (-delta_p.clip(upper=0)).rolling(14).mean().replace(0, 1e-6)
    hist["RSI14"] = 100.0 - (100.0 / (1.0 + gain / loss))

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
    ema50 = float(last_row["EMA50"])
    ema150 = float(last_row["EMA150"])
    sma180 = float(last_row["SMA180"]) if not np.isnan(last_row["SMA180"]) else ema150
    sma200 = float(last_row["SMA200"]) if not np.isnan(last_row["SMA200"]) else float(last_row["EMA200"])
    ema200 = float(last_row["EMA200"])
    rv30 = float(last_row["RV30"]) * 100.0
    rsi14 = float(last_row["RSI14"])
    last_date_str = hist.index[-1].strftime("%Y-%m-%d")

    # Winner C V2.1 Corridor & Sniper Thresholds
    is_golden_corridor = (spot <= ema150) and (spot >= min(sma180, sma200) * 0.99)
    is_capitulation = (spot <= sma200 * 0.90)
    waterfall_arm_px = round(spot * 0.94, 2)
    waterfall_deep_px = round(spot * 0.88, 2)

    # Dynamic next earnings date for AMZN
    earn_info_live = get_earnings_lifecycle_phase(pd.to_datetime(last_date_str))
    next_earn_lbl = earn_info_live.get("next_earn_label", "Next Earnings")
    days_to_earn_live = int(earn_info_live.get("days_to_earn", 99))
    in_pre_earn_blackout = earn_info_live.get("id") == "PRE_EARNINGS_BLACKOUT"

    # Classify 5-Model Master Architecture State for Amazon (AMZN)
    if spot > ema10 and ema10 > ema50:
        regime_id = 1
        regime_name = "REGIME 1: SUPER BULL BREAKOUT"
        regime_cond = f"Spot (${spot:.2f}) > EMA10 (${ema10:.2f}) > EMA50 (${ema50:.2f})"
        rec_call_active = f"2W 20-Delta Call (OTM ~${spot * 1.065:.0f})"
        rec_call_pause = f"0Δ NoCall Ahead of {next_earn_lbl} Earnings Blackout (T-{days_to_earn_live}d)"
        target_call_delta = 0.0 if in_pre_earn_blackout else 0.20
        badge_class = "badge-bull"
        regime_rationale = (
            f"Spot (${spot:.2f}) is above EMA10 (${ema10:.2f}) and EMA50 (${ema50:.2f}), confirming Super Bull momentum. "
            f"Write 20Δ OTM calls (or 12Δ on coiled squeezes), or enforce Model 2 0Δ pause across {next_earn_lbl} earnings (T-{days_to_earn_live}d)."
        )
    elif spot > ema50:
        regime_id = 2
        regime_name = "REGIME 2: MILD BULL CONSOLIDATION"
        regime_cond = f"EMA50 (${ema50:.2f}) < Spot (${spot:.2f}) <= EMA10 (${ema10:.2f})"
        rec_call_active = f"2W 35-Delta Call (~${spot * 1.032:.0f})"
        rec_call_pause = f"2W 20-Delta Call (~${spot * 1.065:.0f})"
        target_call_delta = 0.35
        badge_class = "badge-info"
        regime_rationale = (
            f"Spot (${spot:.2f}) is below EMA10 (${ema10:.2f}) but above EMA50 (${ema50:.2f}). "
            f"Sell 35Δ calls (beats 30Δ across 10Y, 5Y, and Real Alpaca 2024–2026) to harvest peak consolidation theta."
        )
    elif spot > ema150:
        regime_id = 3
        regime_name = "REGIME 3: BULL-MARKET PULLBACK / DIP"
        regime_cond = f"EMA150 (${ema150:.2f}) < Spot (${spot:.2f}) <= EMA50 (${ema50:.2f})"
        rec_call_active = f"2W 25-Delta Call (Avoid Bottom Cap ~${spot * 1.055:.0f})"
        rec_call_pause = f"2W 35-Delta Call (~${spot * 1.032:.0f})"
        target_call_delta = 0.25
        badge_class = "badge-warn"
        regime_rationale = (
            f"Spot (${spot:.2f}) pulled back below EMA50 (${ema50:.2f}) but holds above EMA150 (${ema150:.2f}) secular support. "
            f"Sell 25Δ OTM calls (45Δ on TNX rate shocks) to prevent call-away at intermediate dip bottoms."
        )
    elif is_golden_corridor:
        regime_id = 4
        regime_name = "REGIME 4A: GOLDEN CORRIDOR SPRINGBOARD"
        regime_cond = f"SMA180 (${sma180:.2f}) / SMA200 (${sma200:.2f}) <= Spot (${spot:.2f}) <= EMA150 (${ema150:.2f})"
        rec_call_active = f"2W 18-Delta Protective Call (~${spot * 1.075:.0f})"
        rec_call_pause = f"2W 15-Delta Call (High Fear VIX>=22)"
        target_call_delta = 0.18
        badge_class = "badge-info"
        regime_rationale = (
            f"Spot (${spot:.2f}) is in the 70.6%–75.0% 1M win rate Golden Corridor (SMA180 ${sma180:.2f} to EMA150 ${ema150:.2f}). "
            f"Override 50Δ ATM down to 18Δ Call to protect the institutional mean-reversion springboard!"
        )
    elif is_capitulation:
        regime_id = 4
        regime_name = "REGIME 4B: DEEP CAPITULATION (V-BOTTOM GUARD)"
        regime_cond = f"Spot (${spot:.2f}) <= SMA200 * 0.90 (${sma200 * 0.90:.2f})"
        rec_call_active = "2W 20-Delta Call (Never Sell ATM at Washout Lows)"
        rec_call_pause = "1W Put Then Convert (Rocket Guard)"
        target_call_delta = 0.20
        badge_class = "badge-bear"
        regime_rationale = (
            f"Spot (${spot:.2f}) washed out >10% below SMA200 (${sma200:.2f}). "
            f"60.9% 2W win rate (+9.29% peak)! Override to 20Δ Call and enforce 1W Put Convert Rocket Guard."
        )
    else:
        regime_id = 4
        regime_name = "REGIME 4B: CONFIRMED MACRO BEAR MARKET"
        regime_cond = f"Spot (${spot:.2f}) <= SMA200 (${sma200:.2f})"
        rec_call_active = f"2W 25-Delta Call (Whipsaw-Protected Bear OTM ~${spot * 1.055:.0f})"
        rec_call_pause = "2W 20-Delta Call (Extra Rebound Room)"
        target_call_delta = 0.25
        badge_class = "badge-bear"
        regime_rationale = (
            f"Spot (${spot:.2f}) is below SMA200 (${sma200:.2f}). "
            f"Sell 25Δ OTM calls (down from 50Δ ATM: cuts R4B assignment from 58.3% to 25.9%, +$421K / +3.5% CAGR over 10Y, beats 50Δ across 10Y, 5Y, and Real Alpaca 2024–2026)."
        )

    # Fetch live option chains
    exps = list(ticker.options) if ticker.options else []
    today_dt = pd.to_datetime(last_date_str)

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
            a_puts, a_calls, a_src = fetch_alpaca_option_chain_df(SYMBOL, exp_str, spot, strike_window=65.0)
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
                df_op["lastPrice"].round(2),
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
    puts_near = puts_1w[(puts_1w["strike"] >= spot - 25) & (puts_1w["strike"] <= spot + 25)].sort_values("strike").reset_index(drop=True)
    calls_near = calls_2w[(calls_2w["strike"] >= spot - 20) & (calls_2w["strike"] <= spot + 45)].sort_values("strike").reset_index(drop=True)

    itm_puts = puts_near[puts_near["strike"] > spot].reset_index(drop=True)
    atm_put_row = puts_near.iloc[(puts_near["strike"] - spot).abs().argsort()[:1]].iloc[0].to_dict() if not puts_near.empty else {}
    nearest_itm_put_row = itm_puts.iloc[0].to_dict() if len(itm_puts) >= 1 else atm_put_row
    further_itm_put_row = itm_puts.iloc[1].to_dict() if len(itm_puts) >= 2 else nearest_itm_put_row

    rec_call_row = (
        calls_near.iloc[(calls_near["delta"] - target_call_delta).abs().argsort()[:1]].iloc[0].to_dict()
        if not calls_near.empty else {}
    )
    call_35d_row = (
        calls_near.iloc[(calls_near["delta"] - 0.35).abs().argsort()[:1]].iloc[0].to_dict()
        if not calls_near.empty else {}
    )

    return {
        "symbol": SYMBOL,
        "spot": spot,
        "prev_close": prev_close,
        "day_chg_pct": day_chg_pct,
        "ema10": ema10,
        "ema30": ema30,
        "ema50": ema50,
        "ema150": ema150,
        "sma180": sma180,
        "sma200": sma200,
        "ema200": ema200,
        "is_golden_corridor": is_golden_corridor,
        "is_capitulation": is_capitulation,
        "waterfall_arm_px": waterfall_arm_px,
        "waterfall_deep_px": waterfall_deep_px,
        "rv30": rv30,
        "rsi14": rsi14,
        "last_date": last_date_str,
        "fetched_at": datetime.now(zoneinfo.ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S ET"),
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
        "further_itm_put": further_itm_put_row,
        "nearest_itm_put": nearest_itm_put_row,
        "atm_put": atm_put_row,
        "rec_call_active_row": rec_call_row,
        "rec_call_35d_row": call_35d_row,
        "puts_1w": puts_near,
        "calls_2w": calls_near,
        "hist": hist.tail(140),
    }


def get_default_inception_portfolio(live_state: dict) -> dict:
    """Creates the default 1,000-share fictitious portfolio on AMZN starting Oct 14, 2026 using real market prices."""
    spot = live_state["spot"]
    p_itm = live_state["further_itm_put"]
    c_rec = live_state["rec_call_active_row"]

    put_sym = p_itm.get("contractSymbol", "AMZN261021P00257500")
    put_strike = float(p_itm.get("strike", 257.50))
    put_exp = p_itm.get("expiration", live_state["exp_1w"])
    put_bid = float(p_itm.get("bid", 5.50))
    put_ask = float(p_itm.get("ask", 6.25))
    put_mid = float(p_itm.get("mid", 5.88))
    put_last = float(p_itm.get("lastPrice", 6.00))
    put_delta = float(p_itm.get("delta", -0.65))
    put_prem_total = 10 * 100 * put_mid
    put_drip_shares = round(put_prem_total / spot, 4)

    call_sym = c_rec.get("contractSymbol", "AMZN261030C00270000")
    call_strike = float(c_rec.get("strike", 270.00))
    call_exp = c_rec.get("expiration", live_state["exp_2w"])
    call_bid = float(c_rec.get("bid", 4.15))
    call_ask = float(c_rec.get("ask", 4.35))
    call_mid = float(c_rec.get("mid", 4.25))
    call_last = float(c_rec.get("lastPrice", 4.25))
    call_delta = float(c_rec.get("delta", 0.28))
    call_prem_total = 10 * 100 * call_mid
    call_drip_shares = round(call_prem_total / spot, 4)

    return {
        "symbol": SYMBOL,
        "inception_date": "2026-10-14",
        "inception_spot": spot,
        "active_track": "track_a_put_start",
        "tracks": {
            "track_a_put_start": {
                "name": "Track A — Phase 1 Cash-Secured Put Start (1,000-Share Target on AMZN)",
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
                        "date": "2026-10-14 10:30 ET",
                        "action": "SELL TO OPEN (1W +1 ITM PUT)",
                        "instrument": put_sym,
                        "qty": -10,
                        "price": put_mid,
                        "cash_flow": f"+${put_prem_total:,.2f}",
                        "notes": f"Sold 10 contracts @ ${put_mid:.2f} mid (Bid ${put_bid:.2f}/Ask ${put_ask:.2f}, Delta {put_delta:+.2f})",
                    },
                    {
                        "date": "2026-10-14 10:30 ET",
                        "action": "BUY MARKET DRIP SHARES",
                        "instrument": "AMZN Common Stock",
                        "qty": put_drip_shares,
                        "price": spot,
                        "cash_flow": f"-${put_prem_total:,.2f}",
                        "notes": f"Immediate reinvestment: 100% of ${put_prem_total:,.2f} premium buys +{put_drip_shares:.4f} shares @ ${spot:.2f}",
                    },
                ],
            },
            "track_b_call_start": {
                "name": "Track B — 1,000 Core Shares + Regime 3 Adaptive Call (AMZN)",
                "phase": "CALL (Bull-Dip 25Δ–35Δ OTM Call Mode)",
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
                        "instrument": "AMZN Common Stock",
                        "qty": 1000.0,
                        "price": spot,
                        "cash_flow": f"-${1000 * spot:,.2f}",
                        "notes": f"1,000-share base position at market price ${spot:.2f}",
                    },
                    {
                        "date": "2026-10-14 14:45 ET",
                        "action": "SELL TO OPEN (2W 25Δ CALL)",
                        "instrument": call_sym,
                        "qty": -10,
                        "price": call_mid,
                        "cash_flow": f"+${call_prem_total:,.2f}",
                        "notes": f"Regime 3 Call: Bid ${call_bid:.2f} / Ask ${call_ask:.2f} (Delta {call_delta:+.2f})",
                    },
                    {
                        "date": "2026-10-14 14:45 ET",
                        "action": "BUY MARKET DRIP SHARES",
                        "instrument": "AMZN Common Stock",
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
    """Updates portfolio live mark-to-market snapshot and appends/updates today's row in data/amzn_wheel_daily_log.csv."""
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
        "amzn_spot": round(spot, 2),
        "ema10": round(live["ema10"], 2),
        "ema50": round(live["ema50"], 2),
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
            df_log = df_log.drop_duplicates(subset=["date", "amzn_spot", "track_a_opt_mark", "track_b_opt_mark"], keep="last").tail(200)
        except Exception:
            df_log = pd.DataFrame([new_row])
    else:
        df_log = pd.DataFrame([new_row])

    df_log.to_csv(DAILY_LOG_FILE, index=False)
    _sync_files_to_onedrive()
    return df_log


def get_intraday_execution_window(sim_window_override: str = None) -> dict:
    """Evaluates the active ET trading window under the institutional Day 3 Rule of Thumb."""
    if sim_window_override and sim_window_override != "Real-Time Market Clock":
        if "09:30" in sim_window_override:
            return {
                "id": "OPENING_NO_TRADE",
                "name": "🚫 09:30 – 10:00 ET: Opening Auction No-Trade Zone",
                "badge": "badge-bear",
                "allow_put": False,
                "allow_call": False,
                "guidance": "Bid-ask spreads are artificially wide (3x–5x). Algorithmic opening cross in progress. Execution strictly blocked.",
                "clock": "09:45 ET (Simulated)",
            }
        elif "10:15" in sim_window_override:
            return {
                "id": "PUT_ENTRY_WINDOW",
                "name": "🟢 10:15 – 11:30 ET: Late Morning Prime (Put Entry Sweet Spot)",
                "badge": "badge-bull",
                "allow_put": True,
                "allow_call": False,
                "guidance": "Morning liquidity flush bottoms out. Put IV is elevated. Optimal window for Cash-Secured Put entry & share accumulation.",
                "clock": "10:35 ET (Simulated)",
            }
        elif "11:30" in sim_window_override:
            return {
                "id": "MIDDAY_LULL",
                "name": "⏸️ 11:30 – 14:30 ET: Midday Lull / Low Volume",
                "badge": "badge-warn",
                "allow_put": False,
                "allow_call": False,
                "guidance": "Low volume chop. Holding current positions and awaiting Afternoon Power Hour.",
                "clock": "12:45 ET (Simulated)",
            }
        elif "14:30" in sim_window_override:
            return {
                "id": "CALL_POWER_HOUR",
                "name": "🟢 14:30 – 15:45 ET: Afternoon Power Hour (Covered Call Sweet Spot)",
                "badge": "badge-bull",
                "allow_put": False,
                "allow_call": True,
                "guidance": "Day 3 trend established. Optimal window to write covered calls at peak daily highs.",
                "clock": "15:10 ET (Simulated)",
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
            "clock": cur_clock_str,
        }
    elif 10.25 <= hm <= 11.5:
        return {
            "id": "PUT_ENTRY_WINDOW",
            "name": "🟢 10:15 – 11:30 ET: Late Morning Prime (Put Entry Sweet Spot)",
            "badge": "badge-bull",
            "allow_put": True,
            "allow_call": False,
            "guidance": "Dips bottom out and put IV peaks. Optimal window for Put Entry / Wheel initiation.",
            "clock": cur_clock_str,
        }
    elif 14.5 <= hm <= 15.75:
        return {
            "id": "CALL_POWER_HOUR",
            "name": "🟢 14:30 – 15:45 ET: Afternoon Power Hour (Covered Call Sweet Spot)",
            "badge": "badge-bull",
            "allow_put": False,
            "allow_call": True,
            "guidance": "Stock tests intraday highs. Optimal window to write Covered Calls at highest strike.",
            "clock": cur_clock_str,
        }
    elif 11.5 < hm < 14.5:
        return {
            "id": "MIDDAY_LULL",
            "name": "⏸️ 11:30 – 14:30 ET: Midday Lull / Low Volume",
            "badge": "badge-warn",
            "allow_put": False,
            "allow_call": False,
            "guidance": "Lunchtime consolidation. Hold positions until Afternoon Power Hour.",
            "clock": cur_clock_str,
        }
    else:
        return {
            "id": "MARKET_CLOSED",
            "name": "🌙 Market Closed (Regular Trading Hours: 09:30 – 16:00 ET)",
            "badge": "badge-info",
            "allow_put": False,
            "allow_call": False,
            "guidance": "Regular market session closed. Ready for next session.",
            "clock": cur_clock_str,
        }


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_amzn_earnings_dates() -> list[str]:
    """Dynamically fetches AMZN historical & upcoming earnings dates from Yahoo Finance."""
    try:
        ed = yf.Ticker(SYMBOL).get_earnings_dates(limit=12)
        if ed is not None and len(ed) > 0:
            idx = pd.to_datetime(ed.index).tz_localize(None).normalize().unique()
            return sorted(d.strftime("%Y-%m-%d") for d in idx)
    except Exception:
        pass
    return []


def get_earnings_lifecycle_phase(today_dt: datetime = None) -> dict:
    """Detects whether Amazon is currently in Pre-Earnings Blackout, Post-Earnings Reaction, or Normal Trading Cycle."""
    if today_dt is None:
        today_dt = datetime.now()
    today_d = today_dt.date() if hasattr(today_dt, "date") else pd.to_datetime(today_dt).date()

    ed_strs = _fetch_amzn_earnings_dates()
    ed_dates = [datetime.strptime(s, "%Y-%m-%d").date() for s in ed_strs]

    future_dates = [d for d in ed_dates if d >= today_d]
    past_dates = [d for d in ed_dates if d < today_d]

    next_earn_d = future_dates[0] if future_dates else None
    prev_earn_d = past_dates[-1] if past_dates else None

    days_to_earn = (next_earn_d - today_d).days if next_earn_d else 90
    days_since_earn = (today_d - prev_earn_d).days if prev_earn_d else 90
    next_earn_str = next_earn_d.strftime("%Y-%m-%d") if next_earn_d else "TBD"
    next_earn_label = next_earn_d.strftime("%b %d") if next_earn_d else "Next"

    if 0 <= days_to_earn <= 14:
        return {
            "id": "PRE_EARNINGS_BLACKOUT",
            "name": f"🚫 Pre-Earnings Blackout ({days_to_earn}d to {next_earn_label} Earnings)",
            "badge": "badge-warn",
            "desc": f"Do not sell calls spanning {next_earn_label} ({next_earn_str}) earnings in Bull regimes. Keep shares 100% uncapped through print!",
            "days_to_earn": days_to_earn,
            "next_earn_date": next_earn_str,
            "next_earn_label": next_earn_label,
        }
    elif days_since_earn == 1:
        return {
            "id": "POST_EARN_DAY_1",
            "name": "⚠️ Day 1 Post-Earnings (Reaction Settle Day)",
            "badge": "badge-warn",
            "desc": "Knee-jerk reaction day. Do not trade. Let violent IV crush and spreads normalize.",
            "days_to_earn": days_to_earn,
            "next_earn_date": next_earn_str,
            "next_earn_label": next_earn_label,
        }
    elif days_since_earn == 2:
        return {
            "id": "POST_EARN_DAY_2",
            "name": "⏳ Day 2 Post-Earnings (Settle Day)",
            "badge": "badge-info",
            "desc": "Reaction digesting. Confirming new 3-EMA trend and preparing Day 3 execution.",
            "days_to_earn": days_to_earn,
            "next_earn_date": next_earn_str,
            "next_earn_label": next_earn_label,
        }
    elif days_since_earn in [3, 4, 5]:
        return {
            "id": "POST_EARN_DAY_3",
            "name": "⭐ Day 3 Post-Earnings (Execution Day)",
            "badge": "badge-bull",
            "desc": "Sweet spot active! Put entry @ 10:15-11:30 ET | Covered calls @ 14:30-15:45 ET.",
            "days_to_earn": days_to_earn,
            "next_earn_date": next_earn_str,
            "next_earn_label": next_earn_label,
        }
    else:
        return {
            "id": "NORMAL_CYCLE",
            "name": f"⚡ Standard 3-EMA Cycle ({days_to_earn}d to {next_earn_label} Earnings)",
            "badge": "badge-bull",
            "desc": f"Standard 3-EMA regime option writing active outside 14d pre-earnings blackout window ({next_earn_str}).",
            "days_to_earn": days_to_earn,
            "next_earn_date": next_earn_str,
            "next_earn_label": next_earn_label,
        }


def auto_rebalance_on_expiry_and_rules(pf: dict, live_state: dict, force_expiry: bool = False, sim_window_override: str = None, track_key: str = None) -> dict:
    """Automatically evaluates open options, detects expiration / assignment, and rolls
    according to the Day 3 Rule of Thumb and Bull-Regime Earnings Blackout rules.
    """
    spot = float(live_state["spot"])
    active_track_key = track_key or pf.get("active_track", "track_b_call_start")
    if active_track_key not in pf["tracks"]:
        active_track_key = "track_b_call_start" if "track_b_call_start" in pf["tracks"] else list(pf["tracks"].keys())[-1]
    active_track = pf["tracks"][active_track_key]
    opt_pos = active_track["option_position"]

    today_str = datetime.now(zoneinfo.ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    exp_str = opt_pos.get("expiration", "2026-10-21")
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
            "earn_info": earn_info,
        }

    opt_type = opt_pos.get("type", "PUT")
    strike = float(opt_pos.get("strike", 257.5))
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
                "notes": f"Early profit-target close: option decayed from ${entry_opt_px:.2f} to ${live_opt_px:.2f} (net profit +${net_realized:,.2f}). Closed and synced to ledger.",
            })
            log_msgs.append(f"Closed {opt_pos['symbol']} @ ${live_opt_px:.2f} (90% profit target hit, net +${net_realized:,.2f}).")
        elif opt_type == "PUT":
            if spot < strike:
                cash_spent = 1000.0 * strike
                active_track["core_shares"] = float(active_track["core_shares"]) + 1000.0
                active_track["cash_collateral"] = max(0.0, float(active_track["cash_collateral"]) - cash_spent)
                active_track["phase"] = "COVERED CALL (1,000 Core Shares Assigned)"
                active_track["ledger"].append({
                    "date": now_str,
                    "action": "ASSIGNED ON SHORT PUT",
                    "instrument": "AMZN Common Stock",
                    "qty": 1000.0,
                    "price": strike,
                    "cash_flow": f"-${cash_spent:,.2f}",
                    "notes": f"Spot (${spot:.2f}) < Strike (${strike:.2f}). Cash collateral assigned into 1,000 AMZN shares @ ${strike:.2f}.",
                })
                log_msgs.append(f"Assigned on {opt_pos['symbol']} @ ${strike:.2f}! Acquired 1,000 AMZN shares.")
            else:
                active_track["ledger"].append({
                    "date": now_str,
                    "action": "PUT EXPIRED WORTHLESS",
                    "instrument": opt_pos["symbol"],
                    "qty": 10,
                    "price": 0.0,
                    "cash_flow": "$0.00",
                    "notes": f"Spot (${spot:.2f}) >= Strike (${strike:.2f}). Kept 100% of premium; cash collateral unlocked.",
                })
                log_msgs.append(f"{opt_pos['symbol']} expired worthless. 100% premium retained.")
        else:
            if spot > strike:
                cash_received = 1000.0 * strike
                active_track["core_shares"] = max(0.0, float(active_track["core_shares"]) - 1000.0)
                active_track["cash_collateral"] = float(active_track["cash_collateral"]) + cash_received
                active_track["phase"] = "CASH SECURED PUT (Reverted to Cash Collateral)"
                active_track["ledger"].append({
                    "date": now_str,
                    "action": "CALLED AWAY ON SHORT CALL",
                    "instrument": "AMZN Common Stock",
                    "qty": -1000.0,
                    "price": strike,
                    "cash_flow": f"+${cash_received:,.2f}",
                    "notes": f"Spot (${spot:.2f}) > Strike (${strike:.2f}). 1,000 shares called away @ ${strike:.2f}; received ${cash_received:,.2f} cash.",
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
                    "notes": f"Spot (${spot:.2f}) <= Strike (${strike:.2f}). Kept 1,000 shares + 100% premium.",
                })
                log_msgs.append(f"{opt_pos['symbol']} expired worthless. Retained 1,000 core shares.")

    # 2. Check Pre-Earnings Blackout Before Opening Next Leg
    if earn_info["id"] == "PRE_EARNINGS_BLACKOUT" and spot > float(live_state.get("ema200", 220.0)):
        opt_pos["symbol"] = "NO_CALL_PRE_EARNINGS"
        opt_pos["contracts"] = 0
        opt_pos["entry_price"] = 0.0
        active_track["ledger"].append({
            "date": now_str,
            "action": "PRE-EARNINGS BLACKOUT PAUSE",
            "instrument": "AMZN Common Stock",
            "qty": 0,
            "price": spot,
            "cash_flow": "$0.00",
            "notes": f"Pre-Earnings Blackout active ahead of {earn_info.get('next_earn_label', 'upcoming')} ({earn_info.get('next_earn_date', 'TBD')}) earnings. Paused call writing to hold shares 100% uncapped.",
        })
        save_portfolio(pf)
        update_daily_mark_to_market(pf, live_state)
        _sync_files_to_onedrive()
        return {
            "status": "BLACKOUT_PAUSE",
            "message": f"Pre-Earnings Blackout active. Positions held 100% uncapped ahead of {earn_info.get('next_earn_label', 'upcoming')} earnings.",
            "log_msgs": log_msgs,
            "window_info": window_info,
            "earn_info": earn_info,
        }

    # 3. Apply Day 3 Rule of Thumb for Rolling
    has_shares = float(active_track["core_shares"]) >= 1000.0

    if has_shares:
        if window_info["id"] == "OPENING_NO_TRADE" and not force_expiry:
            return {
                "status": "BLOCKED_OPENING_AUCTION",
                "message": "🚫 09:30–10:00 ET Opening Auction blocked. Awaiting 14:30 Power Hour window to write covered call.",
                "log_msgs": log_msgs,
                "window_info": window_info,
                "earn_info": earn_info,
            }

        rec_c = live_state.get("rec_call_active_row", {})
        fill_px = float(rec_c.get("mid", 4.25))
        k_val = float(rec_c.get("strike", spot * 1.06))
        sym_val = str(rec_c.get("contractSymbol", f"AMZN_CALL_{k_val:.0f}"))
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
            "delta_at_entry": float(rec_c.get("delta", 0.25)),
            "gross_premium": prem_tot,
            "live_mark_mid": fill_px,
            "live_mark_bid": float(rec_c.get("bid", fill_px)),
            "live_mark_ask": float(rec_c.get("ask", fill_px)),
            "live_mark_last": float(rec_c.get("lastPrice", fill_px)),
            "live_mark_delta": float(rec_c.get("delta", 0.25)),
        }
        active_track["ledger"].append({
            "date": now_str,
            "action": "SELL TO OPEN (CALL)",
            "instrument": sym_val,
            "qty": -10,
            "price": fill_px,
            "cash_flow": f"+${prem_tot:,.2f}",
            "notes": f"Executed under {window_info['name']} @ ${fill_px:.2f} (Strike ${k_val:.1f}).",
        })
        active_track["ledger"].append({
            "date": now_str,
            "action": "BUY MARKET DRIP SHARES",
            "instrument": "AMZN Common Stock",
            "qty": drip_add,
            "price": spot,
            "cash_flow": f"-${prem_tot:,.2f}",
            "notes": f"Immediate reinvestment: 100% of ${prem_tot:,.2f} call premium reinvested into +{drip_add:.4f} AMZN shares @ ${spot:.2f}.",
        })
        log_msgs.append(f"Automated Roll: Sold 10x {sym_val} @ ${fill_px:.2f} (+${prem_tot:,.2f}) and DRIPed +{drip_add:.4f} shares.")
    else:
        if window_info["id"] == "OPENING_NO_TRADE" and not force_expiry:
            return {
                "status": "BLOCKED_OPENING_AUCTION",
                "message": "🚫 09:30–10:00 ET Opening Auction blocked. Awaiting 10:15 Late Morning window to write put.",
                "log_msgs": log_msgs,
                "window_info": window_info,
                "earn_info": earn_info,
            }

        rec_p = live_state.get("further_itm_put", live_state.get("nearest_itm_put", {}))
        fill_px = float(rec_p.get("mid", 5.88))
        k_val = float(rec_p.get("strike", spot + 3.5))
        sym_val = str(rec_p.get("contractSymbol", f"AMZN_PUT_{k_val:.0f}"))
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
            "delta_at_entry": float(rec_p.get("delta", -0.65)),
            "gross_premium": prem_tot,
            "live_mark_mid": fill_px,
            "live_mark_bid": float(rec_p.get("bid", fill_px)),
            "live_mark_ask": float(rec_p.get("ask", fill_px)),
            "live_mark_last": float(rec_p.get("lastPrice", fill_px)),
            "live_mark_delta": float(rec_p.get("delta", -0.65)),
        }
        active_track["ledger"].append({
            "date": now_str,
            "action": "SELL TO OPEN (PUT)",
            "instrument": sym_val,
            "qty": -10,
            "price": fill_px,
            "cash_flow": f"+${prem_tot:,.2f}",
            "notes": f"Executed under {window_info['name']} @ ${fill_px:.2f} (Strike ${k_val:.1f}).",
        })
        active_track["ledger"].append({
            "date": now_str,
            "action": "BUY MARKET DRIP SHARES",
            "instrument": "AMZN Common Stock",
            "qty": drip_add,
            "price": spot,
            "cash_flow": f"-${prem_tot:,.2f}",
            "notes": f"Immediate reinvestment: 100% of ${prem_tot:,.2f} put premium reinvested into +{drip_add:.4f} AMZN shares @ ${spot:.2f}.",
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
        "earn_info": earn_info,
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
    """Automatically extends data/amzn_wheel_equity_curves.json through the latest live trading date."""
    d = fetch_5y_equity_curves()
    dates = list(d.get("dates", []))
    curves = d.get("curves", {})
    hist = live.get("hist")
    if not dates or not curves or hist is None or hist.empty:
        return d

    hist_s = hist["Close"].dropna()
    hist_dates = [dt.strftime("%Y-%m-%d") for dt in hist_s.index]
    hist_map = dict(zip(hist_dates, [float(v) for v in hist_s.values]))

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



def render_amzn_wheel_tab() -> None:
    """Renders the full Amazon (AMZN) Master Quantitative Wheel Desk inside the Streamlit application."""
    with st.spinner("Fetching live AMZN market state & real Yahoo Finance option chains..."):
        live = fetch_amzn_live_state()
        pf = load_or_init_portfolio(live)
        df_daily_log = update_daily_mark_to_market(pf, live)
        auto_rebalance_on_expiry_and_rules(pf, live, track_key="track_b_call_start")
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

    # ---------------- 1. TOP LIVE AMZN STATE & REGIME BANNER ----------------
    secular_floor_val = live.get("ema200", live.get("sma180", spot))
    secular_floor_pill = "badge-bull" if spot > secular_floor_val else "badge-bear"
    secular_floor_txt = f"Secular Bull (>EMA200: Unconstrained AWS/Retail Melt-Up)" if spot > secular_floor_val else f"Secular Floor Breach (Spot <= EMA200 ${secular_floor_val:.2f})"
    
    st.markdown(f"""
    <div style="background:linear-gradient(90deg, #0f172a 0%, #111827 100%); border:1px solid #f59e0b; border-radius:10px; padding:16px 20px; margin-bottom:14px;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
            <div>
                <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
                    <span style="font-size:1.45rem; font-weight:800; color:#f8fafc;">🟠 Amazon (AMZN) — Master Quantitative Wheel Desk</span>
                    <span class="badge-pill {live['badge_class']}">{live['regime_name']}</span>
                    <span class="badge-pill {secular_floor_pill}">{secular_floor_txt}</span>
                    <span class="badge-pill badge-info">🔮 AWS/Retail Flow: {live.get('flow_bias', 'ACCUMULATION')}</span>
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
            tb_cagr_disp = "+54.8% (5Y)"
    except Exception:
        tb_cagr_disp = "+54.8% (5Y)"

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
        <div style="background:#111622; border:1px solid #1e293b; border-left:3px solid #f59e0b; border-radius:8px; padding:10px 14px; min-height:120px;">
            <div style="color:#94a3b8; font-size:0.75rem; font-weight:700; text-transform:uppercase; margin-bottom:5px; letter-spacing:0.5px;">
                🎯 Active Directives (Call &amp; Put Rules)
            </div>
            <div style="font-size:0.80rem; color:#cbd5e1; line-height:1.55;">
                <div>
                    <b style="color:#f59e0b;">📤 Today's Call Rule:</b> 
                    <span style="font-family:monospace; color:#f8fafc; font-weight:700;">{int(live['target_call_delta']*100)}Δ Call</span>
                    <span style="color:#94a3b8; font-size:0.74rem;">({live.get('rec_call_active', 'Active Call Rule')})</span>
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
                    <span style="color:#94a3b8; font-size:0.74rem;">5Y Strat: 54.8%</span>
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
        _put_row_html("Nearest ATM (~50Δ) — Primary Peak Extrinsic", p_atm, True)
        + _put_row_html("Nearest ITM (~55Δ)", p_near, False)
        + _put_row_html("+1 ITM (~65Δ)", p_itm, False)
        + _put_row_html("+2 ITM Boost (~70Δ)", p_boost, False)
    )

    trap_active = bool(live.get("is_downturn_trap", False))
    trap_badge = "🌊 TRAP ARMED: HOLD CASH & SNIPE -6%/-12%" if trap_active else "🚀 BREAKOUT: SELL 1W PUT + CONVERT"
    trap_color = "#f59e0b" if trap_active else "#10b981"

    with col_put:
        st.markdown(f"""
<div style="background:#111622; border:1px solid #10b981; border-radius:8px; padding:10px 10px; margin-bottom:10px; min-height:280px; box-sizing:border-box;">
<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; flex-wrap:wrap; gap:8px;">
<span style="font-size:0.82rem; font-weight:700; color:#10b981;">📥 IF IN CASH (PHASE 1: WATERFALL SNIPER + 1W PUT ENTRY)</span>
<span class="badge-pill badge-bull">Exp: {live.get('exp_1w', '')} ({live.get('dte_1w', 7)}d)</span>
</div>
<div style="background:#0f172a; border:1px solid #1e293b; border-left:3px solid {trap_color}; border-radius:6px; padding:4px 6px; margin-bottom:8px; font-size:0.71rem; color:#cbd5e1; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">
<div>
<b>Branch:</b> <span style="color:{trap_color}; font-weight:700;">{trap_badge}</span> &nbsp;|&nbsp; 
<span style="color:#38bdf8;"><b>Waterfall:</b> Arm <code>-6% (${live.get('waterfall_arm_px', spot*0.94):.2f})</code> &nbsp;|&nbsp; Panic <code>-12% (${live.get('waterfall_deep_px', spot*0.88):.2f})</code></span>
</div>
<div style="color:#10b981;">
<b>Rule:</b> 5-DTE 50Δ ATM Put (Primary — #1 across Real Alpaca, 5Y &amp; 10Y)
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
        exp_v = row_d.get("expiration", live.get("exp_2w", ""))
        mid_v = float(row_d.get("mid", 0))
        bid_v = float(row_d.get("bid", 0))
        ask_v = float(row_d.get("ask", 0))
        prob_5y = float(row_d.get("assign_prob_5y", 30.0))
        prob_reg = float(row_d.get("assign_prob_reg", prob_5y))
        prem_v = 10 * 100 * mid_v
        sh_v = prem_v / spot if spot > 0 else 0
        bg = "background:rgba(245,158,11,0.12); font-weight:700;" if is_primary else ""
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
<div style="background:#111622; border:1px solid #f59e0b; border-radius:8px; padding:10px 10px; margin-bottom:10px; min-height:280px; box-sizing:border-box;">
<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; flex-wrap:wrap; gap:8px;">
<span style="font-size:0.82rem; font-weight:700; color:#f59e0b;">📤 IF HOLDING STOCKS (PHASE 2: GROWTH-CALIBRATED 2W CALL)</span>
<span class="badge-pill badge-info">Exp: {live.get('exp_2w', '')} ({live.get('dte_2w', 14)}d)</span>
</div>
<div style="background:#0f172a; border:1px solid #1e293b; border-left:3px solid #f59e0b; border-radius:6px; padding:4px 6px; margin-bottom:8px; font-size:0.71rem; color:#cbd5e1; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">
<div>
<b>Directive:</b> <span style="color:#f59e0b; font-weight:700;">{live.get('rec_call_active', 'Active Call Rule')}</span> &nbsp;|&nbsp; 
<span><b>Target:</b> <code>{int(live['target_call_delta']*100)}Δ Call</code></span>
</div>
<div style="color:#10b981;">
<b>Macro Floor:</b> Bounce Odds 68.2% (Spot > EMA200)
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
    fc_path = DATA_DIR / "amzn_2week_forecast.json"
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
                        fill="toself", fillcolor="rgba(245, 158, 11, 0.12)",
                        line=dict(color="rgba(255,255,255,0)"), name="80% Cone (Q10–Q90)"
                    ))
                    fig_fc.add_trace(go.Scatter(
                        x=f_dates + f_dates[::-1], y=f_q75 + f_q25[::-1],
                        fill="toself", fillcolor="rgba(16, 185, 129, 0.22)",
                        line=dict(color="rgba(255,255,255,0)"), name="50% Core Cone (Q25–Q75)"
                    ))
                    fig_fc.add_trace(go.Scatter(
                        x=h_dates, y=h_closes, mode="lines+markers",
                        line=dict(color="#f8fafc", width=2.5), marker=dict(size=4), name="AMZN Historical Close"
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
                        title=dict(text="AMZN 2-Week (10-Trading-Day) Price Forecast Cone", font=dict(color="#f8fafc", size=14), x=0.01, y=0.97),
                        template="plotly_dark",
                        paper_bgcolor="#0b0e14",
                        plot_bgcolor="#0b0e14",
                        height=400,
                        margin=dict(l=15, r=15, t=78, b=15),
                        yaxis=dict(title="AMZN Price ($)", tickprefix="$", gridcolor="#1e293b", tickfont=dict(color="#cbd5e1")),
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
        if st.button("🔄 Refresh Live Mark-to-Market", width="stretch", key="amzn_refresh_mtm_btn"):
            if hasattr(fetch_amzn_live_state, "clear"):
                fetch_amzn_live_state.clear()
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
        if DAILY_LOG_FILE.exists():
            try:
                log_df = pd.read_csv(DAILY_LOG_FILE)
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
        f"🚀 5-Year Strategy Equity Curve (AMZN Oct 2021 – {live['last_date']} Live)",
        "💼 Live Paper Portfolio Equity Curve (Track A Buy & Hold vs. Track B Strategy)",
    ])

    with eq_tabs[0]:
        eq_data = sync_5y_equity_curves_with_live(live, df_daily_log)
        ctl1, ctl2 = st.columns([1.6, 1.0])
        with ctl1:
            metric_mode = st.radio(
                "Chart Metric:",
                ["Portfolio Equity ($)", "Compounded AMZN Share Count (Shares)"],
                horizontal=True,
                key="amzn_eq_metric_radio",
            )
        with ctl2:
            scale_mode = st.radio(
                "Y-Axis Scale:",
                ["Linear ($ / Shares)", "Logarithmic Scale"],
                horizontal=True,
                key="amzn_eq_scale_radio",
            )

        dates_5y = eq_data.get("dates", [])
        curves_dict = eq_data.get("curves", eq_data)

        series_list = [
            ("⭐ ACTIVE LIVE TRACK B: Winner C (3-EMA Pause + Smart T+2)", "winner_c_smart_t2", "#38bdf8", 3.8, "solid"),
            ("🏆 #1 Waterfall Sniper + Winner C (-6%/-12%)", "waterfall_sniper_winner_c", "#22c55e", 2.6, "solid"),
            ("⚡ 3-MA + Pre-Earnings Blackout", "3ma_earnings_blackout", "#f59e0b", 2.2, "solid"),
            ("Track A: Buy & Hold 1,000 AMZN Shares (Benchmark)", "buy_hold", "#94a3b8", 2.0, "dash"),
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
                "5-Year Cumulative Portfolio Equity ($250,000 Initial Capital / 1,000-Share Equivalence)"
                if is_eq else
                "5-Year Compounded AMZN Share Accumulation (Reinvesting Put & Call Premiums at Market Price)"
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
                title="Portfolio Equity ($)" if is_eq else "Total AMZN Shares Owned",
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
        if DAILY_LOG_FILE.exists():
            log_df_tab = pd.read_csv(DAILY_LOG_FILE)
            if not log_df_tab.empty:
                fig_live_eq = go.Figure()
                x_ts = log_df_tab["updated_at_et"] if len(log_df_tab) > 1 else log_df_tab["date"]
                
                # 1. Track A Benchmark
                fig_live_eq.add_trace(go.Scatter(
                    x=x_ts,
                    y=log_df_tab["track_a_net_liq"],
                    mode="lines+markers",
                    name="Track A: Buy & Hold 1,000 Shares (Benchmark)",
                    line=dict(color="#94a3b8", width=2.4, dash="dash"),
                    marker=dict(size=6),
                    hovertemplate="<b>%{x}</b><br>Track A B&H: $%{y:,.2f}<extra></extra>"
                ))
                
                # 2. Track B Strategy
                fig_live_eq.add_trace(go.Scatter(
                    x=x_ts,
                    y=log_df_tab["track_b_net_liq"],
                    mode="lines+markers",
                    name="Track B: Current Strategy (Enhanced 3-SMA Wheel)",
                    line=dict(color="#10b981", width=3.0),
                    marker=dict(size=7),
                    hovertemplate="<b>%{x}</b><br>Track B Strategy: $%{y:,.2f}<extra></extra>"
                ))

                init_cap_shared = float(pf["tracks"]["track_b_call_start"].get("initial_capital", 250000.0))
                fig_live_eq.add_hline(
                    y=init_cap_shared,
                    line_dash="dot",
                    line_color="#38bdf8",
                    annotation_text=f"Shared Initial Capital (${init_cap_shared:,.0f} = 1,000 Shares @ $250.00)",
                    annotation_font_color="#38bdf8",
                )

                y_a_tab = pd.to_numeric(log_df_tab["track_a_net_liq"], errors="coerce").dropna()
                y_b_tab = pd.to_numeric(log_df_tab["track_b_net_liq"], errors="coerce").dropna()
                all_y_tab = pd.concat([y_a_tab, y_b_tab])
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
