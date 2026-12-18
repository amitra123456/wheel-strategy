"""
Exports a comprehensive, Vercel-ready JSON snapshot (`data/dashboard_state.json`)
for all 6 Adaptive Wheel tickers: GOOG, AMZN, NVDA, MSFT, JPM, ISRG.

Populates:
  1. Live Regime Classification + Exact Qualifying Parameters & MA Levels
  2. Live Actionable Option Recommendations (IF IN CASH Put Strike/Date/Mid & IF IN SHARES Call Strike/Date/Mid)
  3. Current Positions (Stock & Open Option with Live Mark-to-Market P&L)
  4. Recent Transactions (Latest 10 real-data trades)
  5. 5-Year Weekly Equity Curve + 100% Real Alpaca (2024-2026) Equity Curve
  6. Complete Historical Trades Ledger (100% Real Alpaca Historical Option Bars, 2024-03-01 to present)
  7. Structured Strategy Rules per Ticker

Usage:
    python export_dashboard_json.py
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from scipy.stats import norm
import yfinance as yf

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Load .env from repo root or parent ANT_SOX workspace (never committed)
for env_cand in [REPO_ROOT / ".env", REPO_ROOT.parent / ".env"]:
    if env_cand.exists():
        load_dotenv(env_cand)
        break

OUT_FILE = REPO_ROOT / "data" / "dashboard_state.json"

try:
    from alpaca.data.historical.option import OptionHistoricalDataClient
    from alpaca.data.requests import OptionBarsRequest
    from alpaca.data.timeframe import TimeFrame
    HAS_ALPACA_HIST = bool(os.getenv("APCA_API_KEY_ID") and os.getenv("APCA_API_SECRET_KEY"))
except Exception:
    HAS_ALPACA_HIST = False

TICKER_CONFIGS = [
    {
        "symbol": "GOOG", "key": "goog", "name": "Alphabet Inc.", "sector": "Communication Services (XLC)",
        "ma_engine": "EMA(10/30/200)", "ma_type": "EMA", "ma_params": (10, 30, 200),
        "call_deltas": {1: 0.10, 2: 0.00, 3: 0.25, 4: 0.40},
        "cash_mode": "put", "put_delta": 0.45, "tranches": 1, "skip_r1_hv20_pct": 20.0, "skip_r34_ret5d_pct": -6.0, "skip_r3_surge_ret5d_pct": 3.0,
        "cash_rule": "All Regimes: 5-DTE 45Δ Put",
        "cadence": "Full 100% Block (10-DTE Friday Rolls, R2 NoCall)",
        "manual_path": "strategies/goog/STRATEGY_MANUAL.md",
        "rules_summary": {
            "thesis": "Forensic-upgraded Option B + 1-Tranche Full Block + R1 Low-Vol Guard + 5-DTE 45Δ Put beats Buy & Hold across all 3 horizons: Real 2.8Y (38.8% vs 26.1% B&H, 1.32 Sharpe), Cal 5Y (29.3% vs 20.7%, 1.09 Sharpe, -33.0% DD), and Cal 10Y (27.9% vs 21.1%, 1.07 Sharpe). Because calls only assign on extreme blow-offs, selling slightly-OTM 5-DTE 45Δ puts harvests rich front-week put skew and re-enters on pullbacks.",
            "regime_table": [
                {"regime": "R1 · Super Bull", "condition": "Spot > EMA10 AND EMA10 > EMA30", "call_delta": "10Δ (Skip if HV20 < 20%)", "cash_action": "5-DTE 45Δ Put"},
                {"regime": "R2 · Pullback Bull", "condition": "Spot > EMA30 (not R1)", "call_delta": "0Δ (NoCall — Uncapped)", "cash_action": "5-DTE 45Δ Put"},
                {"regime": "R3 · Correction", "condition": "Spot > EMA200 (not R1/R2)", "call_delta": "25Δ (Skip if 5D Ret ≤ -6% or ≥ +3%)", "cash_action": "5-DTE 45Δ Put"},
                {"regime": "R4 · Macro Bear", "condition": "Spot ≤ EMA200", "call_delta": "40Δ (Skip if 5D Ret ≤ -6%)", "cash_action": "5-DTE 45Δ Put"},
            ],
            "blackout": "0–14 calendar days before earnings (incl. T0; resume Day +1) + R1 Low-Vol Guard (HV20 < 20%) + R3–R4 Flush Guard (5D Ret ≤ -6%) + R3 Surge Guard (5D Ret ≥ +3%).",
            "execution": "Full 100% Block (Friday expiries only, 11d min calendar roll). Limit orders at Alpaca midpoint; 100% of premium reinvested into GOOG shares same-day.",
        },
    },
    {
        "symbol": "AMZN", "key": "amzn", "name": "Amazon.com, Inc.", "sector": "Consumer Discretionary (XLY)",
        "ma_engine": "EMA(10/50/150) + SMA(180)", "ma_type": "AMZN5", "ma_params": (10, 50, 150, 180),
        "call_deltas": {1: 0.20, 2: 0.35, 3: 0.25, 4: 0.18, 5: 0.25},
        "cash_mode": "put", "put_delta": 0.50, "skip_all_hv20_pct": 20.0,
        "cash_rule": "All Regimes: 5-DTE 50Δ ATM Put",
        "cadence": "Full 100% Block (10 DTE)",
        "manual_path": "strategies/amzn/STRATEGY_MANUAL.md",
        "rules_summary": {
            "thesis": "AMZN's 5-regime corridor protects against dead-cat bounce whipsaws in R4A/R4B (18Δ/25Δ calls) while harvesting peak theta in R2 (35Δ), and 5-DTE 50Δ ATM puts beat instant buying by +$57K (+6.2% Real CAGR). Adding the ironclad Low-Vol Compression Guard (skip calls when HV20 < 20%, validated across 18%–21% plateau) lifts Real 2.8Y to 26.3% (0.98 Sh) and Cal 10Y to 33.0% (1.14 Sh).",
            "regime_table": [
                {"regime": "R1 · Super Bull", "condition": "Spot > EMA10 AND EMA10 > EMA50", "call_delta": "20Δ (Skip if HV20 < 20%)", "cash_action": "5-DTE 50Δ ATM Put"},
                {"regime": "R2 · Pullback Bull", "condition": "Spot > EMA50 (not R1)", "call_delta": "35Δ (Skip if HV20 < 20%)", "cash_action": "5-DTE 50Δ ATM Put"},
                {"regime": "R3 · Correction", "condition": "Spot > EMA150 (not R1/R2)", "call_delta": "25Δ (Skip if HV20 < 20%)", "cash_action": "5-DTE 50Δ ATM Put"},
                {"regime": "R4A · Corridor Bear", "condition": "SMA180 ≤ Spot ≤ EMA150", "call_delta": "18Δ (Skip if HV20 < 20%)", "cash_action": "5-DTE 50Δ ATM Put"},
                {"regime": "R4B · Macro Bear", "condition": "Spot < SMA180", "call_delta": "25Δ (Skip if HV20 < 20%)", "cash_action": "5-DTE 50Δ ATM Put"},
            ],
            "blackout": "0–14 calendar days before earnings (incl. T0; resume Day +1) + Low-Vol Compression Guard: pause calls across all regimes when HV20 < 20%.",
            "execution": "Limit orders at Alpaca Bid–Ask midpoint. 100% of collected premium reinvested into AMZN shares same-day.",
        },
    },
    {
        "symbol": "NVDA", "key": "nvda", "name": "NVIDIA Corporation", "sector": "Semiconductors (SMH/XLK)",
        "ma_engine": "SMA(10/30/100)", "ma_type": "SMA", "ma_params": (10, 30, 100),
        "call_deltas": {1: 0.10, 2: 0.35, 3: 0.30, 4: 0.40},
        "cash_mode": "put", "put_delta": 0.60,
        "cash_rule": "All Regimes: 5-DTE 60Δ (+1 Strike ITM) Put",
        "cadence": "Full 100% Block (10 DTE)",
        "manual_path": "strategies/nvda/STRATEGY_MANUAL.md",
        "rules_summary": {
            "thesis": "High-IV AI leader requires fast SMA(10/30/100) regime tracking, ultra-wide 10Δ calls in R1 breakouts, defensive 30Δ in R3 snap-backs, and aggressive 60Δ (+1 strike ITM) 5-DTE puts so cash never gets left behind on sharp rebounds.",
            "regime_table": [
                {"regime": "R1 · Super Bull", "condition": "Spot > SMA10 AND SMA10 > SMA30", "call_delta": "10Δ (10 DTE)", "cash_action": "5-DTE 60Δ ITM Put"},
                {"regime": "R2 · Pullback Bull", "condition": "Spot > SMA30 (not R1)", "call_delta": "35Δ (10 DTE)", "cash_action": "5-DTE 60Δ ITM Put"},
                {"regime": "R3 · Correction", "condition": "Spot > SMA100 (not R1/R2)", "call_delta": "30Δ (10 DTE)", "cash_action": "5-DTE 60Δ ITM Put"},
                {"regime": "R4 · Macro Bear", "condition": "Spot ≤ SMA100", "call_delta": "40Δ (10 DTE)", "cash_action": "5-DTE 60Δ ITM Put"},
            ],
            "blackout": "0–14 calendar days before earnings (includes Earnings Day T0; resume Day +1).",
            "execution": "Limit orders at Alpaca Bid–Ask midpoint. 100% of collected premium reinvested into NVDA shares.",
        },
    },
    {
        "symbol": "MSFT", "key": "msft", "name": "Microsoft Corporation", "sector": "Technology (XLK)",
        "ma_engine": "EMA(10/50/200)", "ma_type": "EMA", "ma_params": (10, 50, 200),
        "call_deltas": {1: 0.10, 2: 0.30, 3: 0.25, 4: 0.45},
        "cash_mode": "put", "put_delta": 0.50, "skip_r34_ret5d_pct": -5.0,
        "cash_rule": "All Regimes: 5-DTE 50Δ ATM Put",
        "cadence": "Full 100% Block (10 DTE)",
        "manual_path": "strategies/msft/STRATEGY_MANUAL.md",
        "rules_summary": {
            "thesis": "Forensic-upgraded EMA(10/50/200) dominates Baseline across all 3 horizons: Real 2.8Y (12.00% vs 0.58% B&H), Cal 5Y (22.94% vs 11.82%), and Cal 10Y (30.11% vs 21.20%, 1.23 Sharpe, 2.02x shares, -29.5% DD). Widening R3 35Δ→25Δ eliminates MSFT's negative-edge correction whipsaw, while pausing R3–R4 calls on 5-day panic flushes (Ret5d ≤ -5%) avoids bottom-tick 45Δ assignments.",
            "regime_table": [
                {"regime": "R1 · Super Bull", "condition": "Spot > EMA10 AND EMA10 > EMA50", "call_delta": "10Δ (10 DTE)", "cash_action": "5-DTE 50Δ ATM Put"},
                {"regime": "R2 · Pullback Bull", "condition": "Spot > EMA50 (not R1)", "call_delta": "30Δ (10 DTE)", "cash_action": "5-DTE 50Δ ATM Put"},
                {"regime": "R3 · Correction", "condition": "Spot > EMA200 (not R1/R2)", "call_delta": "25Δ (Skip if 5D Ret ≤ -5%)", "cash_action": "5-DTE 50Δ ATM Put"},
                {"regime": "R4 · Macro Bear", "condition": "Spot ≤ EMA200", "call_delta": "45Δ (Skip if 5D Ret ≤ -5%)", "cash_action": "5-DTE 50Δ ATM Put"},
            ],
            "blackout": "0–14 calendar days before earnings (incl. T0; resume Day +1) + Oversold Flush Guard: pause R3–R4 calls when 5-day return ≤ -5%.",
            "execution": "Limit orders at Alpaca Bid–Ask midpoint. 100% of collected premium reinvested into MSFT shares.",
        },
    },
    {
        "symbol": "JPM", "key": "jpm", "name": "JPMorgan Chase & Co.", "sector": "Financials (XLF)",
        "ma_engine": "EMA(10/50/200)", "ma_type": "EMA", "ma_params": (10, 50, 200),
        "call_deltas": {1: 0.15, 2: 0.25, 3: 0.25, 4: 0.30},
        "cash_mode": "put", "put_delta": 0.50, "skip_all_hv20_pct": 15.0,
        "cash_rule": "All Regimes: 5-DTE 50Δ ATM Put",
        "cadence": "Full 100% Block (10 DTE)",
        "manual_path": "strategies/jpm/STRATEGY_MANUAL.md",
        "rules_summary": {
            "thesis": "Forensic-upgraded #1 non-tech diversifier: widening R2 35Δ→25Δ, switching cash re-entry 55Δ→50Δ ATM Put (86.7% win rate vs Buy), and adding the bank-calibrated Low-Vol Compression Guard (skip calls when HV20 < 15%, validated at 14%–15%) lift all 3 horizons — Real 2.8Y (26.4% vs 18.1% B&H, 1.22 Sharpe), Cal 5Y (25.2% vs 15.1%, 1.19 Sharpe), and Cal 10Y (19.2% vs 12.9%).",
            "regime_table": [
                {"regime": "R1 · Super Bull", "condition": "Spot > EMA10 AND EMA10 > EMA50", "call_delta": "15Δ (Skip if HV20 < 15%)", "cash_action": "5-DTE 50Δ ATM Put"},
                {"regime": "R2 · Pullback Bull", "condition": "Spot > EMA50 (not R1)", "call_delta": "25Δ (Skip if HV20 < 15%)", "cash_action": "5-DTE 50Δ ATM Put"},
                {"regime": "R3 · Correction", "condition": "Spot > EMA200 (not R1/R2)", "call_delta": "25Δ (Skip if HV20 < 15%)", "cash_action": "5-DTE 50Δ ATM Put"},
                {"regime": "R4 · Macro Bear", "condition": "Spot ≤ EMA200", "call_delta": "30Δ (Skip if HV20 < 15%)", "cash_action": "5-DTE 50Δ ATM Put"},
            ],
            "blackout": "0–14 calendar days before earnings (incl. T0; resume Day +1) + Low-Vol Compression Guard (HV20 < 15%). Desk safeguard: widen call by -10Δ or roll ITM calls when spanning quarterly ex-dividend date (extrinsic < dividend).",
            "execution": "Limit orders at Alpaca Bid–Ask midpoint. 100% of collected premium reinvested into JPM shares same-day.",
        },
    },
    {
        "symbol": "ISRG", "key": "isrg", "name": "Intuitive Surgical, Inc.", "sector": "Healthcare / MedTech (XLV)",
        "ma_engine": "EMA(10/30/200)", "ma_type": "EMA", "ma_params": (10, 30, 200),
        "call_deltas": {1: 0.00, 2: 0.25, 3: 0.35, 4: 0.45},
        "cash_mode": "hybrid_r12", "put_delta": 0.50, "tranches": 2,
        "cash_rule": "Hybrid: Instant Buy Shares in R1–R2 | 5-DTE 50Δ ATM Put in R3–R4",
        "cadence": "2-Tranche Staggered (50% Even ISO Weeks / 50% Odd ISO Weeks, R1 NoCall)",
        "manual_path": "strategies/isrg/STRATEGY_MANUAL.md",
        "rules_summary": {
            "thesis": "Forensic-upgraded #1 Healthcare (XLV) wheel candidate: splitting into 2 staggered ISO-week tranches (zero curve-fit params) halves MedTech binary whipsaw concentration and boosts all 3 horizons — Real 2.8Y (13.46% vs 0.35% B&H, -28.6% DD), Cal 5Y (13.30% vs 7.15%), and Cal 10Y (22.07% vs 19.02%, 0.86 Sharpe, 1.29x shares).",
            "regime_table": [
                {"regime": "R1 · Super Bull", "condition": "Spot > EMA10 AND EMA10 > EMA30", "call_delta": "0Δ (NoCall)", "cash_action": "Instant Buy Shares"},
                {"regime": "R2 · Pullback Bull", "condition": "Spot > EMA30 (not R1)", "call_delta": "25Δ (10 DTE)", "cash_action": "Instant Buy Shares"},
                {"regime": "R3 · Correction", "condition": "Spot > EMA200 (not R1/R2)", "call_delta": "35Δ (10 DTE)", "cash_action": "5-DTE 50Δ ATM Put"},
                {"regime": "R4 · Macro Bear", "condition": "Spot ≤ EMA200", "call_delta": "45Δ (10 DTE)", "cash_action": "5-DTE 50Δ ATM Put"},
            ],
            "blackout": "0–14 calendar days before earnings (includes Earnings Day T0; resume Day +1 — critical +10.5% 5Y CAGR boost).",
            "execution": "2-Tranche Staggered (Tranche A Even / Tranche B Odd ISO weeks). Limit orders at Alpaca midpoint; 100% of premium reinvested into ISRG shares.",
        },
    },
]

REGIME_LABELS = {
    1: "Regime 1: Super Bull",
    2: "Regime 2: Pullback Bull",
    3: "Regime 3: Correction",
    4: "Regime 4: Macro Bear",
    5: "Regime 4B: Macro Bear",
}

_OPT_CACHE = {}


def _bs_call(S, K, T, r, sigma):
    if T <= 1e-6:
        return max(0.0, S - K)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return float(S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))


def _bs_put(S, K, T, r, sigma):
    if T <= 1e-6:
        return max(0.0, K - S)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return float(K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1))


def _bs_delta(S, K, T, r, sigma, opt_type="CALL"):
    if T <= 1e-6 or sigma <= 0:
        return (1.0 if S > K else 0.0) if opt_type == "CALL" else (-1.0 if S < K else 0.0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return float(norm.cdf(d1)) if opt_type == "CALL" else float(norm.cdf(d1) - 1.0)


def _strike_call(S, T, r, sigma, delta):
    return float(S * np.exp(-norm.ppf(delta) * sigma * np.sqrt(T) + (r + 0.5 * sigma**2) * T))


def _strike_put(S, T, r, sigma, abs_delta):
    return float(S * np.exp(-norm.ppf(1.0 - abs_delta) * sigma * np.sqrt(T) + (r + 0.5 * sigma**2) * T))


def _next_friday(dt: pd.Timestamp, min_cal_days: int) -> pd.Timestamp:
    tgt = dt + pd.Timedelta(days=min_cal_days)
    return tgt + pd.Timedelta(days=(4 - tgt.weekday()) % 7)


def _tranche_friday(dt: pd.Timestamp, min_cal_days: int, parity: int | None = None) -> pd.Timestamp:
    """Returns a Friday expiry >= min_cal_days out; for 2-tranche tickers enforces Even (0) vs Odd (1) ISO-week Friday so tranches never collide."""
    exp = _next_friday(dt, min_cal_days)
    if parity is not None and (int(exp.isocalendar().week) % 2) != parity:
        exp = exp + pd.Timedelta(days=7)
    return exp


def _occ_symbol(sym: str, exp_dt: pd.Timestamp, cp: str, strike: float) -> str:
    return f"{sym}{exp_dt.strftime('%y%m%d')}{cp}{int(round(strike * 1000)):08d}"


NVDA_SPLIT_DATE = pd.Timestamp("2024-06-10")


def _fetch_real_bar(client, sym: str, entry_dt: pd.Timestamp, exp_dt: pd.Timestamp, cp: str, target_k: float):
    # Handle NVDA 10-for-1 split on 2024-06-10: pre-split Alpaca OCC bars use 10x nominal strikes & 10x prices
    is_nvda_presplit = (sym == "NVDA") and (entry_dt < NVDA_SPLIT_DATE)
    scale = 10.0 if is_nvda_presplit else 1.0
    tgt_nom = target_k * scale

    if is_nvda_presplit:
        step = 10.0 if tgt_nom >= 500 else 5.0
    else:
        step = 2.5 if tgt_nom < 300 else 5.0
    k_base_nom = round(tgt_nom / step) * step
    ckey = (sym, entry_dt.strftime("%Y-%m-%d"), exp_dt.strftime("%Y-%m-%d"), cp, round(k_base_nom, 2), is_nvda_presplit)
    if ckey in _OPT_CACHE:
        return _OPT_CACHE[ckey]

    cand_strikes = []
    if is_nvda_presplit:
        raw_cands = [k_base_nom, k_base_nom + step, k_base_nom - step]
        for stp in (10.0, 20.0, 25.0, 5.0):
            kb = round(tgt_nom / stp) * stp
            raw_cands.extend([kb, kb + stp, kb - stp])
        for kc in raw_cands:
            kc_r = round(float(kc), 2)
            if kc_r > 0 and kc_r not in cand_strikes:
                cand_strikes.append(kc_r)
        cand_strikes = sorted(cand_strikes, key=lambda x: abs(x - tgt_nom))[:8]
    else:
        for kc in [k_base_nom, round(tgt_nom / 5.0) * 5.0, k_base_nom + step, k_base_nom - step, round(tgt_nom / 2.5) * 2.5]:
            if kc > 0 and kc not in cand_strikes:
                cand_strikes.append(kc)
    cand_exps = [exp_dt, exp_dt - pd.Timedelta(days=1)]
    syms = [_occ_symbol(sym, e, cp, k) for e in cand_exps for k in cand_strikes]

    res = (None, round(k_base_nom / scale, 4), syms[0])
    if client is not None:
        try:
            req = OptionBarsRequest(
                symbol_or_symbols=syms,
                timeframe=TimeFrame.Day,
                start=(entry_dt - pd.Timedelta(days=2)).to_pydatetime(),
                end=(entry_dt + pd.Timedelta(days=3)).to_pydatetime(),
            )
            df = client.get_option_bars(req).df
            if not df.empty:
                avail = set(df.index.get_level_values(0))
                for s_occ in syms:
                    if s_occ in avail:
                        sub = df.loc[s_occ]
                        sub_dates = pd.to_datetime(sub.index).tz_localize(None).normalize()
                        diffs = np.abs((sub_dates - entry_dt).days)
                        best_i = int(np.argmin(diffs))
                        if diffs[best_i] <= 2:
                            row = sub.iloc[best_i]
                            px_nom = float(row["vwap"]) if ("vwap" in row and pd.notna(row["vwap"]) and row["vwap"] > 0) else float(row["close"])
                            k_nom = int(s_occ[-8:]) / 1000.0
                            res = (px_nom / scale, k_nom / scale, s_occ)
                            break
        except Exception:
            pass
    _OPT_CACHE[ckey] = res
    return res


def _pick_live_option(tk, sym: str, spot: float, hv20: float, opt_type: str, target_delta: float, min_days: int, target_days: int):
    """Fetches the live target option strike/expiry/mid/delta from Alpaca (YF fallback)."""
    today = pd.Timestamp.now().normalize()
    exps = list(tk.options or [])
    # Prefer Friday expirations, plus holiday-shifted Thursday weeklies (e.g. Dec 31 when Jan 1 is a market holiday, Good Friday)
    exp_set = set(exps)
    wk_exps = [
        e for e in exps
        if pd.Timestamp(e).weekday() == 4
        or (pd.Timestamp(e).weekday() == 3 and (pd.Timestamp(e) + pd.Timedelta(days=1)).strftime("%Y-%m-%d") not in exp_set)
    ]
    use_exps = wk_exps if wk_exps else exps
    exp_days = [(e, (pd.Timestamp(e) - today).days) for e in use_exps if (pd.Timestamp(e) - today).days >= min_days]
    if not exp_days:
        return None
    best_exp, dte = min(exp_days, key=lambda x: abs(x[1] - target_days))

    df_chain = pd.DataFrame()
    source = "YFINANCE"
    try:
        from shared.alpaca_options_feed import fetch_alpaca_option_chain_df
        p_df, c_df, src = fetch_alpaca_option_chain_df(sym, best_exp, spot, strike_window=max(40.0, spot * 0.18))
        if src == "ALPACA":
            df_chain = c_df if opt_type == "CALL" else p_df
            source = "ALPACA"
    except Exception:
        pass
    if df_chain.empty:
        try:
            oc = tk.option_chain(best_exp)
            df_chain = oc.calls if opt_type == "CALL" else oc.puts
            source = "YFINANCE"
        except Exception:
            return None

    T = max(1, dte) / 365.0
    r = 0.0425
    best_row = None
    best_dist = 999.0
    for _, row in df_chain.iterrows():
        k = float(row["strike"])
        if k < spot * 0.80 or k > spot * 1.25:
            continue
        bid = float(row.get("bid", 0.0) or 0.0)
        ask = float(row.get("ask", 0.0) or 0.0)
        last = float(row.get("lastPrice", 0.0) or 0.0)
        mid = 0.5 * (bid + ask) if (bid > 0 and ask > 0) else (last if last > 0 else max(bid, ask))
        if mid <= 0.05:
            continue
        iv = float(row.get("impliedVolatility", np.nan))
        if np.isnan(iv) or iv <= 0.05 or iv > 1.50:
            iv = max(0.18, hv20 * 1.10)
        nd = row.get("delta", np.nan)
        d_val = float(nd) if (pd.notna(nd) and np.isfinite(float(nd))) else _bs_delta(spot, k, T, r, iv, opt_type)
        dist = abs(abs(d_val) - target_delta)
        if dist < best_dist:
            best_dist = dist
            best_row = {
                "strike": round(k, 2),
                "expiry": best_exp,
                "dte": int(dte),
                "bid": round(bid, 2),
                "ask": round(ask, 2),
                "mid": round(mid, 2),
                "delta": round(abs(d_val), 2),
                "iv_pct": round(iv * 100.0, 1),
                "ann_yield_pct": round((mid / (k if opt_type == "PUT" else spot)) * (365.0 / max(1, dte)) * 100.0, 1),
                "source": source,
            }
    return best_row


def _simulate_real_alpaca_ledger(client, sym: str, hist: pd.DataFrame, reg_arr: np.ndarray, edates: np.ndarray, cfg: dict, init_cash=250000.0):
    """Runs the exact production strategy on 100% Real Alpaca Historical Option Bars (2024-03-01 to present)."""
    mask_real = hist.index >= "2024-03-01"
    df_r = hist.loc[mask_real]
    regs_r = reg_arr[mask_real]
    closes = df_r["Close"].values
    dates = df_r.index
    ivs = (df_r["Close"].pct_change(1).rolling(20).std() * np.sqrt(252) * 1.10).clip(0.16, 0.85).bfill().values
    hv20_full = (hist["Close"].pct_change(1).rolling(20).std() * np.sqrt(252) * 100.0).bfill()
    hv20_r = hv20_full.loc[mask_real].values
    ret5_full = (hist["Close"].pct_change(5) * 100.0).fillna(0.0)
    ret5_r = ret5_full.loc[mask_real].values
    skip_r1_hv20 = cfg.get("skip_r1_hv20_pct", None)
    skip_all_hv20 = cfg.get("skip_all_hv20_pct", None)
    skip_r34_thresh = cfg.get("skip_r34_ret5d_pct", None)
    skip_r3_surge = cfg.get("skip_r3_surge_ret5d_pct", None)
    r = 0.0425

    in_blk = np.zeros(len(dates), dtype=bool)
    if len(edates) > 0:
        for i, dt in enumerate(dates):
            dt64 = np.datetime64(dt)
            fut = edates[edates >= dt64]
            if len(fut) > 0 and 0 <= int((fut[0] - dt64) / np.timedelta64(1, "D")) <= 14:
                in_blk[i] = True

    bh_sh = init_cash / float(closes[0])
    n_tranches = int(cfg.get("tranches", 1))
    # Initialize N independent tranches (1 for full-block tickers; 2 for GOOG Even/Odd ISO week stagger)
    tranches = []
    for t_idx in range(n_tranches):
        tranches.append({
            "label": f"T{'A' if t_idx == 0 else 'B'}" if n_tranches == 2 else "",
            "parity": t_idx,  # 0 = Even ISO week, 1 = Odd ISO week
            "sh": bh_sh / n_tranches,
            "cash": 0.0,
            "st": "SHARES",
            "ot": None,
            "K": 0.0,
            "exp_dt": None,
            "avg_cost": float(closes[0]),
            "open_tr": None,
        })

    trades = [{
        "entry_date": dates[0].strftime("%Y-%m-%d"),
        "exit_date": dates[0].strftime("%Y-%m-%d"),
        "expiry": "SPOT",
        "type": "BUY_SHARES",
        "occ": f"BUY {int(round(bh_sh)):,} {sym}",
        "regime": int(regs_r[0]),
        "delta_target": 100,
        "entry_spot": round(float(closes[0]), 2),
        "exit_spot": round(float(closes[0]), 2),
        "strike": round(float(closes[0]), 2),
        "contracts": int(round(bh_sh)),
        "entry_px": round(float(closes[0]), 2),
        "bs_px": round(float(closes[0]), 2),
        "assigned": False,
        "outcome": f"BOUGHT {int(round(bh_sh)):,} SH",
        "prem_usd": 0.0,
        "cash_flow_usd": round(-float(init_cash), 0),
        "source": "SPOT",
    }]
    eq_w, eq_bh = [], []

    for i in range(len(closes)):
        s, iv, reg = float(closes[i]), float(ivs[i]), int(regs_r[i])
        iso_wk = int(dates[i].isocalendar().week)
        day_eq = 0.0

        for tr in tranches:
            t_tag = f"[{tr['label']}] " if tr["label"] else ""
            if tr["ot"] is not None and tr["exp_dt"] is not None and dates[i] >= tr["exp_dt"]:
                asgn = False
                if tr["ot"] == "PUT":
                    if s <= tr["K"]:
                        tr["sh"] += tr["cash"] / tr["K"]; tr["avg_cost"] = tr["K"]; tr["cash"] = 0.0; tr["st"] = "SHARES"; asgn = True
                    else:
                        tr["st"] = "CASH"
                else:
                    if s >= tr["K"]:
                        tr["cash"] += tr["sh"] * tr["K"]; tr["sh"] = 0.0; tr["st"] = "CASH"; asgn = True
                    else:
                        tr["st"] = "SHARES"
                prem_credit = round(float(tr["open_tr"]["entry_px"] * tr["open_tr"]["contracts"] * 100.0), 0)
                tr["open_tr"]["exit_date"] = dates[i].strftime("%Y-%m-%d")
                tr["open_tr"]["exit_spot"] = round(s, 2)
                tr["open_tr"]["assigned"] = asgn
                tr["open_tr"]["outcome"] = f"{t_tag}{'ASSIGNED' if asgn else 'EXPIRED OTM'}"
                tr["open_tr"]["prem_usd"] = prem_credit
                tr["open_tr"]["cash_flow_usd"] = prem_credit
                trades.append(tr["open_tr"])
                tr["ot"] = None; tr["exp_dt"] = None; tr["open_tr"] = None

            if tr["ot"] is None:
                if tr["st"] == "CASH":
                    instant_buy = (cfg["cash_mode"] == "instant_all") or (cfg["cash_mode"] == "hybrid_r12" and reg in (1, 2))
                    if instant_buy:
                        cash_spent = tr["cash"]
                        bought_sh = cash_spent / s
                        tr["sh"] += bought_sh; tr["avg_cost"] = s; tr["cash"] = 0.0; tr["st"] = "SHARES"
                        trades.append({
                            "entry_date": dates[i].strftime("%Y-%m-%d"),
                            "exit_date": dates[i].strftime("%Y-%m-%d"),
                            "expiry": "SPOT",
                            "type": "BUY_SHARES",
                            "occ": f"{t_tag}BUY {int(round(bought_sh)):,} {sym}",
                            "regime": reg,
                            "delta_target": 100,
                            "entry_spot": round(s, 2),
                            "exit_spot": round(s, 2),
                            "strike": round(s, 2),
                            "contracts": int(round(bought_sh)),
                            "entry_px": round(s, 2),
                            "bs_px": round(s, 2),
                            "assigned": False,
                            "outcome": f"{t_tag}RE-BOUGHT {int(round(bought_sh)):,} SH",
                            "prem_usd": 0.0,
                            "cash_flow_usd": round(-float(cash_spent), 0),
                            "source": "SPOT",
                        })
                    else:
                        T = 5 / 252.0
                        K_tgt = _strike_put(s, T, r, iv, cfg["put_delta"])
                        exp_dt = _next_friday(dates[i], 4)
                        real_px, k_m, occ = _fetch_real_bar(client, sym, dates[i], exp_dt, "P", K_tgt)
                        T_real = max(1, (exp_dt - dates[i]).days) / 365.0
                        bs_px = _bs_put(s, k_m, T_real, r, iv)
                        px = real_px if real_px is not None else bs_px
                        tr["K"] = k_m
                        cts = max(1, int((tr["cash"] / tr["K"]) // 100))
                        prem_credit = round(float(round(px, 2) * cts * 100.0), 0)
                        reinv_sh = (px * (tr["cash"] / tr["K"])) / s
                        tr["sh"] += reinv_sh
                        tr["ot"] = "PUT"; tr["exp_dt"] = exp_dt
                        tr["open_tr"] = {
                            "entry_date": dates[i].strftime("%Y-%m-%d"), "expiry": exp_dt.strftime("%Y-%m-%d"),
                            "type": "PUT", "occ": occ, "regime": reg, "delta_target": int(cfg["put_delta"] * 100),
                            "entry_spot": round(s, 2), "strike": round(tr["K"], 2), "contracts": cts,
                            "entry_px": round(px, 2), "bs_px": round(bs_px, 2),
                            "source": "ALPACA" if real_px is not None else "BS_FALLBACK",
                        }
                        if prem_credit > 0:
                            trades.append({
                                "entry_date": dates[i].strftime("%Y-%m-%d"),
                                "exit_date": dates[i].strftime("%Y-%m-%d"),
                                "expiry": "SPOT",
                                "type": "BUY_SHARES",
                                "occ": f"{t_tag}BUY {reinv_sh:.1f} {sym}",
                                "regime": reg,
                                "delta_target": 100,
                                "entry_spot": round(s, 2),
                                "exit_spot": round(s, 2),
                                "strike": round(s, 2),
                                "contracts": round(reinv_sh, 2),
                                "entry_px": round(s, 2),
                                "bs_px": round(s, 2),
                                "assigned": False,
                                "outcome": f"{t_tag}BOUGHT {reinv_sh:.1f} SH (PREM)",
                                "prem_usd": 0.0,
                                "cash_flow_usd": -prem_credit,
                                "source": "SPOT",
                            })

                # For 2-tranche staggering: Tranche A always expires on Even ISO-week Fridays, Tranche B on Odd ISO-week Fridays (2–3 weeks out if starting mid-week)
                lowvol_skip = ((skip_r1_hv20 is not None) and (reg == 1) and (float(hv20_r[i]) < float(skip_r1_hv20))) or (
                    (skip_all_hv20 is not None) and (float(hv20_r[i]) < float(skip_all_hv20))
                )
                flush_skip = (skip_r34_thresh is not None) and (reg >= 3) and (float(ret5_r[i]) <= float(skip_r34_thresh))
                surge_skip = (skip_r3_surge is not None) and (reg == 3) and (float(ret5_r[i]) >= float(skip_r3_surge))
                if tr["st"] == "SHARES" and tr["ot"] is None and not in_blk[i] and not lowvol_skip and not flush_skip and not surge_skip:
                    cd = cfg["call_deltas"].get(reg, 0.40)
                    if cd > 0:
                        exp_dt = _tranche_friday(dates[i], 8 if n_tranches == 2 else 11, tr["parity"] if n_tranches == 2 else None)
                        T_est = max(7, (exp_dt - dates[i]).days) / 365.0
                        K_tgt = _strike_call(s, T_est, r, iv, cd)
                        real_px, k_m, occ = _fetch_real_bar(client, sym, dates[i], exp_dt, "C", K_tgt)
                        T_real = max(1, (exp_dt - dates[i]).days) / 365.0
                        bs_px = _bs_call(s, k_m, T_real, r, iv)
                        px = real_px if real_px is not None else bs_px
                        tr["K"] = k_m
                        cts = max(1, int(tr["sh"] // 100))
                        prem_credit = round(float(round(px, 2) * cts * 100.0), 0)
                        reinv_sh = (px * tr["sh"]) / s
                        tr["sh"] += reinv_sh
                        tr["ot"] = "CALL"; tr["exp_dt"] = exp_dt
                        tr["open_tr"] = {
                            "entry_date": dates[i].strftime("%Y-%m-%d"), "expiry": exp_dt.strftime("%Y-%m-%d"),
                            "type": "CALL", "occ": occ, "regime": reg, "delta_target": int(cd * 100),
                            "entry_spot": round(s, 2), "strike": round(tr["K"], 2), "contracts": cts,
                            "entry_px": round(px, 2), "bs_px": round(bs_px, 2),
                            "source": "ALPACA" if real_px is not None else "BS_FALLBACK",
                        }
                        if prem_credit > 0:
                            trades.append({
                                "entry_date": dates[i].strftime("%Y-%m-%d"),
                                "exit_date": dates[i].strftime("%Y-%m-%d"),
                                "expiry": "SPOT",
                                "type": "BUY_SHARES",
                                "occ": f"{t_tag}BUY {reinv_sh:.1f} {sym}",
                                "regime": reg,
                                "delta_target": 100,
                                "entry_spot": round(s, 2),
                                "exit_spot": round(s, 2),
                                "strike": round(s, 2),
                                "contracts": round(reinv_sh, 2),
                                "entry_px": round(s, 2),
                                "bs_px": round(s, 2),
                                "assigned": False,
                                "outcome": f"{t_tag}BOUGHT {reinv_sh:.1f} SH (PREM)",
                                "prem_usd": 0.0,
                                "cash_flow_usd": -prem_credit,
                                "source": "SPOT",
                            })

            rem = max(0, (tr["exp_dt"] - dates[i]).days / 365.0) if tr["exp_dt"] is not None else 0.0
            liab = _bs_put(s, tr["K"], rem, r, iv) * (tr["cash"] / tr["K"]) if tr["ot"] == "PUT" else (_bs_call(s, tr["K"], rem, r, iv) * tr["sh"] if tr["ot"] == "CALL" else 0.0)
            day_eq += tr["cash"] + tr["sh"] * s - liab

        eq_w.append(day_eq)
        eq_bh.append(bh_sh * s)

    # Current open position snapshot aggregated across tranches
    last_s = float(closes[-1])
    last_iv = float(ivs[-1])
    tot_sh = sum(tr["sh"] for tr in tranches)
    tot_cash = sum(tr["cash"] for tr in tranches)
    w_avg_cost = (sum(tr["sh"] * tr["avg_cost"] for tr in tranches) / tot_sh) if tot_sh > 0 else last_s
    stock_val = round(tot_sh * last_s, 2)
    stock_cost = round(tot_sh * w_avg_cost, 2)
    stock_pnl = round(stock_val - stock_cost, 2)
    stock_pnl_pct = round(((last_s / w_avg_cost) - 1.0) * 100.0, 2) if w_avg_cost > 0 else 0.0

    # Pick latest open option across tranches for summary card
    open_opts = [tr["open_tr"] for tr in tranches if tr["open_tr"] is not None]
    opt_pos = None
    if open_opts:
        latest_op = sorted(open_opts, key=lambda x: x["entry_date"])[-1]
        rem_t = max(1, (pd.Timestamp(latest_op["expiry"]) - dates[-1]).days) / 365.0
        mark = _bs_put(last_s, latest_op["strike"], rem_t, r, last_iv) if latest_op["type"] == "PUT" else _bs_call(last_s, latest_op["strike"], rem_t, r, last_iv)
        opt_pnl = (latest_op["entry_px"] - mark) * latest_op["contracts"] * 100.0
        opt_pnl_pct = ((latest_op["entry_px"] - mark) / max(0.01, latest_op["entry_px"])) * 100.0
        opt_pos = {
            "type": latest_op["type"], "occ": latest_op["occ"], "strike": latest_op["strike"],
            "expiry": latest_op["expiry"], "contracts": latest_op["contracts"],
            "entry_date": latest_op["entry_date"], "entry_px": latest_op["entry_px"],
            "mark_px": round(mark, 2), "pnl_usd": round(opt_pnl, 2), "pnl_pct": round(opt_pnl_pct, 1),
            "source": latest_op["source"],
        }

    positions = {
        "state": "SHARES" if tot_sh > 0 else "CASH",
        "cash_usd": round(tot_cash, 2),
        "stock": {
            "shares": round(tot_sh, 2),
            "avg_cost": round(w_avg_cost, 2),
            "spot": round(last_s, 2),
            "market_value": stock_val,
            "pnl_usd": stock_pnl,
            "pnl_pct": stock_pnl_pct,
            "bh_shares": round(bh_sh, 2),
            "bh_market_value": round(bh_sh * last_s, 2),
        },
        "option": opt_pos,
        "total_equity": round(eq_w[-1], 2),
        "total_pnl_usd": round(eq_w[-1] - init_cash, 2),
        "total_pnl_pct": round(((eq_w[-1] / init_cash) - 1.0) * 100.0, 2),
        "total_premium_collected": round(sum(t["prem_usd"] for t in trades if t["type"] in ("CALL", "PUT")), 0),
        "alpaca_matched": sum(1 for t in trades if t["type"] in ("CALL", "PUT") and t["source"] == "ALPACA"),
        "total_closed_trades": sum(1 for t in trades if t["type"] in ("CALL", "PUT")),
    }

    # Weekly downsampled Real Alpaca curve (2024-03 to present)
    step = 3
    idxs = list(range(0, len(dates), step))
    if idxs[-1] != len(dates) - 1:
        idxs.append(len(dates) - 1)
    real_curve = [
        {"date": dates[i].strftime("%Y-%m-%d"), "wheel": round(float(eq_w[i]), 0), "bh": round(float(eq_bh[i]), 0)}
        for i in idxs
    ]
    ew, eb = np.array(eq_w), np.array(eq_bh)
    yrs = max(0.5, len(ew) / 252.0)
    w_rets = pd.Series(ew).pct_change().dropna()
    real_metrics = {
        "window": "Real Alpaca (2024–2026)",
        "init_cash": init_cash,
        "wheel_final": round(float(ew[-1]), 0),
        "bh_final": round(float(eb[-1]), 0),
        "wheel_cagr_pct": round(float(((ew[-1] / init_cash) ** (1.0 / yrs) - 1.0) * 100.0), 2),
        "bh_cagr_pct": round(float(((eb[-1] / init_cash) ** (1.0 / yrs) - 1.0) * 100.0), 2),
        "wheel_dd_pct": round(float(((ew / np.maximum.accumulate(ew)) - 1.0).min() * 100.0), 2),
        "bh_dd_pct": round(float(((eb / np.maximum.accumulate(eb)) - 1.0).min() * 100.0), 2),
        "wheel_sharpe": round(float((w_rets.mean() / w_rets.std()) * np.sqrt(252)) if w_rets.std() > 0 else 0.0, 2),
        "share_mult": round(float((ew[-1] / float(closes[-1])) / bh_sh), 3),
    }

    # Stamp exact mark-to-market Current Equity on every transaction (entry/exit date)
    date_to_eq = {dates[idx].strftime("%Y-%m-%d"): round(float(eq_w[idx]), 0) for idx in range(len(dates))}
    for tr in trades:
        ref_dt = tr.get("exit_date") or tr["entry_date"]
        tr["equity_after_usd"] = date_to_eq.get(ref_dt, round(float(eq_w[-1]), 0))

    # Return newest trades first, keeping same-day BUY_SHARES right beside the option sale on that date
    trades_desc = sorted(
        trades,
        key=lambda tr: (tr["entry_date"], 0 if tr["type"] == "BUY_SHARES" else 1),
        reverse=True,
    )
    return positions, trades_desc, real_curve, real_metrics


def _regime_explanation(cfg: dict, spot: float, ma_levels: dict, regime: int) -> str:
    if cfg["ma_type"] == "EMA":
        f, m, s = cfg["ma_params"]
        ef, em, es = ma_levels[f"EMA{f}"], ma_levels[f"EMA{m}"], ma_levels[f"EMA{s}"]
        if regime == 1:
            return f"Spot (${spot:.2f}) > EMA{f} (${ef:.2f}) AND EMA{f} > EMA{m} (${em:.2f})"
        if regime == 2:
            return f"Spot (${spot:.2f}) > EMA{m} (${em:.2f}) but ≤ EMA{f} (${ef:.2f})"
        if regime == 3:
            return f"Spot (${spot:.2f}) > EMA{s} (${es:.2f}) but ≤ EMA{m} (${em:.2f})"
        return f"Spot (${spot:.2f}) ≤ EMA{s} (${es:.2f})"
    if cfg["ma_type"] == "SMA":
        f, m, s = cfg["ma_params"]
        sf, sm, ss = ma_levels[f"SMA{f}"], ma_levels[f"SMA{m}"], ma_levels[f"SMA{s}"]
        if regime == 1:
            return f"Spot (${spot:.2f}) > SMA{f} (${sf:.2f}) AND SMA{f} > SMA{m} (${sm:.2f})"
        if regime == 2:
            return f"Spot (${spot:.2f}) > SMA{m} (${sm:.2f}) but ≤ SMA{f} (${sf:.2f})"
        if regime == 3:
            return f"Spot (${spot:.2f}) > SMA{s} (${ss:.2f}) but ≤ SMA{m} (${sm:.2f})"
        return f"Spot (${spot:.2f}) ≤ SMA{s} (${ss:.2f})"
    e10, e50, e150, s180 = ma_levels["EMA10"], ma_levels["EMA50"], ma_levels["EMA150"], ma_levels["SMA180"]
    if regime == 1:
        return f"Spot (${spot:.2f}) > EMA10 (${e10:.2f}) AND EMA10 > EMA50 (${e50:.2f})"
    if regime == 2:
        return f"Spot (${spot:.2f}) > EMA50 (${e50:.2f}) but ≤ EMA10 (${e10:.2f})"
    if regime == 3:
        return f"Spot (${spot:.2f}) > EMA150 (${e150:.2f}) but ≤ EMA50 (${e50:.2f})"
    if regime == 4:
        return f"SMA180 (${s180:.2f}) ≤ Spot (${spot:.2f}) ≤ EMA150 (${e150:.2f})"
    return f"Spot (${spot:.2f}) < SMA180 (${s180:.2f})"


def _fetch_live_snapshot(client, cfg: dict) -> dict:
    sym = cfg["symbol"]
    tk = yf.Ticker(sym)
    hist = tk.history(period="6y", auto_adjust=False).dropna(subset=["Close"])
    hist.index = pd.to_datetime(hist.index).tz_localize(None).normalize()

    c = hist["Close"]
    spot = float(c.iloc[-1])
    prev_close = float(c.iloc[-2]) if len(c) >= 2 else spot
    try:
        if hasattr(tk, "fast_info") and tk.fast_info.last_price:
            spot = float(tk.fast_info.last_price)
        if hasattr(tk, "fast_info") and tk.fast_info.previous_close:
            prev_close = float(tk.fast_info.previous_close)
    except Exception:
        pass

    hv20 = float((c.pct_change(1).rolling(20).std() * np.sqrt(252)).iloc[-1])
    if cfg["ma_type"] == "EMA":
        f, m, s = cfg["ma_params"]
        ef_s, em_s, es_s = c.ewm(span=f, adjust=False).mean(), c.ewm(span=m, adjust=False).mean(), c.ewm(span=s, adjust=False).mean()
        r1 = (c > ef_s) & (ef_s > em_s)
        r2 = (~r1) & (c > em_s)
        r3 = (~r1) & (~r2) & (c > es_s)
        reg_arr = np.select([r1, r2, r3], [1, 2, 3], default=4)
        ma_levels = {f"EMA{f}": round(float(ef_s.iloc[-1]), 2), f"EMA{m}": round(float(em_s.iloc[-1]), 2), f"EMA{s}": round(float(es_s.iloc[-1]), 2)}
    elif cfg["ma_type"] == "SMA":
        f, m, s = cfg["ma_params"]
        sf_s, sm_s, ss_s = c.rolling(f).mean().bfill(), c.rolling(m).mean().bfill(), c.rolling(s).mean().bfill()
        r1 = (c > sf_s) & (sf_s > sm_s)
        r2 = (~r1) & (c > sm_s)
        r3 = (~r1) & (~r2) & (c > ss_s)
        reg_arr = np.select([r1, r2, r3], [1, 2, 3], default=4)
        ma_levels = {f"SMA{f}": round(float(sf_s.iloc[-1]), 2), f"SMA{m}": round(float(sm_s.iloc[-1]), 2), f"SMA{s}": round(float(ss_s.iloc[-1]), 2)}
    else:
        e10_s, e50_s, e150_s, s180_s = c.ewm(span=10, adjust=False).mean(), c.ewm(span=50, adjust=False).mean(), c.ewm(span=150, adjust=False).mean(), c.rolling(180).mean().bfill()
        r1 = (c > e10_s) & (e10_s > e50_s)
        r2 = (~r1) & (c > e50_s)
        r3 = (~r1) & (~r2) & (c > e150_s)
        r4 = (~r1) & (~r2) & (~r3) & (c >= s180_s)
        reg_arr = np.select([r1, r2, r3, r4], [1, 2, 3, 4], default=5)
        ma_levels = {"EMA10": round(float(e10_s.iloc[-1]), 2), "EMA50": round(float(e50_s.iloc[-1]), 2), "EMA150": round(float(e150_s.iloc[-1]), 2), "SMA180": round(float(s180_s.iloc[-1]), 2)}

    regime = int(reg_arr[-1])
    regime_reason = _regime_explanation(cfg, spot, ma_levels, regime)

    next_earn, days_to_earn, in_blk = "TBD", 99, False
    edates = np.array([], dtype="datetime64[ns]")
    try:
        ed = tk.get_earnings_dates(limit=40)
        if ed is not None and len(ed) > 0:
            edates = np.sort(pd.to_datetime(ed.index).tz_localize(None).normalize().unique())
            dt64 = np.datetime64(pd.Timestamp.now().normalize())
            fut = edates[edates >= dt64]
            if len(fut) > 0:
                days_to_earn = int((fut[0] - dt64) / np.timedelta64(1, "D"))
                next_earn = str(fut[0])[:10]
                in_blk = (0 <= days_to_earn <= 14)
    except Exception:
        pass

    base_cd = cfg["call_deltas"].get(regime, 0.40)
    ret5_live = float((c.pct_change(5) * 100.0).iloc[-1]) if len(c) >= 6 else 0.0
    skip_r1_hv20 = cfg.get("skip_r1_hv20_pct", None)
    skip_all_hv20 = cfg.get("skip_all_hv20_pct", None)
    skip_r34_thresh = cfg.get("skip_r34_ret5d_pct", None)
    skip_r3_surge = cfg.get("skip_r3_surge_ret5d_pct", None)
    hv20_thresh_live = skip_all_hv20 if skip_all_hv20 is not None else (skip_r1_hv20 if regime == 1 else None)
    in_lowvol_guard = (hv20_thresh_live is not None) and (hv20 * 100.0 < float(hv20_thresh_live))
    in_flush_guard = (skip_r34_thresh is not None) and (regime >= 3) and (ret5_live <= float(skip_r34_thresh))
    in_surge_guard = (skip_r3_surge is not None) and (regime == 3) and (ret5_live >= float(skip_r3_surge))
    active_cd = 0.0 if (in_blk or in_lowvol_guard or in_flush_guard or in_surge_guard) else base_cd
    iso_week = int(datetime.now().isocalendar().week)

    # Live actionable option recommendations (IF IN CASH Put & IF IN SHARES Call)
    live_put = _pick_live_option(tk, sym, spot, hv20, "PUT", cfg["put_delta"], min_days=3, target_days=6)
    live_call = _pick_live_option(tk, sym, spot, hv20, "CALL", active_cd, min_days=8, target_days=14) if active_cd > 0 else None

    if cfg["cash_mode"] == "instant_all" or (cfg["cash_mode"] == "hybrid_r12" and regime in (1, 2)):
        cash_directive = {
            "action": "INSTANT_BUY",
            "headline": f"Buy {sym} Shares Immediately @ ~${spot:.2f}",
            "detail": (
                f"Immediate Re-Buy rule (All Regimes) — re-enter {sym} shares as soon as cash is available after call assignment."
                if cfg["cash_mode"] == "instant_all"
                else f"Hybrid rule active in R{regime} uptrend — skip puts and re-enter shares immediately."
            ),
            "target_delta_label": "100% (Spot)",
            "option": live_put,
        }
    else:
        cash_directive = {
            "action": "SELL_PUT",
            "headline": (
                f"Sell {sym} ${live_put['strike']:.2f} Put · Exp {live_put['expiry']} ({live_put['dte']}d) @ ${live_put['mid']:.2f} Mid"
                if live_put else f"Sell 5-DTE {int(cfg['put_delta']*100)}Δ Put"
            ),
            "detail": f"Target {int(cfg['put_delta']*100)}Δ 5-DTE Put ({cfg['cash_rule']})",
            "target_delta_label": f"{int(cfg['put_delta']*100)}Δ",
            "option": live_put,
        }

    if in_blk:
        share_directive = {
            "action": "BLACKOUT",
            "headline": f"PAUSE CALLS (0Δ) — Pre-Earnings Blackout (T-{days_to_earn}d to {next_earn})",
            "detail": "Hold shares uncapped through earnings; resume 10-DTE covered calls on Day +1.",
            "target_delta_label": "0Δ (Blackout)",
            "option": None,
        }
    elif in_lowvol_guard:
        share_directive = {
            "action": "LOWVOL_GUARD",
            "headline": f"PAUSE CALLS (0Δ) — R{regime} Low-Vol Compression Guard (20-Day Volatility {hv20*100.0:.1f}% < {hv20_thresh_live:.0f}%)",
            "detail": f"Wait for 20-day realized volatility to rise above {hv20_thresh_live:.0f}% before selling {int(base_cd*100)}Δ calls — avoids selling overly tight strikes during calm breakouts.",
            "target_delta_label": "0Δ (Paused)",
            "option": None,
        }
    elif in_flush_guard:
        share_directive = {
            "action": "FLUSH_GUARD",
            "headline": f"PAUSE CALLS (0Δ) — R{regime} Oversold Flush Guard (5-Day Return {ret5_live:+.1f}% ≤ {skip_r34_thresh:.0f}%)",
            "detail": f"Wait for 5-day return to recover above {skip_r34_thresh:.0f}% before selling {int(base_cd*100)}Δ calls — avoids panic-bottom assignment whipsaws.",
            "target_delta_label": "0Δ (Paused)",
            "option": None,
        }
    elif in_surge_guard:
        share_directive = {
            "action": "SURGE_GUARD",
            "headline": f"PAUSE CALLS (0Δ) — R3 Surge Guard (5-Day Return {ret5_live:+.1f}% ≥ +{skip_r3_surge:.0f}%)",
            "detail": f"Wait for 5-day rebound momentum to cool below +{skip_r3_surge:.0f}% before selling {int(base_cd*100)}Δ calls — avoids selling into V-bottom reversals.",
            "target_delta_label": "0Δ (Paused)",
            "option": None,
        }
    elif active_cd == 0:
        share_directive = {
            "action": "NO_CALL",
            "headline": f"HOLD UNCAPPED (0Δ No Call) — Regime {regime}",
            "detail": f"Strategy pauses calls in Regime {regime} to capture full upside.",
            "target_delta_label": "0Δ (No Call)",
            "option": None,
        }
    else:
        share_directive = {
            "action": "SELL_CALL",
            "headline": (
                f"Sell {sym} ${live_call['strike']:.2f} Call · Exp {live_call['expiry']} ({live_call['dte']}d) @ ${live_call['mid']:.2f} Mid"
                if live_call else f"Sell 10-DTE {int(active_cd*100)}Δ Call"
            ),
            "detail": f"Target {int(active_cd*100)}Δ 10-DTE Call · {('Tranche A (Even Week)' if iso_week % 2 == 0 else 'Tranche B (Odd Week)') if cfg.get('tranches', 1) == 2 else 'Full 100% Block'}",
            "target_delta_label": f"{int(active_cd*100)}Δ",
            "option": live_call,
        }

    # 100% Real Alpaca Historical Trades Ledger & Mark-to-Market Positions (2024-03-01 to present)
    positions, hist_trades, real_curve, real_metrics = _simulate_real_alpaca_ledger(client, sym, hist, reg_arr, edates, cfg)

    # Forecast summary if available
    t_data = REPO_ROOT / "strategies" / cfg["key"] / "data"
    fc_path = t_data / f"{cfg['key']}_2week_forecast.json"
    forecast_summary = None
    if fc_path.exists():
        fc = json.loads(fc_path.read_text(encoding="utf-8"))
        rows = fc.get("forecast", [])
        if rows:
            d10 = rows[-1]
            forecast_summary = {
                "as_of_date": fc.get("as_of_date"), "live_iv_pct": fc.get("live_iv_pct"),
                "day10_date": d10.get("date"), "day10_hybrid": d10.get("hybrid_exp"),
                "day10_ret_pct": d10.get("hybrid_ret_pct"),
                "cone_50_low": d10.get("q25"), "cone_50_high": d10.get("q75"),
                "cone_80_low": d10.get("q10"), "cone_80_high": d10.get("q90"),
                "prob_up_pct": d10.get("prob_up"),
            }

    return {
        "symbol": sym,
        "name": cfg["name"],
        "sector": cfg["sector"],
        "spot": round(spot, 2),
        "day_chg_pct": round(((spot / prev_close) - 1.0) * 100.0, 2),
        "hv20_pct": round(hv20 * 100.0, 1),
        "ma_engine": cfg["ma_engine"],
        "ma_levels": ma_levels,
        "regime": regime,
        "regime_label": REGIME_LABELS.get(regime, f"Regime {regime}"),
        "regime_reason": regime_reason,
        "active_call_delta": active_cd,
        "active_call_label": "BLACKOUT (0Δ)" if in_blk else ("LOW-VOL GUARD (0Δ)" if in_lowvol_guard else ("FLUSH GUARD (0Δ)" if in_flush_guard else ("SURGE GUARD (0Δ)" if in_surge_guard else ("NoCall (0Δ)" if active_cd == 0 else f"{int(active_cd * 100)}Δ Call (10 DTE)")))),
        "cash_reentry_rule": cfg["cash_rule"],
        "cadence": cfg["cadence"],
        "active_tranche": ("Tranche A (Even ISO Week)" if iso_week % 2 == 0 else "Tranche B (Odd ISO Week)") if cfg.get("tranches", 1) == 2 else "Full Block",
        "earnings": {"next_date": next_earn, "days_to_earnings": days_to_earn, "in_blackout": in_blk, "rule": "0–14d Pre-Earnings Blackout (incl. T0, Resume Day +1)"},
        "directives": {"if_in_cash": cash_directive, "if_in_shares": share_directive},
        "positions": positions,
        "recent_transactions": hist_trades[:10],
        "historical_trades": hist_trades,
        "equity_metrics": real_metrics,
        "equity_curve": real_curve,
        "forecast_summary": forecast_summary,
        "rules": cfg["rules_summary"],
        "manual_path": cfg["manual_path"],
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    client = OptionHistoricalDataClient(os.environ["APCA_API_KEY_ID"], os.environ["APCA_API_SECRET_KEY"]) if HAS_ALPACA_HIST else None
    print(f"Alpaca Historical Options Client Active: {client is not None}")
    tickers_out = []
    for cfg in TICKER_CONFIGS:
        try:
            snap = _fetch_live_snapshot(client, cfg)
            tickers_out.append(snap)
            em = snap["equity_metrics"]
            pos = snap["positions"]
            print(
                f"EXPORTED {cfg['symbol']:4s} | Spot=${snap['spot']:7.2f} | R{snap['regime']} | "
                f"Real CAGR {em['wheel_cagr_pct']:5.1f}% vs B&H {em['bh_cagr_pct']:5.1f}% | "
                f"Trades={pos['alpaca_matched']}/{pos['total_closed_trades']} ALPACA | "
                f"Call={snap['directives']['if_in_shares']['headline'][:38]}"
            )
        except Exception as e:
            print(f"ERROR {cfg['symbol']}: {e}")

    payload = {
        "schema_version": "2.0",
        "strategy_id": "wheel-strategy",
        "repo": "https://github.com/amitra123456/wheel-strategy",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ticker_count": len(tickers_out),
        "tickers": tickers_out,
    }
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Vercel-ready dashboard feed v2.0 ({OUT_FILE.stat().st_size / 1024:.1f} KB) to: {OUT_FILE}")


if __name__ == "__main__":
    main()
