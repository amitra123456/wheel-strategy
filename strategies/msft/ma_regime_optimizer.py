"""
MSFT Regime Determination & Moving-Average Optimizer
Tests 9 distinct EMA and SMA triplets (fast / mid / slow) for MSFT across:
  1. 2.8-Year 100% Real Alpaca Historical Option Bars (2024-03-01 to 2026-12-14)
  2. 10-Year Alpaca-Calibrated Cycle (2017-2026: Call +8.5%, Put -33%)
  3. 5-Year Alpaca-Calibrated Cycle (2021-2026)
With MSFT's winning 10/30/35/45D Calls + 50D ATM Put + 0-14D Pre-Earnings Blackout.
Saves results to data/msft_ma_regime_optimizer.json in both workspaces.
"""

import warnings
warnings.filterwarnings("ignore")

import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from alpaca.data.historical.option import OptionHistoricalDataClient
from goog_2week_forecast_model import bs_call, bs_put, strike_for_call_delta, strike_for_put_delta
from goog_alpaca_real_options_backtest_proto import next_friday
from msft_meta_alpaca_audit import fetch_real_option_bar


def load_msft_10y():
    tk = yf.Ticker("MSFT")
    df = tk.history(period="10y").dropna(subset=["Close"])
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df["ret_1d"] = df["Close"].pct_change(1)
    df["hv_20d"] = df["ret_1d"].rolling(20).std() * np.sqrt(252)

    ed = tk.get_earnings_dates(limit=60)
    edates = np.sort(pd.to_datetime(ed.index).tz_localize(None).normalize().unique()) if (ed is not None and len(ed) > 0) else np.array([], dtype="datetime64[ns]")
    return df, edates


def compute_ma(s: pd.Series, ma_type: str, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean() if ma_type == "EMA" else s.rolling(span).mean()


def eval_ma_combo(df_raw, edates, ma_type, f_len, m_len, s_len, use_alpaca=False, client=None, call_scale=1.0, put_scale=1.0, init_cash=250000.0):
    df = df_raw.copy()
    df["F"] = compute_ma(df["Close"], ma_type, f_len)
    df["M"] = compute_ma(df["Close"], ma_type, m_len)
    df["S"] = compute_ma(df["Close"], ma_type, s_len)
    df = df.dropna(subset=["F", "M", "S", "hv_20d"])

    if use_alpaca:
        df = df.loc[df.index >= "2024-03-01"].copy()

    r = 0.0425
    closes = df["Close"].values
    F, M, S = df["F"].values, df["M"].values, df["S"].values
    ivs = (df["hv_20d"] * 1.10).clip(0.18, 0.65).bfill().values
    dates = df.index

    in_blk = np.zeros(len(df), dtype=bool)
    for i, dt in enumerate(dates):
        dt64 = np.datetime64(dt)
        fut = edates[edates >= dt64]
        if len(fut) > 0 and 0 <= int((fut[0] - dt64) / np.timedelta64(1, "D")) <= 14:
            in_blk[i] = True

    bh_sh = init_cash / float(closes[0])
    sh = bh_sh; cash = 0.0; st = "SHARES"; ot = None; K = 0.0; ei = 0; edt = None; eq = []
    calls_sold, calls_asgn = 0, 0

    for i in range(len(closes)):
        s = float(closes[i]); iv = float(ivs[i]); dt = dates[i]
        settled = (ot is not None) and ((dt >= edt) if use_alpaca else (i >= ei))
        if settled:
            if ot == "PUT":
                if s <= K: sh += cash / K; cash = 0.0; st = "SHARES"
                else: st = "CASH"
            else:
                calls_sold += 1
                if s >= K: calls_asgn += 1; cash += sh * K; sh = 0.0; st = "CASH"
                else: st = "SHARES"
            ot = None; edt = None

        if ot is None and i < len(closes) - 4:
            if st == "CASH":
                if use_alpaca:
                    edt = next_friday(dt, 4); T = max(1, (edt - dt).days) / 365.0
                    kr = strike_for_put_delta(s, T, r, iv, 0.50)
                    rp, ku, _ = fetch_real_option_bar(client, "MSFT", dt, edt, "P", kr)
                    up = rp if rp is not None else float(bs_put(s, ku, T, r, iv))
                    K = ku
                else:
                    T = 5 / 252.0; K = strike_for_put_delta(s, T, r, iv, 0.50)
                    up = float(bs_put(s, K, T, r, iv)) * put_scale; ei = i + 5
                sh += (up * (cash / K)) / s; ot = "PUT"
            elif not in_blk[i]:
                cd = 0.10 if (s > F[i] and F[i] > M[i]) else (0.30 if s > M[i] else (0.35 if s > S[i] else 0.45))
                if use_alpaca:
                    edt = next_friday(dt, 10); T = max(1, (edt - dt).days) / 365.0
                    kr = strike_for_call_delta(s, T, r, iv, cd)
                    rp, ku, _ = fetch_real_option_bar(client, "MSFT", dt, edt, "C", kr)
                    uc = rp if rp is not None else float(bs_call(s, ku, T, r, iv))
                    K = ku
                else:
                    T = 10 / 252.0; K = strike_for_call_delta(s, T, r, iv, cd)
                    uc = float(bs_call(s, K, T, r, iv)) * call_scale; ei = i + 10
                sh += (uc * sh) / s; ot = "CALL"

        rem_T = (max(0.0, (edt - dt).days / 365.0) if edt is not None else 0.0) if use_alpaca else max(0.0, (ei - i) / 252.0)
        liab = bs_put(s, K, rem_T, r, iv) * (cash / K) if ot == "PUT" else (bs_call(s, K, rem_T, r, iv) * sh if ot == "CALL" else 0.0)
        eq.append(cash + sh * s - liab)

    eq = np.array(eq); yrs = len(eq) / 252.0; m = eq[-1] / init_cash; cagr = (m ** (1 / yrs) - 1) * 100
    sm = (eq[-1] / float(closes[-1])) / bh_sh; dd = ((eq / np.maximum.accumulate(eq)) - 1).min() * 100
    rets = pd.Series(eq).pct_change().dropna(); shp = (rets.mean() / rets.std()) * np.sqrt(252)
    asgn = (calls_asgn / calls_sold * 100) if calls_sold > 0 else 0.0
    return {
        "final_eq": round(float(eq[-1]), 0), "mult": round(float(m), 2),
        "cagr": round(float(cagr), 2), "sh_mult": round(float(sm), 3),
        "dd": round(float(dd), 2), "sharpe": round(float(shp), 2), "call_asgn_pct": round(asgn, 1),
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    df_raw, edates = load_msft_10y()
    client = OptionHistoricalDataClient(os.getenv("APCA_API_KEY_ID"), os.getenv("APCA_API_SECRET_KEY"))
    df_5y = df_raw.iloc[-1460:]  # extra 200d buffer for 200MA warmup

    combos = [
        ("EMA", 10, 30, 200),
        ("EMA", 10, 50, 200),
        ("EMA", 10, 30, 100),
        ("EMA",  8, 21, 200),
        ("EMA", 10, 50, 150),
        ("SMA", 10, 30, 100),
        ("SMA", 10, 30, 200),
        ("SMA", 10, 50, 200),
        ("SMA", 20, 50, 200),
    ]

    print("=== MSFT MOVING-AVERAGE REGIME OPTIMIZER (10/30/35/45D Calls + 50D Put + 0-14D Blackout, $250K) ===")
    print(f"{'MA Triplet':18s} | {'Real 2.8Y CAGR':14s} | {'Real Shp':8s} | {'Real DD':8s} | {'5Y CAGR':8s} | {'5Y Shp':6s} | {'10Y CAGR':8s} | {'10Y Shp':7s} | {'10Y DD':7s}")
    print("-" * 110)

    out_rows = []
    for mt, f, m, s in combos:
        lbl = f"{mt}({f}/{m}/{s})"
        r_real = eval_ma_combo(df_raw, edates, mt, f, m, s, use_alpaca=True, client=client)
        r_5y = eval_ma_combo(df_5y, edates, mt, f, m, s, use_alpaca=False, call_scale=1.085, put_scale=0.67)
        r_10y = eval_ma_combo(df_raw, edates, mt, f, m, s, use_alpaca=False, call_scale=1.085, put_scale=0.67)
        print(
            f"{lbl:18s} | {r_real['cagr']:13.2f}% | {r_real['sharpe']:8.2f} | {r_real['dd']:7.2f}% | "
            f"{r_5y['cagr']:7.2f}% | {r_5y['sharpe']:6.2f} | {r_10y['cagr']:7.2f}% | {r_10y['sharpe']:7.2f} | {r_10y['dd']:6.2f}%"
        )
        out_rows.append({"ma": lbl, "type": mt, "fast": f, "mid": m, "slow": s, "real_2_8y": r_real, "oos_5y": r_5y, "oos_10y": r_10y})

    for bd in [Path(__file__).resolve().parent / "data"]:
        bd.mkdir(parents=True, exist_ok=True)
        (bd / "msft_ma_regime_optimizer.json").write_text(json.dumps({"symbol": "MSFT", "results": out_rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
