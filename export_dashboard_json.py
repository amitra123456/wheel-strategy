"""
Exports a single standardized, Vercel-ready JSON snapshot (`data/dashboard_state.json`)
aggregating live regime state, active call/put rules, earnings blackout status,
10-year ML + TimesFM 2-week forecast cones, and paper portfolio metrics for all
6 Adaptive Wheel tickers: GOOG, AMZN, NVDA, MSFT, JPM, ISRG.

Usage:
    python export_dashboard_json.py
"""
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf

REPO_ROOT = Path(__file__).resolve().parent
OUT_FILE = REPO_ROOT / "data" / "dashboard_state.json"

TICKER_CONFIGS = [
    {
        "symbol": "GOOG", "key": "goog", "sector": "Communication Services (XLC)",
        "ma_engine": "EMA(10/30/200)", "ma_type": "EMA", "ma_params": (10, 30, 200),
        "call_deltas": {1: 0.10, 2: 0.30, 3: 0.40, 4: 0.50},
        "cash_rule": "Hybrid: Instant Buy R1–R2 | 5-DTE 50Δ ATM Put R3–R4",
        "cadence": "2-Tranche Staggered (50% Even / 50% Odd ISO Weeks)",
        "manual_path": "strategies/goog/STRATEGY_MANUAL.md",
    },
    {
        "symbol": "AMZN", "key": "amzn", "sector": "Consumer Discretionary (XLY)",
        "ma_engine": "EMA(10/50/150) + SMA(180)", "ma_type": "AMZN5", "ma_params": (10, 50, 150, 180),
        "call_deltas": {1: 0.20, 2: 0.35, 3: 0.25, 4: 0.18, 5: 0.25},
        "cash_rule": "All Regimes: 5-DTE 50Δ ATM Put",
        "cadence": "Full 100% Block (10 DTE)",
        "manual_path": "strategies/amzn/STRATEGY_MANUAL.md",
    },
    {
        "symbol": "NVDA", "key": "nvda", "sector": "Semiconductors (SMH/XLK)",
        "ma_engine": "SMA(10/30/100)", "ma_type": "SMA", "ma_params": (10, 30, 100),
        "call_deltas": {1: 0.10, 2: 0.35, 3: 0.30, 4: 0.40},
        "cash_rule": "All Regimes: 5-DTE 60Δ (+1 Strike ITM) Put",
        "cadence": "Full 100% Block (10 DTE)",
        "manual_path": "strategies/nvda/STRATEGY_MANUAL.md",
    },
    {
        "symbol": "MSFT", "key": "msft", "sector": "Technology (XLK)",
        "ma_engine": "EMA(10/50/200)", "ma_type": "EMA", "ma_params": (10, 50, 200),
        "call_deltas": {1: 0.10, 2: 0.30, 3: 0.35, 4: 0.45},
        "cash_rule": "All Regimes: 5-DTE 50Δ ATM Put",
        "cadence": "Full 100% Block (10 DTE)",
        "manual_path": "strategies/msft/STRATEGY_MANUAL.md",
    },
    {
        "symbol": "JPM", "key": "jpm", "sector": "Financials (XLF)",
        "ma_engine": "EMA(10/50/200)", "ma_type": "EMA", "ma_params": (10, 50, 200),
        "call_deltas": {1: 0.15, 2: 0.35, 3: 0.25, 4: 0.30},
        "cash_rule": "All Regimes: 5-DTE 55Δ Put (or 50Δ ATM)",
        "cadence": "Full 100% Block (10 DTE)",
        "manual_path": "strategies/jpm/STRATEGY_MANUAL.md",
    },
    {
        "symbol": "ISRG", "key": "isrg", "sector": "Healthcare / MedTech (XLV)",
        "ma_engine": "EMA(10/30/200)", "ma_type": "EMA", "ma_params": (10, 30, 200),
        "call_deltas": {1: 0.00, 2: 0.25, 3: 0.35, 4: 0.45},
        "cash_rule": "Hybrid: Instant Buy R1–R2 | 5-DTE 50Δ ATM Put R3–R4",
        "cadence": "Full 100% Block (10 DTE, R1 NoCall)",
        "manual_path": "strategies/isrg/STRATEGY_MANUAL.md",
    },
]

REGIME_LABELS = {
    1: "Regime 1: Super Bull",
    2: "Regime 2: Pullback Bull",
    3: "Regime 3: Correction",
    4: "Regime 4: Macro Bear",
    5: "Regime 4B: Macro Bear",
}


def _fetch_live_snapshot(cfg: dict) -> dict:
    sym = cfg["symbol"]
    tk = yf.Ticker(sym)
    hist = tk.history(period="2y", auto_adjust=False).dropna(subset=["Close"])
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
    ma_levels = {}
    if cfg["ma_type"] == "EMA":
        f, m, s = cfg["ma_params"]
        ef, em, es = float(c.ewm(span=f, adjust=False).mean().iloc[-1]), float(c.ewm(span=m, adjust=False).mean().iloc[-1]), float(c.ewm(span=s, adjust=False).mean().iloc[-1])
        ma_levels = {f"EMA{f}": round(ef, 2), f"EMA{m}": round(em, 2), f"EMA{s}": round(es, 2)}
        regime = 1 if (spot > ef and ef > em) else (2 if spot > em else (3 if spot > es else 4))
    elif cfg["ma_type"] == "SMA":
        f, m, s = cfg["ma_params"]
        sf, sm, ss = float(c.rolling(f).mean().iloc[-1]), float(c.rolling(m).mean().iloc[-1]), float(c.rolling(s).mean().iloc[-1])
        ma_levels = {f"SMA{f}": round(sf, 2), f"SMA{m}": round(sm, 2), f"SMA{s}": round(ss, 2)}
        regime = 1 if (spot > sf and sf > sm) else (2 if spot > sm else (3 if spot > ss else 4))
    else:
        e10 = float(c.ewm(span=10, adjust=False).mean().iloc[-1])
        e50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
        e150 = float(c.ewm(span=150, adjust=False).mean().iloc[-1])
        s180 = float(c.rolling(180).mean().iloc[-1])
        ma_levels = {"EMA10": round(e10, 2), "EMA50": round(e50, 2), "EMA150": round(e150, 2), "SMA180": round(s180, 2)}
        regime = 1 if (spot > e10 and e10 > e50) else (2 if spot > e50 else (3 if spot > e150 else (4 if spot >= s180 else 5)))

    # Dynamic next earnings date (0 <= days <= 14 blackout incl. T0, resume Day +1)
    next_earn, days_to_earn, in_blk = "TBD", 99, False
    try:
        ed = tk.get_earnings_dates(limit=24)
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
    active_cd = 0.0 if in_blk else base_cd
    iso_week = int(datetime.now().isocalendar().week)

    # Load per-ticker forecast & paper portfolio if present
    t_data = REPO_ROOT / "strategies" / cfg["key"] / "data"
    fc_path = t_data / f"{cfg['key']}_2week_forecast.json"
    port_path = t_data / f"{cfg['key']}_wheel_portfolio.json"

    forecast_summary = None
    forecast_series = []
    if fc_path.exists():
        fc = json.loads(fc_path.read_text(encoding="utf-8"))
        rows = fc.get("forecast", [])
        forecast_series = rows
        if rows:
            d10 = rows[-1]
            forecast_summary = {
                "as_of_date": fc.get("as_of_date"),
                "live_iv_pct": fc.get("live_iv_pct"),
                "day10_date": d10.get("date"),
                "day10_hybrid": d10.get("hybrid_exp"),
                "day10_ret_pct": d10.get("hybrid_ret_pct"),
                "cone_50_low": d10.get("q25"),
                "cone_50_high": d10.get("q75"),
                "cone_80_low": d10.get("q10"),
                "cone_80_high": d10.get("q90"),
                "prob_up_pct": d10.get("prob_up"),
            }

    portfolio_summary = None
    if port_path.exists():
        p = json.loads(port_path.read_text(encoding="utf-8"))
        tb = p.get("track_b", {})
        if isinstance(tb, dict) and "shares" in tb:
            wh_val = round(float(tb.get("cash", 0.0)) + float(tb.get("shares", 0.0)) * spot, 2)
            bh_val = round(float(p.get("track_a_bh_shares", 1000.0)) * spot, 2)
            portfolio_summary = {
                "state": tb.get("state", "SHARES"),
                "shares": round(float(tb.get("shares", 0.0)), 2),
                "cash": round(float(tb.get("cash", 0.0)), 2),
                "wheel_value": wh_val,
                "bh_value": bh_val,
                "premium_collected": round(float(tb.get("total_premium_collected", 0.0)), 2),
            }

    return {
        "symbol": sym,
        "sector": cfg["sector"],
        "spot": round(spot, 2),
        "day_chg_pct": round(((spot / prev_close) - 1.0) * 100.0, 2),
        "hv20_pct": round(hv20 * 100.0, 1),
        "ma_engine": cfg["ma_engine"],
        "ma_levels": ma_levels,
        "regime": regime,
        "regime_label": REGIME_LABELS.get(regime, f"Regime {regime}"),
        "active_call_delta": active_cd,
        "active_call_label": "BLACKOUT (0Δ)" if in_blk else ("NoCall (0Δ)" if active_cd == 0 else f"{int(active_cd * 100)}Δ Call (10 DTE)"),
        "cash_reentry_rule": cfg["cash_rule"],
        "cadence": cfg["cadence"],
        "active_tranche": ("Tranche A (Even ISO Week)" if iso_week % 2 == 0 else "Tranche B (Odd ISO Week)") if sym == "GOOG" else "Full Block",
        "earnings": {
            "next_date": next_earn,
            "days_to_earnings": days_to_earn,
            "in_blackout": in_blk,
            "rule": "0–14d Pre-Earnings Blackout (incl. T0, Resume Day +1)",
        },
        "forecast_summary": forecast_summary,
        "forecast_10d": forecast_series,
        "portfolio": portfolio_summary,
        "manual_path": cfg["manual_path"],
    }


def main():
    tickers_out = []
    for cfg in TICKER_CONFIGS:
        try:
            snap = _fetch_live_snapshot(cfg)
            tickers_out.append(snap)
            print(f"EXPORTED {cfg['symbol']:4s} | Spot=${snap['spot']:7.2f} | R{snap['regime']} | {snap['active_call_label']:18s} | Earn={snap['earnings']['next_date']} (T-{snap['earnings']['days_to_earnings']}d)")
        except Exception as e:
            print(f"ERROR {cfg['symbol']}: {e}")

    payload = {
        "schema_version": "1.0",
        "strategy_id": "wheel-strategy",
        "repo": "https://github.com/amitra123456/wheel-strategy",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ticker_count": len(tickers_out),
        "tickers": tickers_out,
    }
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Vercel-ready dashboard feed to: {OUT_FILE}")


if __name__ == "__main__":
    main()
