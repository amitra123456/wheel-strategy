"""
Exports a single standardized, Vercel-ready JSON snapshot (`data/dashboard_state.json`)
aggregating live regime state, active call/put rules, earnings blackout status,
10-year ML + TimesFM 2-week forecast cones, paper portfolio metrics, AND
5-Year Weekly Equity Curves (Adaptive Wheel vs. Buy & Hold, $250K start)
for all 6 Adaptive Wheel tickers: GOOG, AMZN, NVDA, MSFT, JPM, ISRG.

Usage:
    python export_dashboard_json.py
"""
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
import yfinance as yf

REPO_ROOT = Path(__file__).resolve().parent
OUT_FILE = REPO_ROOT / "data" / "dashboard_state.json"

TICKER_CONFIGS = [
    {
        "symbol": "GOOG", "key": "goog", "sector": "Communication Services (XLC)",
        "ma_engine": "EMA(10/30/200)", "ma_type": "EMA", "ma_params": (10, 30, 200),
        "call_deltas": {1: 0.10, 2: 0.30, 3: 0.40, 4: 0.50},
        "cash_mode": "hybrid_r12", "put_delta": 0.50,
        "cash_rule": "Hybrid: Instant Buy R1–R2 | 5-DTE 50Δ ATM Put R3–R4",
        "cadence": "2-Tranche Staggered (50% Even / 50% Odd ISO Weeks)",
        "manual_path": "strategies/goog/STRATEGY_MANUAL.md",
    },
    {
        "symbol": "AMZN", "key": "amzn", "sector": "Consumer Discretionary (XLY)",
        "ma_engine": "EMA(10/50/150) + SMA(180)", "ma_type": "AMZN5", "ma_params": (10, 50, 150, 180),
        "call_deltas": {1: 0.20, 2: 0.35, 3: 0.25, 4: 0.18, 5: 0.25},
        "cash_mode": "put", "put_delta": 0.50,
        "cash_rule": "All Regimes: 5-DTE 50Δ ATM Put",
        "cadence": "Full 100% Block (10 DTE)",
        "manual_path": "strategies/amzn/STRATEGY_MANUAL.md",
    },
    {
        "symbol": "NVDA", "key": "nvda", "sector": "Semiconductors (SMH/XLK)",
        "ma_engine": "SMA(10/30/100)", "ma_type": "SMA", "ma_params": (10, 30, 100),
        "call_deltas": {1: 0.10, 2: 0.35, 3: 0.30, 4: 0.40},
        "cash_mode": "put", "put_delta": 0.60,
        "cash_rule": "All Regimes: 5-DTE 60Δ (+1 Strike ITM) Put",
        "cadence": "Full 100% Block (10 DTE)",
        "manual_path": "strategies/nvda/STRATEGY_MANUAL.md",
    },
    {
        "symbol": "MSFT", "key": "msft", "sector": "Technology (XLK)",
        "ma_engine": "EMA(10/50/200)", "ma_type": "EMA", "ma_params": (10, 50, 200),
        "call_deltas": {1: 0.10, 2: 0.30, 3: 0.35, 4: 0.45},
        "cash_mode": "put", "put_delta": 0.50,
        "cash_rule": "All Regimes: 5-DTE 50Δ ATM Put",
        "cadence": "Full 100% Block (10 DTE)",
        "manual_path": "strategies/msft/STRATEGY_MANUAL.md",
    },
    {
        "symbol": "JPM", "key": "jpm", "sector": "Financials (XLF)",
        "ma_engine": "EMA(10/50/200)", "ma_type": "EMA", "ma_params": (10, 50, 200),
        "call_deltas": {1: 0.15, 2: 0.35, 3: 0.25, 4: 0.30},
        "cash_mode": "put", "put_delta": 0.55,
        "cash_rule": "All Regimes: 5-DTE 55Δ Put (or 50Δ ATM)",
        "cadence": "Full 100% Block (10 DTE)",
        "manual_path": "strategies/jpm/STRATEGY_MANUAL.md",
    },
    {
        "symbol": "ISRG", "key": "isrg", "sector": "Healthcare / MedTech (XLV)",
        "ma_engine": "EMA(10/30/200)", "ma_type": "EMA", "ma_params": (10, 30, 200),
        "call_deltas": {1: 0.00, 2: 0.25, 3: 0.35, 4: 0.45},
        "cash_mode": "hybrid_r12", "put_delta": 0.50,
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


def _strike_call(S, T, r, sigma, delta):
    return float(S * np.exp(-norm.ppf(delta) * sigma * np.sqrt(T) + (r + 0.5 * sigma**2) * T))


def _strike_put(S, T, r, sigma, abs_delta):
    return float(S * np.exp(-norm.ppf(1.0 - abs_delta) * sigma * np.sqrt(T) + (r + 0.5 * sigma**2) * T))


def _simulate_equity_curve(hist: pd.DataFrame, regimes: np.ndarray, edates: np.ndarray, cfg: dict, init_cash=250000.0):
    """Simulates a 5-year daily mark-to-market Wheel vs. Buy & Hold equity curve and downsamples weekly for fast UI rendering."""
    r = 0.0425
    closes = hist["Close"].values
    dates = hist.index
    ivs = (hist["Close"].pct_change(1).rolling(20).std() * np.sqrt(252) * 1.10).clip(0.16, 0.85).bfill().values

    in_blk = np.zeros(len(dates), dtype=bool)
    if len(edates) > 0:
        for i, dt in enumerate(dates):
            dt64 = np.datetime64(dt)
            fut = edates[edates >= dt64]
            if len(fut) > 0 and 0 <= int((fut[0] - dt64) / np.timedelta64(1, "D")) <= 14:
                in_blk[i] = True

    bh_sh = init_cash / float(closes[0])
    sh, cash, st, ot, K, ei = bh_sh, 0.0, "SHARES", None, 0.0, 0
    eq_w = []
    eq_bh = []

    for i in range(len(closes)):
        s, iv, reg = float(closes[i]), float(ivs[i]), int(regimes[i])
        if ot is not None and i >= ei:
            if ot == "PUT":
                if s <= K:
                    sh += cash / K; cash = 0.0; st = "SHARES"
                else:
                    st = "CASH"
            else:
                if s >= K:
                    cash += sh * K; sh = 0.0; st = "CASH"
                else:
                    st = "SHARES"
            ot = None

        if ot is None:
            if st == "CASH":
                if cfg["cash_mode"] == "hybrid_r12" and reg in (1, 2):
                    sh += cash / s; cash = 0.0; st = "SHARES"
                else:
                    T = 5 / 252.0
                    K = _strike_put(s, T, r, iv, cfg["put_delta"])
                    sh += _bs_put(s, K, T, r, iv) * (cash / K) / s
                    ot = "PUT"; ei = i + 5
            if st == "SHARES" and ot is None and not in_blk[i]:
                cd = cfg["call_deltas"].get(reg, 0.40)
                if cd > 0:
                    T = 10 / 252.0
                    K = _strike_call(s, T, r, iv, cd)
                    sh += _bs_call(s, K, T, r, iv) * sh / s
                    ot = "CALL"; ei = i + 10

        rem = max(0, (ei - i) / 252.0)
        liab = _bs_put(s, K, rem, r, iv) * (cash / K) if ot == "PUT" else (_bs_call(s, K, rem, r, iv) * sh if ot == "CALL" else 0.0)
        eq_w.append(cash + sh * s - liab)
        eq_bh.append(bh_sh * s)

    ew = np.array(eq_w)
    eb = np.array(eq_bh)
    yrs = max(0.5, len(ew) / 252.0)
    w_cagr = ((ew[-1] / init_cash) ** (1.0 / yrs) - 1.0) * 100.0
    b_cagr = ((eb[-1] / init_cash) ** (1.0 / yrs) - 1.0) * 100.0
    w_dd = ((ew / np.maximum.accumulate(ew)) - 1.0).min() * 100.0
    b_dd = ((eb / np.maximum.accumulate(eb)) - 1.0).min() * 100.0
    w_rets = pd.Series(ew).pct_change().dropna()
    w_shp = float((w_rets.mean() / w_rets.std()) * np.sqrt(252)) if w_rets.std() > 0 else 0.0
    sh_mult = (ew[-1] / float(closes[-1])) / bh_sh

    # Downsample to weekly (~260 points over 5Y) + always include last day
    step = 5
    idxs = list(range(0, len(dates), step))
    if idxs[-1] != len(dates) - 1:
        idxs.append(len(dates) - 1)
    curve = [
        {"date": dates[i].strftime("%Y-%m-%d"), "wheel": round(float(ew[i]), 0), "bh": round(float(eb[i]), 0)}
        for i in idxs
    ]
    metrics = {
        "window": "5Y",
        "init_cash": init_cash,
        "wheel_final": round(float(ew[-1]), 0),
        "bh_final": round(float(eb[-1]), 0),
        "wheel_cagr_pct": round(float(w_cagr), 2),
        "bh_cagr_pct": round(float(b_cagr), 2),
        "wheel_dd_pct": round(float(w_dd), 2),
        "bh_dd_pct": round(float(b_dd), 2),
        "wheel_sharpe": round(w_shp, 2),
        "share_mult": round(float(sh_mult), 3),
    }
    return curve, metrics


def _fetch_live_snapshot(cfg: dict) -> dict:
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

    # 5-Year Equity Curve (last 1260 trading days)
    n5 = min(1260, len(hist))
    eq_curve, eq_metrics = _simulate_equity_curve(hist.iloc[-n5:], reg_arr[-n5:], edates, cfg)

    base_cd = cfg["call_deltas"].get(regime, 0.40)
    active_cd = 0.0 if in_blk else base_cd
    iso_week = int(datetime.now().isocalendar().week)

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
                "as_of_date": fc.get("as_of_date"), "live_iv_pct": fc.get("live_iv_pct"),
                "day10_date": d10.get("date"), "day10_hybrid": d10.get("hybrid_exp"),
                "day10_ret_pct": d10.get("hybrid_ret_pct"),
                "cone_50_low": d10.get("q25"), "cone_50_high": d10.get("q75"),
                "cone_80_low": d10.get("q10"), "cone_80_high": d10.get("q90"),
                "prob_up_pct": d10.get("prob_up"),
            }

    portfolio_summary = None
    if port_path.exists():
        p = json.loads(port_path.read_text(encoding="utf-8"))
        tb = p.get("track_b", {})
        if isinstance(tb, dict) and "shares" in tb:
            portfolio_summary = {
                "state": tb.get("state", "SHARES"),
                "shares": round(float(tb.get("shares", 0.0)), 2),
                "cash": round(float(tb.get("cash", 0.0)), 2),
                "wheel_value": round(float(tb.get("cash", 0.0)) + float(tb.get("shares", 0.0)) * spot, 2),
                "bh_value": round(float(p.get("track_a_bh_shares", 1000.0)) * spot, 2),
                "premium_collected": round(float(tb.get("total_premium_collected", 0.0)), 2),
            }

    return {
        "symbol": sym, "sector": cfg["sector"], "spot": round(spot, 2),
        "day_chg_pct": round(((spot / prev_close) - 1.0) * 100.0, 2),
        "hv20_pct": round(hv20 * 100.0, 1), "ma_engine": cfg["ma_engine"], "ma_levels": ma_levels,
        "regime": regime, "regime_label": REGIME_LABELS.get(regime, f"Regime {regime}"),
        "active_call_delta": active_cd,
        "active_call_label": "BLACKOUT (0Δ)" if in_blk else ("NoCall (0Δ)" if active_cd == 0 else f"{int(active_cd * 100)}Δ Call (10 DTE)"),
        "cash_reentry_rule": cfg["cash_rule"], "cadence": cfg["cadence"],
        "active_tranche": ("Tranche A (Even ISO Week)" if iso_week % 2 == 0 else "Tranche B (Odd ISO Week)") if sym == "GOOG" else "Full Block",
        "earnings": {"next_date": next_earn, "days_to_earnings": days_to_earn, "in_blackout": in_blk, "rule": "0–14d Pre-Earnings Blackout (incl. T0, Resume Day +1)"},
        "equity_metrics": eq_metrics,
        "equity_curve": eq_curve,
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
            em = snap["equity_metrics"]
            print(f"EXPORTED {cfg['symbol']:4s} | Spot=${snap['spot']:7.2f} | R{snap['regime']} | 5Y Wheel {em['wheel_cagr_pct']:5.1f}% vs B&H {em['bh_cagr_pct']:5.1f}% (ShM {em['share_mult']:.2f}x, {len(snap['equity_curve'])} pts)")
        except Exception as e:
            print(f"ERROR {cfg['symbol']}: {e}")

    payload = {
        "schema_version": "1.1",
        "strategy_id": "wheel-strategy",
        "repo": "https://github.com/amitra123456/wheel-strategy",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ticker_count": len(tickers_out),
        "tickers": tickers_out,
    }
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Vercel-ready dashboard feed ({OUT_FILE.stat().st_size / 1024:.1f} KB) to: {OUT_FILE}")


if __name__ == "__main__":
    main()
