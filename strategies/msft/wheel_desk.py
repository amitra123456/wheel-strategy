"""
MSFT EMA(10/50/200) Regime-Adaptive Wheel Desk
Provides daily live MSFT state classification (EMA 10/50/200 — 5Y & 10Y MA Optimizer Champion),
real Alpaca option chain pricing (Yahoo Finance fallback), daily actionable trade recommendations,
10Y ML + TimesFM 2-week forecast cone, and a live 1,000-share paper portfolio comparing
Buy & Hold (Track A) vs. MSFT Adaptive Wheel (Track B).
"""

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
PORTFOLIO_FILE = DATA_DIR / "msft_wheel_portfolio.json"
TRANSACTIONS_CSV = DATA_DIR / "msft_wheel_transactions.csv"
DAILY_LOG_CSV = DATA_DIR / "msft_wheel_daily_log.csv"
FORECAST_FILE = DATA_DIR / "msft_2week_forecast.json"
MA_OPT_FILE = DATA_DIR / "msft_ma_regime_optimizer.json"
REAL_AUDIT_FILE = DATA_DIR / "msft_alpaca_real_options_audit.json"

ONEDRIVE_DATA_DIR = DATA_DIR
DOCS_DATA_DIR = DATA_DIR

SYMBOL = "MSFT"
CALL_DELTA_BY_REGIME = {1: 0.10, 2: 0.30, 3: 0.25, 4: 0.45}
PUT_TARGET_DELTA = 0.50  # 5-DTE 50Δ ATM Put (#1 on 100% Real Alpaca 2024-2026)
SKIP_R34_RET5D_PCT = -5.0  # Oversold Flush Guard: pause R3-R4 calls when 5D Ret <= -5%

REGIME_META = {
    1: ("Regime 1: Super Bull", "#10b981", "Spot > EMA10 > EMA50 — Sell 10Δ Call (10 DTE) to ride upside"),
    2: ("Regime 2: Pullback Bull", "#3b82f6", "Spot > EMA50 (below EMA10) — Sell 30Δ Call (10 DTE)"),
    3: ("Regime 3: Correction", "#f59e0b", "Spot > EMA200 (below EMA50) — Sell 25Δ Call (10 DTE; Skip if 5D Ret ≤ -5%)"),
    4: ("Regime 4: Macro Bear", "#ef4444", "Spot ≤ EMA200 — Sell 45Δ Call (10 DTE; Skip if 5D Ret ≤ -5%)"),
}


def _sync_data_file(src: Path) -> None:
    """Mirror a data file across both OneDrive and Documents ANT_SOX workspaces."""
    if not src.exists():
        return
    for d in (ONEDRIVE_DATA_DIR, DOCS_DATA_DIR):
        try:
            d.mkdir(parents=True, exist_ok=True)
            dst = d / src.name
            if dst.resolve() != src.resolve():
                shutil.copy2(src, dst)
        except Exception:
            pass


def _bs_delta(S: float, K: float, T: float, r: float, iv: float, opt_type: str = "CALL") -> float:
    if T <= 0 or iv <= 0 or S <= 0 or K <= 0:
        if opt_type == "CALL":
            return 1.0 if S > K else 0.0
        return -1.0 if S < K else 0.0
    d1 = (np.log(S / K) + (r + 0.5 * iv**2) * T) / (iv * np.sqrt(T))
    return float(norm.cdf(d1)) if opt_type == "CALL" else float(norm.cdf(d1) - 1.0)


def _fetch_next_earnings(today: pd.Timestamp) -> tuple[str, int, bool]:
    """Dynamically fetch next MSFT earnings date and compute 0 <= days <= 14 blackout (incl. T0, resume Day +1)."""
    try:
        ed = yf.Ticker(SYMBOL).get_earnings_dates(limit=24)
        if ed is not None and len(ed) > 0:
            edates = np.sort(pd.to_datetime(ed.index).tz_localize(None).normalize().unique())
            dt64 = np.datetime64(today.normalize())
            fut = edates[edates >= dt64]
            if len(fut) > 0:
                d_to = int((fut[0] - dt64) / np.timedelta64(1, "D"))
                ne_str = str(fut[0])[:10]
                return ne_str, d_to, (0 <= d_to <= 14)
    except Exception:
        pass
    return "TBD", 99, False


def _build_option_candidates(
    df_chain: pd.DataFrame,
    spot: float,
    dte_cal: int,
    opt_type: str,
    target_delta: float,
    hist: pd.DataFrame,
    cur_regime: int,
    horizon_td: int,
    hv20: float,
    r: float = 0.0425,
) -> pd.DataFrame:
    """Builds a clean ranked table of candidate strikes around target_delta with live Bid/Ask/Mid & empirical assign %."""
    if df_chain is None or df_chain.empty:
        return pd.DataFrame()

    T = max(1, dte_cal) / 365.0
    sub = df_chain.copy()
    sub = sub[(sub["strike"] >= spot * 0.85) & (sub["strike"] <= spot * 1.18)].copy()
    if sub.empty:
        return pd.DataFrame()

    # Forward return distribution in current regime for empirical assignment probability
    fwd_ret = (hist["Close"].shift(-horizon_td) / hist["Close"]) - 1.0
    reg_rets = fwd_ret[hist["RegimeID"] == cur_regime].dropna().values
    if len(reg_rets) < 20:
        reg_rets = fwd_ret.dropna().values

    rows = []
    for _, row in sub.iterrows():
        k = float(row["strike"])
        bid = float(row.get("bid", 0.0) or 0.0)
        ask = float(row.get("ask", 0.0) or 0.0)
        last = float(row.get("lastPrice", 0.0) or 0.0)
        mid = 0.5 * (bid + ask) if (bid > 0 and ask > 0) else (last if last > 0 else max(bid, ask))
        if mid <= 0.05:
            continue

        iv = float(row.get("impliedVolatility", np.nan))
        if np.isnan(iv) or iv <= 0.05 or iv > 1.50:
            iv = max(0.18, hv20 * 1.10)

        native_delta = row.get("delta", np.nan)
        if pd.notna(native_delta) and np.isfinite(float(native_delta)):
            delta_val = float(native_delta)
        else:
            delta_val = _bs_delta(spot, k, T, r, iv, opt_type)

        abs_delta = abs(delta_val)
        otm_pct = ((k / spot) - 1.0) * 100.0 if opt_type == "CALL" else ((spot / k) - 1.0) * 100.0
        ann_yield = (mid / (k if opt_type == "PUT" else spot)) * (365.0 / max(1, dte_cal)) * 100.0

        req_ret = (k / spot) - 1.0
        if opt_type == "CALL":
            emp_asgn = float(np.mean(reg_rets >= req_ret) * 100.0) if len(reg_rets) > 0 else abs_delta * 100.0
        else:
            emp_asgn = float(np.mean(reg_rets <= req_ret) * 100.0) if len(reg_rets) > 0 else abs_delta * 100.0

        rows.append({
            "Strike": round(k, 2),
            "OTM %": round(otm_pct, 2),
            "Bid": round(bid, 2),
            "Ask": round(ask, 2),
            "Mid": round(mid, 2),
            "Delta": round(abs_delta, 3),
            "IV %": round(iv * 100.0, 1),
            "10-Ct Prem": round(mid * 1000.0, 0),
            "Ann Yield %": round(ann_yield, 1),
            "Emp Asgn %": round(emp_asgn, 1),
            "_dist": abs(abs_delta - target_delta),
        })

    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).sort_values("_dist").head(7).sort_values("Strike").reset_index(drop=True)
    best_idx = out["_dist"].idxmin()
    out["Pick"] = ""
    out.loc[best_idx, "Pick"] = "★ TARGET"
    return out[["Pick", "Strike", "OTM %", "Bid", "Ask", "Mid", "Delta", "IV %", "10-Ct Prem", "Ann Yield %", "Emp Asgn %"]]


@st.cache_data(ttl=120, show_spinner=False)
def fetch_msft_live_state() -> dict:
    """Fetches live MSFT market state, EMA(10/50/200) regime, earnings blackout, and Alpaca/YF option chains."""
    ticker = yf.Ticker(SYMBOL)
    hist = ticker.history(period="5y").dropna(subset=["Close"])
    hist.index = pd.to_datetime(hist.index).tz_localize(None)

    hist["EMA10"] = hist["Close"].ewm(span=10, adjust=False).mean()
    hist["EMA50"] = hist["Close"].ewm(span=50, adjust=False).mean()
    hist["EMA200"] = hist["Close"].ewm(span=200, adjust=False).mean()
    hist["LogRet"] = np.log(hist["Close"] / hist["Close"].shift(1))
    hist["HV20"] = hist["LogRet"].rolling(20).std() * np.sqrt(252)

    c_s, e10_s, e50_s, e200_s = hist["Close"], hist["EMA10"], hist["EMA50"], hist["EMA200"]
    hist["RegimeID"] = np.select(
        [(c_s > e10_s) & (e10_s > e50_s), c_s > e50_s, c_s > e200_s],
        [1, 2, 3],
        default=4,
    )

    last_row = hist.iloc[-1]
    prev_row = hist.iloc[-2] if len(hist) >= 2 else last_row

    spot = None
    try:
        if hasattr(ticker, "fast_info") and ticker.fast_info.last_price is not None:
            f_px = float(ticker.fast_info.last_price)
            if np.isfinite(f_px) and f_px > 0:
                spot = f_px
    except Exception:
        pass
    if spot is None:
        spot = float(last_row["Close"])

    prev_close = float(getattr(ticker.fast_info, "previous_close", None) or prev_row["Close"])
    day_chg_pct = ((spot / prev_close) - 1.0) * 100.0

    ema10 = float(last_row["EMA10"])
    ema50 = float(last_row["EMA50"])
    ema200 = float(last_row["EMA200"])
    hv20 = float(last_row["HV20"]) if pd.notna(last_row["HV20"]) else 0.25

    if spot > ema10 and ema10 > ema50:
        regime = 1
    elif spot > ema50:
        regime = 2
    elif spot > ema200:
        regime = 3
    else:
        regime = 4

    today = pd.Timestamp.now().normalize()
    next_earn, days_to_earn, in_blackout = _fetch_next_earnings(today)
    active_call_delta = 0.0 if in_blackout else CALL_DELTA_BY_REGIME[regime]

    # Pick expirations: ~5-7 cal days for Put (5-DTE), ~14 cal days for Call (10-DTE)
    exps = list(ticker.options or [])
    put_exp, call_exp = None, None
    put_dte, call_dte = 7, 14
    if exps:
        exp_days = [(e, (pd.Timestamp(e) - today).days) for e in exps if (pd.Timestamp(e) - today).days >= 3]
        if exp_days:
            put_exp, put_dte = min(exp_days, key=lambda x: abs(x[1] - 6))
            call_exp, call_dte = min(exp_days, key=lambda x: abs(x[1] - 14))

    put_chain, call_chain = pd.DataFrame(), pd.DataFrame()
    feed_source = "YFINANCE"

    def _get_chain(exp_str: str) -> tuple[pd.DataFrame, pd.DataFrame, str]:
        try:
            from shared.alpaca_options_feed import fetch_alpaca_option_chain_df
            p_df, c_df, src = fetch_alpaca_option_chain_df(SYMBOL, exp_str, spot, strike_window=70.0)
            if src == "ALPACA" and (not p_df.empty or not c_df.empty):
                return p_df, c_df, "ALPACA"
        except Exception:
            pass
        try:
            oc = ticker.option_chain(exp_str)
            return oc.puts, oc.calls, "YFINANCE"
        except Exception:
            return pd.DataFrame(), pd.DataFrame(), "UNAVAILABLE"

    if put_exp:
        p_raw, _, src_p = _get_chain(put_exp)
        feed_source = src_p
        put_chain = _build_option_candidates(p_raw, spot, put_dte, "PUT", PUT_TARGET_DELTA, hist, regime, 5, hv20)
    if call_exp:
        _, c_raw, src_c = _get_chain(call_exp)
        if src_c == "ALPACA":
            feed_source = "ALPACA"
        tgt_cd = active_call_delta if active_call_delta > 0 else CALL_DELTA_BY_REGIME[regime]
        call_chain = _build_option_candidates(c_raw, spot, call_dte, "CALL", tgt_cd, hist, regime, 10, hv20)

    return {
        "as_of": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "spot": round(spot, 2),
        "prev_close": round(prev_close, 2),
        "day_chg_pct": round(day_chg_pct, 2),
        "ema10": round(ema10, 2),
        "ema50": round(ema50, 2),
        "ema200": round(ema200, 2),
        "hv20_pct": round(hv20 * 100.0, 1),
        "regime": regime,
        "regime_name": REGIME_META[regime][0],
        "regime_color": REGIME_META[regime][1],
        "regime_desc": REGIME_META[regime][2],
        "next_earnings": next_earn,
        "days_to_earnings": days_to_earn,
        "in_blackout": in_blackout,
        "active_call_delta": active_call_delta,
        "put_target_delta": PUT_TARGET_DELTA,
        "put_exp": put_exp or "N/A",
        "put_dte": put_dte,
        "call_exp": call_exp or "N/A",
        "call_dte": call_dte,
        "feed_source": feed_source,
        "put_candidates": put_chain,
        "call_candidates": call_chain,
    }


def _init_portfolio(spot: float) -> dict:
    """Initializes a 1,000-share MSFT paper portfolio comparing Track A (B&H) vs Track B (Adaptive Wheel)."""
    today_str = datetime.now().strftime("%Y-%m-%d")
    init_val = round(1000.0 * spot, 2)
    port = {
        "symbol": SYMBOL,
        "created_at": today_str,
        "initial_spot": round(spot, 2),
        "initial_value": init_val,
        "ma_triplet": "EMA(10/50/200)",
        "track_a_bh_shares": 1000.0,
        "track_b": {
            "state": "SHARES",  # SHARES or CASH
            "shares": 1000.0,
            "cash": 0.0,
            "total_premium_collected": 0.0,
            "trades_completed": 0,
            "assignments": 0,
            "open_option": None,  # {type, strike, expiry, contracts, entry_mid, entry_date, entry_regime}
        },
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PORTFOLIO_FILE.write_text(json.dumps(port, indent=2), encoding="utf-8")
    _sync_data_file(PORTFOLIO_FILE)

    if not TRANSACTIONS_CSV.exists():
        pd.DataFrame(columns=["Date", "Action", "Type", "Strike", "Expiry", "Contracts", "Mid", "CashFlow", "Regime", "Notes"]).to_csv(TRANSACTIONS_CSV, index=False)
        _sync_data_file(TRANSACTIONS_CSV)

    _append_daily_log(port, spot, today_str)
    return port


def _load_or_init_portfolio(spot: float) -> dict:
    if PORTFOLIO_FILE.exists():
        try:
            return json.loads(PORTFOLIO_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return _init_portfolio(spot)


def _save_portfolio(port: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PORTFOLIO_FILE.write_text(json.dumps(port, indent=2), encoding="utf-8")
    _sync_data_file(PORTFOLIO_FILE)


def _log_transaction(action: str, opt_type: str, strike: float, expiry: str, contracts: int, mid: float, cashflow: float, regime: int, notes: str = "") -> None:
    row = pd.DataFrame([{
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "Action": action,
        "Type": opt_type,
        "Strike": round(strike, 2),
        "Expiry": expiry,
        "Contracts": contracts,
        "Mid": round(mid, 2),
        "CashFlow": round(cashflow, 2),
        "Regime": f"R{regime}",
        "Notes": notes,
    }])
    if TRANSACTIONS_CSV.exists():
        old = pd.read_csv(TRANSACTIONS_CSV)
        out = pd.concat([old, row], ignore_index=True)
    else:
        out = row
    out.to_csv(TRANSACTIONS_CSV, index=False)
    _sync_data_file(TRANSACTIONS_CSV)


def _append_daily_log(port: dict, spot: float, today_str: str) -> None:
    bh_val = round(port["track_a_bh_shares"] * spot, 2)
    tb = port["track_b"]
    wh_val = round(tb["cash"] + tb["shares"] * spot, 2)
    row = pd.DataFrame([{"Date": today_str, "Spot": round(spot, 2), "BH_Value": bh_val, "Wheel_Value": wh_val, "Wheel_Shares": round(tb["shares"], 2), "State": tb["state"]}])
    if DAILY_LOG_CSV.exists():
        df = pd.read_csv(DAILY_LOG_CSV)
        df = df[df["Date"] != today_str]
        df = pd.concat([df, row], ignore_index=True)
    else:
        df = row
    df.to_csv(DAILY_LOG_CSV, index=False)
    _sync_data_file(DAILY_LOG_CSV)


def _render_forecast_section() -> None:
    if not FORECAST_FILE.exists():
        st.info("Run `scripts/msft_2week_forecast_model.py` to generate the 10-Year ML + TimesFM forecast cone.")
        return
    try:
        fc = json.loads(FORECAST_FILE.read_text(encoding="utf-8"))
    except Exception:
        return

    rows = fc.get("forecast", [])
    if not rows:
        return
    df_fc = pd.DataFrame(rows)
    spot = float(fc.get("spot", 0.0))

    st.markdown("### 🔮 10-Year ML + TimesFM 2-Week Price Cone")
    st.caption(
        f"As of **{fc.get('as_of_date')}** | Spot **${spot:.2f}** | Live IV **{fc.get('live_iv_pct')}%** ({fc.get('live_iv_source')}) | "
        f"HV20 **{fc.get('hv20_pct')}%** | Engine: **{fc.get('diagnostics', {}).get('ma_triplet', 'EMA(10/50/200)')}**"
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_fc["date"], y=df_fc["q90"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=df_fc["date"], y=df_fc["q10"], mode="lines", fill="tonexty",
        fillcolor="rgba(59, 130, 246, 0.14)", line=dict(width=0), name="80% Cone (q10–q90)",
    ))
    fig.add_trace(go.Scatter(x=df_fc["date"], y=df_fc["q75"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=df_fc["date"], y=df_fc["q25"], mode="lines", fill="tonexty",
        fillcolor="rgba(16, 185, 129, 0.24)", line=dict(width=0), name="50% Cone (q25–q75)",
    ))
    fig.add_trace(go.Scatter(
        x=df_fc["date"], y=df_fc["hybrid_exp"], mode="lines+markers",
        line=dict(color="#10b981", width=2.5), name="Hybrid Expected (60% ML + 40% TimesFM)",
    ))
    fig.add_hline(y=spot, line_dash="dot", line_color="#94a3b8", annotation_text=f"Spot ${spot:.2f}")
    fig.update_layout(
        height=340, margin=dict(l=10, r=10, t=20, b=10),
        template="plotly_dark", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        yaxis_title="MSFT Price ($)",
    )
    st.plotly_chart(fig, use_container_width=True)

    disp = df_fc[["day", "date", "hybrid_exp", "hybrid_ret_pct", "q25", "q75", "q10", "q90", "prob_up"]].rename(columns={
        "day": "Horizon", "date": "Date", "hybrid_exp": "Hybrid ($)", "hybrid_ret_pct": "Exp Ret %",
        "q25": "50% Low", "q75": "50% High", "q10": "80% Low", "q90": "80% High", "prob_up": "Prob Up %",
    })
    st.dataframe(disp, use_container_width=True, hide_index=True)


def _render_benchmarks_section() -> None:
    st.markdown("### 📊 MSFT Validation Benchmarks (Real Alpaca 2024–2026 & Moving-Average Optimizer)")
    col_l, col_r = st.columns([1.35, 1.0])

    with col_l:
        if MA_OPT_FILE.exists():
            try:
                opt = json.loads(MA_OPT_FILE.read_text(encoding="utf-8"))
                rows = []
                for r in opt.get("results", []):
                    r28, o5, o10 = r["real_2_8y"], r["oos_5y"], r["oos_10y"]
                    rows.append({
                        "MA Triplet": ("★ " if r["ma"] == "EMA(10/50/200)" else "") + r["ma"],
                        "Real 2.8Y CAGR": f"{r28['cagr']:.2f}%",
                        "Real Shp": f"{r28['sharpe']:.2f}",
                        "5Y CAGR": f"{o5['cagr']:.2f}%",
                        "5Y Shp": f"{o5['sharpe']:.2f}",
                        "10Y CAGR": f"{o10['cagr']:.2f}%",
                        "10Y Shp": f"{o10['sharpe']:.2f}",
                        "10Y DD": f"{o10['dd']:.2f}%",
                    })
                st.markdown("**Moving-Average Regime Optimizer (10/30/35/45Δ Calls + 50Δ Put + 0–14D Blackout)**")
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            except Exception:
                pass

    with col_r:
        if REAL_AUDIT_FILE.exists():
            try:
                aud = json.loads(REAL_AUDIT_FILE.read_text(encoding="utf-8"))
                bh = aud.get("bh", {})
                r_opt = aud.get("real_3ema_50p_blk", {})
                c_diff = aud.get("call_bs_vs_real_pct", 8.5)
                p_diff = aud.get("put_bs_vs_real_pct", -32.8)
                st.markdown("**100% Real Alpaca Historical Option Bars (`2024-03` to `2026-12`)**")
                st.metric(
                    "Real Wheel vs. Buy & Hold ($250K)",
                    f"${r_opt.get('final_eq', 386677):,.0f} ({r_opt.get('cagr', 17.0):.2f}% CAGR)",
                    f"+${r_opt.get('final_eq', 386677) - bh.get('final_eq', 263157):,.0f} vs B&H ({bh.get('cagr', 1.86):.2f}%)",
                )
                st.caption(
                    f"Matched **{aud.get('matched', 78)}/{aud.get('total_trades', 78)}** real Alpaca option contracts. "
                    f"Real MSFT 10-DTE Calls are **+{c_diff:.1f}%** richer than Black-Scholes; "
                    f"Real 5-DTE Puts are **{p_diff:.1f}%** vs BS → **50Δ ATM Put** maximizes real extrinsic yield."
                )
            except Exception:
                pass


def render_msft_wheel_tab() -> None:
    st.markdown("## 🪟 MSFT Adaptive Wheel Desk — EMA(10/50/200) Champion")
    st.caption(
        "Validated across 100% Real Alpaca Option Bars (2024–2026) & 9-Triplet MA Optimizer | "
        "**Calls (10 DTE):** R1 `10Δ` · R2 `30Δ` · R3 `35Δ` · R4 `45Δ` | "
        "**Cash (5 DTE):** `50Δ` ATM Put | **Earnings Blackout:** `0–14d` (incl. T0, resume Day +1)"
    )

    with st.spinner("Fetching live MSFT price, EMA(10/50/200) regime, and Alpaca options chain..."):
        state = fetch_msft_live_state()

    spot = state["spot"]
    port = _load_or_init_portfolio(spot)
    _append_daily_log(port, spot, datetime.now().strftime("%Y-%m-%d"))

    # Top 3 KPI cards
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric(
            f"MSFT Spot ({state['feed_source']} Feed)",
            f"${spot:,.2f}",
            f"{state['day_chg_pct']:+.2f}% today",
        )
        st.markdown(
            f"<span style='color:{state['regime_color']};font-weight:700;'>{state['regime_name']}</span><br>"
            f"<small>EMA10: ${state['ema10']:.2f} | EMA50: ${state['ema50']:.2f} | EMA200: ${state['ema200']:.2f} | HV20: {state['hv20_pct']}%</small>",
            unsafe_allow_html=True,
        )

    with c2:
        if state["in_blackout"]:
            st.metric("Active Call Policy", "⏸️ BLACKOUT (0Δ)", f"T-{state['days_to_earnings']}d to {state['next_earnings']}")
            st.warning(f"Pre-Earnings Call Blackout active (`0–14d`). Hold MSFT shares uncapped; resume Day +1 after {state['next_earnings']}.")
        else:
            st.metric(
                "Active Call Policy (10 DTE)",
                f"{int(state['active_call_delta'] * 100)}Δ Call",
                f"Next Earnings: {state['next_earnings']} (T-{state['days_to_earnings']}d)",
            )
            st.caption(state["regime_desc"])

    with c3:
        bh_val = port["track_a_bh_shares"] * spot
        tb = port["track_b"]
        wh_val = tb["cash"] + tb["shares"] * spot
        init_val = max(1.0, port["initial_value"])
        bh_ret = (bh_val / init_val - 1.0) * 100.0
        wh_ret = (wh_val / init_val - 1.0) * 100.0
        st.metric(
            "1,000-Share Wheel Portfolio (Track B)",
            f"${wh_val:,.0f} ({wh_ret:+.2f}%)",
            f"vs B&H ${bh_val:,.0f} ({bh_ret:+.2f}%) | State: {tb['state']}",
        )
        st.caption(
            f"Shares: **{tb['shares']:,.1f}** | Cash: **${tb['cash']:,.0f}** | "
            f"Collected Prem: **${tb['total_premium_collected']:,.0f}**"
        )

    st.divider()

    # Actionable Trade Desk: Cash (5-DTE 50Δ Put) vs Shares (10-DTE Regime Call)
    left_col, right_col = st.columns(2)
    with left_col:
        st.markdown(f"### 💵 IF IN CASH — 5-DTE 50Δ ATM Put (`Exp: {state['put_exp']}`, `{state['put_dte']}d`)")
        put_df = state["put_candidates"]
        if not put_df.empty:
            st.dataframe(put_df, use_container_width=True, hide_index=True)
            best_p = put_df[put_df["Pick"] != ""].iloc[0]
            if st.button(f"📝 Paper Sell 10x MSFT ${best_p['Strike']:.0f}P @ ${best_p['Mid']:.2f}", key="msft_sell_put"):
                if tb["state"] == "CASH" and tb["open_option"] is None:
                    contracts = max(1, int(tb["cash"] // (best_p["Strike"] * 100.0)))
                    prem = best_p["Mid"] * 100.0 * contracts
                    tb["shares"] += prem / spot
                    tb["total_premium_collected"] += prem
                    tb["open_option"] = {
                        "type": "PUT", "strike": float(best_p["Strike"]), "expiry": state["put_exp"],
                        "contracts": contracts, "entry_mid": float(best_p["Mid"]),
                        "entry_date": datetime.now().strftime("%Y-%m-%d"), "entry_regime": state["regime"],
                    }
                    _save_portfolio(port)
                    _log_transaction("SELL_OPEN", "PUT", float(best_p["Strike"]), state["put_exp"], contracts, float(best_p["Mid"]), prem, state["regime"], "50Δ ATM Put")
                    st.success(f"Logged {contracts}x MSFT ${best_p['Strike']:.0f}P — collected ${prem:,.0f} (reinvested into MSFT shares).")
                    st.rerun()
                else:
                    st.info("Portfolio is currently holding SHARES or has an open option position.")
        else:
            st.info("No live MSFT put chain available right now.")

    with right_col:
        call_lbl = "BLACKOUT (0Δ)" if state["in_blackout"] else f"{int(state['active_call_delta'] * 100)}Δ Call"
        st.markdown(f"### 📈 IF HOLDING SHARES — 10-DTE {call_lbl} (`Exp: {state['call_exp']}`, `{state['call_dte']}d`)")
        call_df = state["call_candidates"]
        if state["in_blackout"]:
            st.warning(f"Calls paused during 0–14d Pre-Earnings Blackout ({state['next_earnings']}). Reference chain below:")
        if not call_df.empty:
            st.dataframe(call_df, use_container_width=True, hide_index=True)
            best_c = call_df[call_df["Pick"] != ""].iloc[0]
            if not state["in_blackout"] and st.button(f"📝 Paper Sell 10x MSFT ${best_c['Strike']:.0f}C @ ${best_c['Mid']:.2f}", key="msft_sell_call"):
                if tb["state"] == "SHARES" and tb["open_option"] is None:
                    contracts = max(1, int(tb["shares"] // 100.0))
                    prem = best_c["Mid"] * 100.0 * contracts
                    tb["shares"] += prem / spot
                    tb["total_premium_collected"] += prem
                    tb["open_option"] = {
                        "type": "CALL", "strike": float(best_c["Strike"]), "expiry": state["call_exp"],
                        "contracts": contracts, "entry_mid": float(best_c["Mid"]),
                        "entry_date": datetime.now().strftime("%Y-%m-%d"), "entry_regime": state["regime"],
                    }
                    _save_portfolio(port)
                    _log_transaction("SELL_OPEN", "CALL", float(best_c["Strike"]), state["call_exp"], contracts, float(best_c["Mid"]), prem, state["regime"], f"R{state['regime']} {int(state['active_call_delta']*100)}Δ Call")
                    st.success(f"Logged {contracts}x MSFT ${best_c['Strike']:.0f}C — collected ${prem:,.0f} (reinvested into MSFT shares).")
                    st.rerun()
                else:
                    st.info("Portfolio is currently in CASH or already has an open option position.")
        else:
            st.info("No live MSFT call chain available right now.")

    # Open position & Portfolio management bar
    with st.expander("🗂️ Paper Portfolio Position & Trade Log", expanded=(tb["open_option"] is not None)):
        if tb["open_option"] is not None:
            oo = tb["open_option"]
            st.info(
                f"**Open Position:** Short {oo['contracts']}x MSFT **${oo['strike']:.2f} {oo['type']}** "
                f"expiring `{oo['expiry']}` (Sold @ `${oo['entry_mid']:.2f}` on `{oo['entry_date']}` in R{oo['entry_regime']})"
            )
            if st.button("✅ Settle Open Option at Current Spot", key="msft_settle"):
                if oo["type"] == "CALL" and spot >= oo["strike"]:
                    tb["cash"] += tb["shares"] * oo["strike"]
                    tb["shares"] = 0.0
                    tb["state"] = "CASH"
                    tb["assignments"] += 1
                    note = f"Assigned @ ${oo['strike']:.2f}"
                elif oo["type"] == "PUT" and spot <= oo["strike"]:
                    tb["shares"] += tb["cash"] / oo["strike"]
                    tb["cash"] = 0.0
                    tb["state"] = "SHARES"
                    tb["assignments"] += 1
                    note = f"Put Assigned @ ${oo['strike']:.2f}"
                else:
                    note = "Expired OTM"
                tb["trades_completed"] += 1
                tb["open_option"] = None
                _save_portfolio(port)
                _log_transaction("SETTLE", oo["type"], oo["strike"], oo["expiry"], oo["contracts"], 0.0, 0.0, state["regime"], note)
                st.success(f"Position settled: {note}")
                st.rerun()
        else:
            st.caption("No open paper option contract. Use the buttons above to log a recommended trade.")

        if TRANSACTIONS_CSV.exists():
            tx = pd.read_csv(TRANSACTIONS_CSV)
            if not tx.empty:
                st.dataframe(tx.tail(10), use_container_width=True, hide_index=True)

        if st.button("🔄 Reset 1,000-Share MSFT Paper Portfolio", key="msft_reset_port"):
            _init_portfolio(spot)
            st.success("Reset MSFT 1,000-share paper portfolio at live spot.")
            st.rerun()

    st.divider()
    _render_forecast_section()
    st.divider()
    _render_benchmarks_section()


# Alias for consistency with other wheel desk modules
render_msft_wheel_desk = render_msft_wheel_tab
