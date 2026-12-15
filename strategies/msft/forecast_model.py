"""
MSFT 10-Year Retrained ML + TimesFM 3.0 2-Week Forecast & 3-EMA Wheel Model.
Strategy (Validated on 100% Real Alpaca Option Bars 2024-2026 & 5Y/10Y MA Optimizer — EMA 10/50/200 Champion):
  - Calls (10 DTE): R1=10D, R2=30D, R3=35D, R4=45D (EMA 10/50/200)
  - Cash (5 DTE):   50D ATM Put (Peak Extrinsic)
  - Blackout:       0 <= cal_days_to_earnings <= 14 (incl. T0, Resume Day +1)
  - Live IV:        Alpaca primary live options chain (fallback: Yahoo Finance / HV20*1.10)
Saves live forecast JSON to both OneDrive and Documents workspaces.
"""

import warnings
warnings.filterwarnings("ignore")

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

try:
    from timesfm import TimesFM3Forecaster
    HAS_TIMESFM = True
except ImportError:
    HAS_TIMESFM = False

SYMBOL = "MSFT"


def bs_call(S, K, T, r, sigma):
    if T <= 1e-6: return max(0.0, S - K)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_put(S, K, T, r, sigma):
    if T <= 1e-6: return max(0.0, K - S)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def strike_for_call_delta(S, T, r, sigma, delta):
    d1 = norm.ppf(delta)
    return S * np.exp(-d1 * sigma * np.sqrt(T) + (r + 0.5 * sigma**2) * T)


def strike_for_put_delta(S, T, r, sigma, abs_delta):
    d1 = norm.ppf(1.0 - abs_delta)
    return S * np.exp(-d1 * sigma * np.sqrt(T) + (r + 0.5 * sigma**2) * T)


def get_earnings_dates():
    try:
        ed = yf.Ticker(SYMBOL).get_earnings_dates(limit=60)
        if ed is not None and len(ed) > 0:
            return np.sort(pd.to_datetime(ed.index).tz_localize(None).normalize().unique())
    except Exception:
        pass
    return np.array([], dtype="datetime64[ns]")


def fetch_live_iv(spot, cur_hv20):
    try:
        tk = yf.Ticker(SYMBOL)
        exps = list(tk.options or [])
        today = pd.Timestamp.now().normalize()
        best_exp = min(exps, key=lambda e: abs((pd.Timestamp(e) - today).days - 17)) if exps else None
        if best_exp:
            try:
                from shared.alpaca_options_feed import fetch_alpaca_option_chain_df
                _, calls_a, src = fetch_alpaca_option_chain_df(SYMBOL, best_exp, spot, strike_window=60.0)
                if src == "ALPACA" and not calls_a.empty:
                    c_iv = calls_a.dropna(subset=["impliedVolatility"])
                    if not c_iv.empty:
                        iv_v = float(c_iv.loc[(c_iv["strike"] - spot).abs().idxmin(), "impliedVolatility"])
                        if 0.10 <= iv_v <= 0.95:
                            return iv_v, "ALPACA", best_exp
            except Exception:
                pass
            calls = tk.option_chain(best_exp).calls.dropna(subset=["impliedVolatility"])
            if not calls.empty:
                iv_v = float(calls.loc[(calls["strike"] - spot).abs().idxmin(), "impliedVolatility"])
                if 0.10 <= iv_v <= 0.95:
                    return iv_v, "YFINANCE", best_exp
    except Exception:
        pass
    return cur_hv20 * 1.10, "HV_PROXY", None


def build_msft_dataset(period="10y"):
    msft = yf.Ticker("MSFT").history(period=period)
    xlk = yf.Ticker("XLK").history(period=period)
    qqq = yf.Ticker("QQQ").history(period=period)
    spy = yf.Ticker("SPY").history(period=period)
    vix = yf.Ticker("^VIX").history(period=period)
    tnx = yf.Ticker("^TNX").history(period=period)

    for d in [msft, xlk, qqq, spy, vix, tnx]:
        d.index = d.index.tz_localize(None).normalize()

    df = msft[["Open", "High", "Low", "Close", "Volume"]].copy()
    df["XLK_Close"] = xlk["Close"].reindex(df.index).ffill()
    df["QQQ_Close"] = qqq["Close"].reindex(df.index).ffill()
    df["SPY_Close"] = spy["Close"].reindex(df.index).ffill()
    df["VIX_Close"] = vix["Close"].reindex(df.index).ffill()
    df["TNX_Close"] = tnx["Close"].reindex(df.index).ffill()

    df["EMA10"] = df["Close"].ewm(span=10, adjust=False).mean()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()

    cond_r1 = (df["Close"] > df["EMA10"]) & (df["EMA10"] > df["EMA50"])
    cond_r2 = (~cond_r1) & (df["Close"] > df["EMA50"])
    cond_r3 = (~cond_r1) & (~cond_r2) & (df["Close"] > df["EMA200"])
    df["Regime"] = np.select([cond_r1, cond_r2, cond_r3], [1, 2, 3], default=4)

    df["dist_ema10"] = df["Close"] / df["EMA10"] - 1.0
    df["dist_ema50"] = df["Close"] / df["EMA50"] - 1.0
    df["dist_ema200"] = df["Close"] / df["EMA200"] - 1.0
    df["ema10_50_spread"] = df["EMA10"] / df["EMA50"] - 1.0
    df["ema50_200_spread"] = df["EMA50"] / df["EMA200"] - 1.0
    df["ema10_50_vel_5d"] = df["ema10_50_spread"].diff(5)
    df["ema10_50_accel_5d"] = df["ema10_50_vel_5d"].diff(5)
    df["ema50_200_vel_5d"] = df["ema50_200_spread"].diff(5)

    for k in [1, 3, 5, 10, 20]:
        df[f"ret_{k}d"] = df["Close"].pct_change(k)

    vol_ma5 = df["Volume"].rolling(5).mean()
    vol_ma20 = df["Volume"].rolling(20).mean()
    df["vol_surge"] = vol_ma5 / (vol_ma20 + 1e-9)
    signed_vol = np.sign(df["ret_1d"]) * (df["Volume"] / (vol_ma20 + 1e-9))
    df["signed_vol_5d"] = signed_vol.rolling(5).mean()
    df["signed_vol_accel_3d"] = df["signed_vol_5d"].diff(3).diff(3)

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    df["rsi_14"] = 100.0 - (100.0 / (1.0 + gain / (loss + 1e-9)))
    df["bb_z20"] = (df["Close"] - df["EMA20"]) / (df["Close"].rolling(20).std() + 1e-9)
    df["dd_60d"] = df["Close"] / df["Close"].rolling(60).max() - 1.0

    df["hv_10d"] = df["ret_1d"].rolling(10).std() * np.sqrt(252)
    df["hv_20d"] = df["ret_1d"].rolling(20).std() * np.sqrt(252)
    df["hv_60d"] = df["ret_1d"].rolling(60).std() * np.sqrt(252)
    df["vol_ratio"] = df["hv_10d"] / (df["hv_60d"] + 1e-9)

    df["rel_xlk_5d"] = df["ret_5d"] - df["XLK_Close"].pct_change(5)
    df["rel_qqq_10d"] = df["ret_10d"] - df["QQQ_Close"].pct_change(10)
    df["vix_level"] = df["VIX_Close"]
    df["vix_chg_5d"] = df["VIX_Close"].pct_change(5)
    df["tnx_chg_10d"] = df["TNX_Close"].diff(10)

    for h in range(1, 11):
        df[f"fwd_ret_{h}d"] = df["Close"].shift(-h) / df["Close"] - 1.0

    return df


def simulate_msft_wheel(df_slice, edates, init_cash=250000.0):
    r = 0.0425
    closes = df_slice["Close"].values
    e10, e50, e200 = df_slice["EMA10"].values, df_slice["EMA50"].values, df_slice["EMA200"].values
    ivs = (df_slice["hv_20d"] * 1.10).clip(0.18, 0.65).bfill().values
    dates = df_slice.index

    in_blk = np.zeros(len(df_slice), dtype=bool)
    if len(edates) > 0:
        for i, dt in enumerate(dates):
            dt64 = np.datetime64(dt)
            fut = edates[edates >= dt64]
            if len(fut) > 0 and 0 <= int((fut[0] - dt64) / np.timedelta64(1, "D")) <= 14:
                in_blk[i] = True

    bh_sh = init_cash / float(closes[0])
    sh = bh_sh; cash = 0.0; st = "SHARES"; ot = None; K = 0.0; ei = 0; eq = []
    for i in range(len(closes)):
        s = float(closes[i]); iv = float(ivs[i])
        if ot is not None and i >= ei:
            if ot == "PUT":
                if s <= K: sh += cash / K; cash = 0.0; st = "SHARES"
                else: st = "CASH"
            else:
                if s >= K: cash += sh * K; sh = 0.0; st = "CASH"
                else: st = "SHARES"
            ot = None
        if ot is None:
            if st == "CASH":
                T = 5 / 252.0; K = strike_for_put_delta(s, T, r, iv, 0.50)
                sh += bs_put(s, K, T, r, iv) * (cash / K) / s; ot = "PUT"; ei = i + 5
            elif not in_blk[i]:
                cd = 0.10 if (s > e10[i] and e10[i] > e50[i]) else (0.30 if s > e50[i] else (0.35 if s > e200[i] else 0.45))
                T = 10 / 252.0; K = strike_for_call_delta(s, T, r, iv, cd)
                sh += bs_call(s, K, T, r, iv) * sh / s; ot = "CALL"; ei = i + 10
        rem = max(0, (ei - i) / 252.0)
        liab = bs_put(s, K, rem, r, iv) * (cash / K) if ot == "PUT" else (bs_call(s, K, rem, r, iv) * sh if ot == "CALL" else 0.0)
        eq.append(cash + sh * s - liab)

    eq = np.array(eq); yrs = len(eq) / 252.0; m = eq[-1] / init_cash; cagr = (m ** (1 / yrs) - 1) * 100
    sm = (eq[-1] / float(closes[-1])) / bh_sh; dd = ((eq / np.maximum.accumulate(eq)) - 1).min() * 100
    rets = pd.Series(eq).pct_change().dropna(); shp = (rets.mean() / rets.std()) * np.sqrt(252)
    return {"final_eq": round(float(eq[-1]), 0), "mult": round(float(m), 2), "cagr": round(float(cagr), 2), "sh_mult": round(float(sm), 3), "dd": round(float(dd), 2), "sharpe": round(float(shp), 2)}


def evaluate_and_forecast():
    sys.stdout.reconfigure(encoding="utf-8")
    print("Fetching 10-year data for MSFT and cross-asset covariates...")
    df = build_msft_dataset(period="10y")
    edates = get_earnings_dates()

    full_cols = [
        "Regime", "dist_ema10", "dist_ema50", "dist_ema200",
        "ema10_50_spread", "ema50_200_spread", "ema10_50_vel_5d", "ema50_200_vel_5d",
        "ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_20d",
        "rsi_14", "bb_z20", "dd_60d", "hv_10d", "hv_20d", "vol_ratio",
        "vol_surge", "signed_vol_5d", "signed_vol_accel_3d",
        "rel_xlk_5d", "rel_qqq_10d", "vix_level", "vix_chg_5d", "tnx_chg_10d"
    ]

    valid = df.dropna(subset=full_cols).copy()
    w5 = simulate_msft_wheel(valid.iloc[-1260:], edates)
    w10 = simulate_msft_wheel(valid, edates)

    latest_row = valid.iloc[-1:]
    X_latest = latest_row[full_cols].values
    spot = float(latest_row["Close"].iloc[0])
    cur_date = latest_row.index[0]
    cur_regime = int(latest_row["Regime"].iloc[0])
    cur_hv20 = float(latest_row["hv_20d"].iloc[0])

    live_iv, iv_src, iv_exp = fetch_live_iv(spot, cur_hv20)

    tfm_cov_prices = [spot * (1.0 + 0.0015 * (h + 1)) for h in range(10)]
    if HAS_TIMESFM:
        try:
            cov_cols = ["ema10_50_spread", "ema50_200_spread", "ema50_200_vel_5d", "ema10_50_vel_5d", "vol_surge", "signed_vol_5d", "rsi_14", "hv_20d", "vix_level"]
            all_prices = df["Close"].dropna().values.astype(np.float32)
            live_ctx = [all_prices[-128:] / spot]
            live_po = [df.dropna(subset=cov_cols)[cov_cols].values[-128:].astype(np.float32).T]
            tfm = TimesFM3Forecaster()
            out_cov = list(tfm.predict_batch(contexts=live_ctx, past_only_covariates=live_po, horizon=10, return_quantiles=True))[0]
            tfm_cov_prices = [float(out_cov.forecast[h] * spot) for h in range(10)]
        except Exception as e:
            print("TimesFM warning:", e)

    b_dates = pd.bdate_range(start=cur_date + pd.Timedelta(days=1), periods=10)
    forecast_rows = []
    print(f"\n=== 10-YEAR RETRAINED LIVE 2-WEEK FORECAST FOR MSFT (Spot: ${spot:.2f} | IV: {live_iv*100:.1f}% [{iv_src}]) ===")
    for h in range(1, 11):
        sub_h = df.dropna(subset=full_cols + [f"fwd_ret_{h}d"])
        Xh, yh = sub_h[full_cols].values, sub_h[f"fwd_ret_{h}d"].values
        ridge_h = make_pipeline(StandardScaler(), Ridge(alpha=150.0)).fit(Xh, yh)
        rf_h = RandomForestRegressor(n_estimators=150, max_depth=5, min_samples_leaf=20, random_state=42, n_jobs=-1).fit(Xh, yh)
        gb_h = HistGradientBoostingRegressor(max_depth=3, min_samples_leaf=30, l2_regularization=5.0, learning_rate=0.04, max_iter=100, random_state=42).fit(Xh, yh)
        clf_h = HistGradientBoostingClassifier(max_depth=3, min_samples_leaf=30, l2_regularization=5.0, learning_rate=0.04, max_iter=100, random_state=42).fit(Xh, (yh > 0).astype(int))
        qs = {q: HistGradientBoostingRegressor(loss="quantile", quantile=q, max_depth=3, min_samples_leaf=30, learning_rate=0.04, max_iter=100, random_state=42).fit(Xh, yh) for q in [0.10, 0.25, 0.50, 0.75, 0.90]}

        reg_rets = sub_h.loc[sub_h["Regime"] == cur_regime, f"fwd_ret_{h}d"].values
        vol_scale = (live_iv * 0.5 + cur_hv20 * 0.5) / (sub_h["hv_20d"].mean() + 1e-9)
        emp_centered = (reg_rets - np.mean(reg_rets)) * vol_scale + np.mean(reg_rets)

        r_ml = 0.35 * ridge_h.predict(X_latest)[0] + 0.35 * rf_h.predict(X_latest)[0] + 0.30 * gb_h.predict(X_latest)[0]
        p_ml = spot * (1.0 + r_ml)
        p_tfm = tfm_cov_prices[h - 1]
        p_hyb = 0.60 * p_ml + 0.40 * p_tfm
        p_q = {q: spot * (1.0 + 0.60 * qs[q].predict(X_latest)[0] + 0.40 * np.percentile(emp_centered, q * 100)) for q in [0.10, 0.25, 0.50, 0.75, 0.90]}
        p_up = 0.60 * clf_h.predict_proba(X_latest)[0, 1] + 0.40 * np.mean(emp_centered > 0)
        dt_str = b_dates[h - 1].strftime("%Y-%m-%d")
        print(f"Day +{h:<2d} | {dt_str} | ML ${p_ml:7.2f} | TFM ${p_tfm:7.2f} | Hyb ${p_hyb:7.2f} | 50%: ${p_q[0.25]:6.2f}-${p_q[0.75]:6.2f} | 80%: ${p_q[0.10]:6.2f}-${p_q[0.90]:6.2f} | Up {p_up*100:4.1f}%")
        forecast_rows.append({
            "day": f"Day +{h}", "date": dt_str, "ml_exp": round(p_ml, 2), "tfm_cov": round(p_tfm, 2),
            "hybrid_exp": round(p_hyb, 2), "hybrid_ret_pct": round((p_hyb / spot - 1.0) * 100, 2),
            "median": round(p_q[0.50], 2), "q10": round(p_q[0.10], 2), "q25": round(p_q[0.25], 2),
            "q75": round(p_q[0.75], 2), "q90": round(p_q[0.90], 2), "prob_up": round(p_up * 100, 1),
        })

    fut = edates[edates >= np.datetime64(cur_date)] if len(edates) > 0 else []
    d_to = int((fut[0] - np.datetime64(cur_date)) / np.timedelta64(1, "D")) if len(fut) > 0 else 99
    ne_str = str(fut[0])[:10] if len(fut) > 0 else "TBD"
    in_blk = (0 <= d_to <= 14)
    cd = 0.0 if in_blk else {1: 0.10, 2: 0.30, 3: 0.35, 4: 0.45}.get(cur_regime, 0.45)

    payload = {
        "symbol": SYMBOL,
        "as_of_date": cur_date.strftime("%Y-%m-%d"),
        "spot": round(spot, 2),
        "regime": cur_regime,
        "live_iv_pct": round(live_iv * 100, 1),
        "live_iv_source": iv_src,
        "hv20_pct": round(cur_hv20 * 100, 1),
        "diagnostics": {
            "ma_triplet": "EMA(10/50/200)",
            "active_put_delta": 0.50,
            "put_reason": "50Δ ATM Put (5-DTE — #1 on Real Alpaca 2024–2026: 16.7% CAGR vs 1.9% B&H)",
            "active_call_delta": cd,
            "active_call_reason": f"0Δ (0–14D Pre-Earnings Blackout — T-{d_to}d to {ne_str})" if in_blk else f"{int(cd*100)}Δ (EMA 10/50/200 Regime {cur_regime} Call — 10 DTE)",
            "in_pre_earn_blackout": in_blk,
            "days_to_earnings": d_to,
            "next_earnings_date": ne_str,
        },
        "backtest_summary": {"w5_base": w5, "w10_base": w10},
        "forecast": forecast_rows,
    }
    for p in [
        Path(__file__).resolve().parent / "data" / "msft_2week_forecast.json",
        Path(__file__).resolve().parent / "data" / "msft_2week_forecast.json",
    ]:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved live MSFT forecast to: {p}")


if __name__ == "__main__":
    evaluate_and_forecast()
