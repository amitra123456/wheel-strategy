import warnings
warnings.filterwarnings("ignore")

import json
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score

try:
    from timesfm import TimesFM3Forecaster
    HAS_TIMESFM = True
except ImportError:
    HAS_TIMESFM = False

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

def build_dataset(period="10y"):
    goog = yf.Ticker("GOOG").history(period=period)
    xlc = yf.Ticker("XLC").history(period=period)
    qqq = yf.Ticker("QQQ").history(period=period)
    msft = yf.Ticker("MSFT").history(period=period)
    vix = yf.Ticker("^VIX").history(period=period)

    for d in [goog, xlc, qqq, msft, vix]:
        d.index = d.index.tz_localize(None).normalize()

    df = goog[["Open", "High", "Low", "Close", "Volume"]].copy()
    df["QQQ_Close"] = qqq["Close"].reindex(df.index).ffill()
    df["MSFT_Close"] = msft["Close"].reindex(df.index).ffill()
    df["VIX_Close"] = vix["Close"].reindex(df.index).ffill()

    # XLC Inception handling (launched mid-2018; proxy prior with QQQ)
    df["XLC_Close"] = xlc["Close"].reindex(df.index)
    if df["XLC_Close"].isna().any():
        first_valid = df["XLC_Close"].first_valid_index()
        scale = df.loc[first_valid, "XLC_Close"] / df.loc[first_valid, "QQQ_Close"]
        df["XLC_Close"] = df["XLC_Close"].fillna(df["QQQ_Close"] * scale).ffill()

    # Core 3-EMA indicators (Google desk uses EMA 10/30/200)
    df["EMA10"] = df["Close"].ewm(span=10, adjust=False).mean()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA30"] = df["Close"].ewm(span=30, adjust=False).mean()
    df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()

    # Also compute SMAs for robust feature discovery
    df["SMA10"] = df["Close"].rolling(10).mean()
    df["SMA30"] = df["Close"].rolling(30).mean()
    df["SMA200"] = df["Close"].rolling(200).mean()

    # 3-EMA Regime for Google
    cond_r1 = (df["Close"] > df["EMA10"]) & (df["EMA10"] > df["EMA30"])
    cond_r2 = (~cond_r1) & (df["Close"] > df["EMA30"])
    cond_r3 = (~cond_r1) & (~cond_r2) & (df["Close"] > df["EMA200"])
    df["Regime"] = np.select([cond_r1, cond_r2, cond_r3], [1, 2, 3], default=4)

    # 1. Static Distances & Moving Average Spreads
    df["dist_ema10"] = df["Close"] / df["EMA10"] - 1.0
    df["dist_ema30"] = df["Close"] / df["EMA30"] - 1.0
    df["dist_ema200"] = df["Close"] / df["EMA200"] - 1.0
    df["ema10_30_spread"] = df["EMA10"] / df["EMA30"] - 1.0
    df["ema30_200_spread"] = df["EMA30"] / df["EMA200"] - 1.0

    # 2. Moving Average Velocity (1st Derivative) & Acceleration (2nd Derivative)
    df["ema10_30_vel_3d"] = df["ema10_30_spread"].diff(3)
    df["ema10_30_vel_5d"] = df["ema10_30_spread"].diff(5)
    df["ema10_30_accel_3d"] = df["ema10_30_vel_3d"].diff(3)
    df["ema10_30_accel_5d"] = df["ema10_30_vel_5d"].diff(5)

    df["ema30_200_vel_5d"] = df["ema30_200_spread"].diff(5)
    df["ema30_200_accel_5d"] = df["ema30_200_vel_5d"].diff(5)

    df["ema10_slope_5d"] = df["EMA10"].pct_change(5)
    df["ema10_accel_5d"] = df["ema10_slope_5d"].diff(5)
    df["ema30_slope_5d"] = df["EMA30"].pct_change(5)
    df["ema30_accel_5d"] = df["ema30_slope_5d"].diff(5)

    # 3. Multi-horizon returns & Return Acceleration
    df["ret_1d"] = df["Close"].pct_change(1)
    df["ret_3d"] = df["Close"].pct_change(3)
    df["ret_5d"] = df["Close"].pct_change(5)
    df["ret_10d"] = df["Close"].pct_change(10)
    df["ret_20d"] = df["Close"].pct_change(20)
    df["ret_accel_3d"] = df["ret_3d"] - df["ret_3d"].shift(3)
    df["ret_accel_5d"] = df["ret_5d"] - df["ret_5d"].shift(5)

    # 4. Volume Dynamics & Signed Volume Acceleration (Institutional Orderflow)
    vol_ma5 = df["Volume"].rolling(5).mean()
    vol_ma20 = df["Volume"].rolling(20).mean()
    df["vol_surge"] = vol_ma5 / (vol_ma20 + 1e-9)
    df["vol_vel_3d"] = df["vol_surge"].diff(3)
    df["vol_vel_5d"] = df["vol_surge"].diff(5)
    df["vol_accel_3d"] = df["vol_vel_3d"].diff(3)
    df["vol_accel_5d"] = df["vol_vel_5d"].diff(5)

    signed_vol = np.sign(df["ret_1d"]) * (df["Volume"] / (vol_ma20 + 1e-9))
    df["signed_vol_5d"] = signed_vol.rolling(5).mean()
    df["signed_vol_vel_3d"] = df["signed_vol_5d"].diff(3)
    df["signed_vol_accel_3d"] = df["signed_vol_vel_3d"].diff(3)

    # 5. RSI-14, Bollinger Band Z-score & 60D Drawdown
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / (loss + 1e-9)
    df["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))
    df["bb_z20"] = (df["Close"] - df["EMA20"]) / (df["Close"].rolling(20).std() + 1e-9)
    df["dd_60d"] = df["Close"] / df["Close"].rolling(60).max() - 1.0

    # 6. Realized Volatility & ATR
    df["hv_10d"] = df["ret_1d"].rolling(10).std() * np.sqrt(252)
    df["hv_20d"] = df["ret_1d"].rolling(20).std() * np.sqrt(252)
    df["hv_60d"] = df["ret_1d"].rolling(60).std() * np.sqrt(252)
    df["vol_ratio"] = df["hv_10d"] / (df["hv_60d"] + 1e-9)

    tr = np.maximum(
        df["High"] - df["Low"],
        np.maximum(
            (df["High"] - df["Close"].shift(1)).abs(),
            (df["Low"] - df["Close"].shift(1)).abs(),
        ),
    )
    df["atr_pct_14"] = tr.rolling(14).mean() / df["Close"]

    # 7. Cross-Asset Relative Strength & Macro Volatility
    df["xlc_ret_5d"] = df["XLC_Close"].pct_change(5)
    df["qqq_ret_10d"] = df["QQQ_Close"].pct_change(10)
    df["msft_ret_5d"] = df["MSFT_Close"].pct_change(5)
    df["rel_xlc_5d"] = df["ret_5d"] - df["xlc_ret_5d"]
    df["rel_qqq_10d"] = df["ret_10d"] - df["qqq_ret_10d"]
    df["rel_msft_5d"] = df["ret_5d"] - df["msft_ret_5d"]
    df["vix_level"] = df["VIX_Close"]
    df["vix_chg_5d"] = df["VIX_Close"].pct_change(5)

    # Forward returns for walk-forward targets (1D to 10D)
    for h in range(1, 11):
        df[f"fwd_ret_{h}d"] = df["Close"].shift(-h) / df["Close"] - 1.0

    return df

def run_walk_forward(valid, feature_cols, test_days=1260):
    X = valid[feature_cols].values
    y_10d = valid["fwd_ret_10d"].values
    split_start = len(valid) - test_days

    preds_ens, preds_q10, preds_q25, preds_q50, preds_q75, preds_q90, prob_up, actuals = [], [], [], [], [], [], [], []
    step = 20
    for idx in range(split_start, len(valid), step):
        train_end = idx - 10  # strict 10-day purge gap
        X_tr, y_tr = X[:train_end], y_10d[:train_end]
        X_te = X[idx:min(idx + step, len(valid))]
        y_te = y_10d[idx:min(idx + step, len(valid))]

        ridge = make_pipeline(StandardScaler(), Ridge(alpha=150.0)).fit(X_tr, y_tr)
        rf = RandomForestRegressor(n_estimators=150, max_depth=5, min_samples_leaf=20, random_state=42, n_jobs=-1).fit(X_tr, y_tr)
        gb_mean = HistGradientBoostingRegressor(max_depth=3, min_samples_leaf=30, l2_regularization=5.0, learning_rate=0.04, max_iter=100, random_state=42).fit(X_tr, y_tr)
        clf_up = HistGradientBoostingClassifier(max_depth=3, min_samples_leaf=30, l2_regularization=5.0, learning_rate=0.04, max_iter=100, random_state=42).fit(X_tr, (y_tr > 0).astype(int))

        gb_q10 = HistGradientBoostingRegressor(loss="quantile", quantile=0.10, max_depth=3, min_samples_leaf=30, learning_rate=0.04, max_iter=100, random_state=42).fit(X_tr, y_tr)
        gb_q25 = HistGradientBoostingRegressor(loss="quantile", quantile=0.25, max_depth=3, min_samples_leaf=30, learning_rate=0.04, max_iter=100, random_state=42).fit(X_tr, y_tr)
        gb_q50 = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, max_depth=3, min_samples_leaf=30, learning_rate=0.04, max_iter=100, random_state=42).fit(X_tr, y_tr)
        gb_q75 = HistGradientBoostingRegressor(loss="quantile", quantile=0.75, max_depth=3, min_samples_leaf=30, learning_rate=0.04, max_iter=100, random_state=42).fit(X_tr, y_tr)
        gb_q90 = HistGradientBoostingRegressor(loss="quantile", quantile=0.90, max_depth=3, min_samples_leaf=30, learning_rate=0.04, max_iter=100, random_state=42).fit(X_tr, y_tr)

        p_mean = 0.40 * ridge.predict(X_te) + 0.30 * rf.predict(X_te) + 0.30 * gb_mean.predict(X_te)
        preds_ens.extend(p_mean)
        preds_q10.extend(gb_q10.predict(X_te))
        preds_q25.extend(gb_q25.predict(X_te))
        preds_q50.extend(gb_q50.predict(X_te))
        preds_q75.extend(gb_q75.predict(X_te))
        preds_q90.extend(gb_q90.predict(X_te))
        prob_up.extend(clf_up.predict_proba(X_te)[:, 1])
        actuals.extend(y_te)

    preds_ens = np.array(preds_ens)
    preds_q10 = np.array(preds_q10)
    preds_q25 = np.array(preds_q25)
    preds_q75 = np.array(preds_q75)
    preds_q90 = np.array(preds_q90)
    prob_up = np.array(prob_up)
    actuals = np.array(actuals)

    mae = mean_absolute_error(actuals, preds_ens) * 100
    rmse = np.sqrt(mean_squared_error(actuals, preds_ens)) * 100
    dir_acc = accuracy_score(actuals > 0, preds_ens > 0) * 100
    high_conf_mask = (prob_up >= 0.65) | (prob_up <= 0.35)
    hc_acc = accuracy_score(actuals[high_conf_mask] > 0, prob_up[high_conf_mask] >= 0.5) * 100 if high_conf_mask.any() else 0.0
    cov_50 = np.mean((actuals >= preds_q25) & (actuals <= preds_q75)) * 100
    cov_80 = np.mean((actuals >= preds_q10) & (actuals <= preds_q90)) * 100
    return {
        "mae": mae, "rmse": rmse, "dir_acc": dir_acc, "hc_acc": hc_acc,
        "hc_n": int(high_conf_mask.sum()), "cov_50": cov_50, "cov_80": cov_80
    }

_GOOG_EDATES_CACHE = None


def _get_goog_earnings_dates():
    global _GOOG_EDATES_CACHE
    if _GOOG_EDATES_CACHE is not None:
        return _GOOG_EDATES_CACHE
    try:
        ed = yf.Ticker("GOOG").get_earnings_dates(limit=60)
        if ed is not None and len(ed) > 0:
            idx = pd.to_datetime(ed.index).tz_localize(None).normalize().unique()
            _GOOG_EDATES_CACHE = np.sort(idx)
            return _GOOG_EDATES_CACHE
    except Exception:
        pass
    _GOOG_EDATES_CACHE = np.array([], dtype="datetime64[ns]")
    return _GOOG_EDATES_CACHE


def _sim_single_tranche_goog(df_slice, edates, parity=0, enhanced=False, init_cash=125000.0):
    r = 0.0425
    closes = df_slice["Close"].values
    ema10 = df_slice["EMA10"].values
    ema30 = df_slice["EMA30"].values
    ema200 = df_slice["EMA200"].values
    ivs = (df_slice["hv_20d"] * 1.10).clip(0.18, 0.65).bfill().values
    vel_30_200 = df_slice["ema30_200_vel_5d"].values
    vel_10_30 = df_slice["ema10_30_vel_5d"].values
    accel_10_30 = df_slice["ema10_30_accel_5d"].values
    svol_accel = df_slice["signed_vol_accel_3d"].values
    vol_surge = df_slice["vol_surge"].values
    bb_z = df_slice["bb_z20"].values
    dates = df_slice.index

    # 0 <= cal_days <= 14 pre-earnings blackout (includes T0 earnings day, resumes Day +1)
    in_blk = np.zeros(len(df_slice), dtype=bool)
    if len(edates) > 0:
        for i, dt in enumerate(dates):
            dt64 = np.datetime64(dt)
            fut = edates[edates >= dt64]
            if len(fut) > 0 and 0 <= int((fut[0] - dt64) / np.timedelta64(1, "D")) <= 14:
                in_blk[i] = True

    shares = init_cash / closes[0]
    cash = 0.0
    state = "SHARES"
    opt_type = None
    K = 0.0
    exp_idx = 0
    eq = []

    for i in range(len(closes)):
        s = closes[i]
        iv = ivs[i]
        dt = dates[i]
        iso_wk = int(dt.isocalendar().week)
        parity_ok = (iso_wk % 2 == parity) if (not enhanced) else True

        if opt_type is not None and i >= exp_idx:
            if opt_type == "PUT":
                if s <= K:
                    shares += cash / K
                    cash = 0.0
                    state = "SHARES"
                else:
                    state = "CASH"
            elif opt_type == "CALL":
                if s >= K:
                    cash += shares * K
                    shares = 0.0
                    state = "CASH"
                else:
                    state = "SHARES"
            opt_type = None

        if opt_type is None:
            if state == "CASH":
                if (not enhanced) and (s > ema30[i]):
                    # Regime 1-2 Uptrend: Instant Buy Shares (skip put wait -> go straight to covered calls)
                    shares += cash / s
                    cash = 0.0
                    state = "SHARES"
                else:
                    dte = 5
                    p_delta = 0.50  # Regime 3-4 Downtrend: 5-DTE 50D ATM Put (peak extrinsic)
                    if enhanced:
                        if vel_30_200[i] > 0 or svol_accel[i] > 0:
                            p_delta = 0.70
                        elif vel_30_200[i] < -0.003 and svol_accel[i] < -0.15:
                            p_delta = 0.50
                        else:
                            p_delta = 0.63
                    T = dte / 252.0
                    K = strike_for_put_delta(s, T, r, iv, p_delta)
                    prem = bs_put(s, K, T, r, iv) * (cash / K)
                    shares += prem / s
                    opt_type = "PUT"
                    exp_idx = i + dte
            if state == "SHARES" and opt_type is None and (not in_blk[i]) and parity_ok:
                dte = 10
                if s > ema10[i] and ema10[i] > ema30[i]:
                    cd = 0.10
                    if enhanced:
                        if vel_10_30[i] < 0 and accel_10_30[i] < 0 and bb_z[i] > 1.0:
                            cd = 0.25
                        elif accel_10_30[i] > 0.003 and vol_surge[i] > 1.1:
                            cd = 0.05
                elif s > ema30[i]:
                    cd = 0.30
                elif s > ema200[i]:
                    cd = 0.40
                else:
                    cd = 0.50
                T = dte / 252.0
                K = strike_for_call_delta(s, T, r, iv, cd)
                prem = bs_call(s, K, T, r, iv) * shares
                shares += prem / s
                opt_type = "CALL"
                exp_idx = i + dte

        rem_T = max(0, (exp_idx - i) / 252.0)
        liab = bs_put(s, K, rem_T, r, iv) * (cash / K) if opt_type == "PUT" else (bs_call(s, K, rem_T, r, iv) * shares if opt_type == "CALL" else 0.0)
        eq.append(cash + shares * s - liab)

    return np.array(eq)


def simulate_google_wheel(df_slice, enhanced=False, init_cash=250000.0):
    closes = df_slice["Close"].values
    bh_shares = init_cash / closes[0]
    edates = _get_goog_earnings_dates()

    if not enhanced:
        # Prod 2-Tranche Staggered System: 50% Tranche A (Even ISO Weeks) + 50% Tranche B (Odd ISO Weeks)
        eq_a = _sim_single_tranche_goog(df_slice, edates, parity=0, enhanced=False, init_cash=init_cash * 0.5)
        eq_b = _sim_single_tranche_goog(df_slice, edates, parity=1, enhanced=False, init_cash=init_cash * 0.5)
        eq = eq_a + eq_b
    else:
        eq = _sim_single_tranche_goog(df_slice, edates, parity=0, enhanced=True, init_cash=init_cash)

    sh_hist = eq / closes
    years = len(closes) / 252.0
    mult = eq[-1] / init_cash
    cagr = (mult ** (1.0 / years) - 1.0) * 100
    sh_mult = sh_hist[-1] / bh_shares
    dd = ((eq / np.maximum.accumulate(eq)) - 1.0).min() * 100
    rets = pd.Series(eq).pct_change().dropna()
    sharpe = (rets.mean() / rets.std()) * np.sqrt(252)
    return {
        "final_eq": float(eq[-1]), "mult": float(mult), "cagr": float(cagr),
        "sh_mult": float(sh_mult), "dd": float(dd), "sharpe": float(sharpe),
        "eq_series": eq.tolist(), "sh_series": sh_hist.tolist()
    }

def evaluate_and_forecast():
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    df = build_dataset(period="10y")
    print(f"Loaded 10-Year Google (GOOG) Dataset: {len(df)} trading days ({df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')})")

    base_cols = [
        "Regime", "dist_ema10", "dist_ema30", "dist_ema200",
        "ema10_30_spread", "ema30_200_spread",
        "ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_20d",
        "rsi_14", "bb_z20", "dd_60d",
        "hv_10d", "hv_20d", "vol_ratio", "atr_pct_14", "vol_surge",
        "rel_xlc_5d", "rel_qqq_10d", "rel_msft_5d", "vix_level", "vix_chg_5d"
    ]
    accel_cols = [
        "ema10_30_vel_3d", "ema10_30_vel_5d", "ema10_30_accel_3d", "ema10_30_accel_5d",
        "ema30_200_vel_5d", "ema30_200_accel_5d",
        "ema10_slope_5d", "ema10_accel_5d", "ema30_slope_5d", "ema30_accel_5d",
        "ret_accel_3d", "ret_accel_5d",
        "vol_vel_3d", "vol_vel_5d", "vol_accel_3d", "vol_accel_5d",
        "signed_vol_5d", "signed_vol_vel_3d", "signed_vol_accel_3d"
    ]
    full_cols = base_cols + accel_cols
    valid = df.dropna(subset=full_cols + ["fwd_ret_10d"]).copy()

    res_v1_10y = run_walk_forward(valid, base_cols, test_days=1260)
    res_v2_10y = run_walk_forward(valid, full_cols, test_days=1260)

    print("\n=== 10-YEAR RETRAINED WALK-FORWARD VALIDATION (5Y TRAIN 2016-2021 -> 5Y TEST 2021-2026, 10D PURGE) ===")
    print(f"Metric                         | v1 (Static Spread/Vol) | v2 (+Velocity & Accel)")
    print("-" * 80)
    print(f"2-Week MAE                     | {res_v1_10y['mae']:21.2f}% | {res_v2_10y['mae']:21.2f}%")
    print(f"2-Week RMSE                    | {res_v1_10y['rmse']:21.2f}% | {res_v2_10y['rmse']:21.2f}%")
    print(f"Directional Hit Rate (All)     | {res_v1_10y['dir_acc']:21.1f}% | {res_v2_10y['dir_acc']:21.1f}%")
    print(f"High-Conviction Hit Rate       | {res_v1_10y['hc_acc']:14.1f}% (n={res_v1_10y['hc_n']}) | {res_v2_10y['hc_acc']:14.1f}% (n={res_v2_10y['hc_n']})")
    print(f"50% Cone Coverage (Q25-Q75)    | {res_v1_10y['cov_50']:21.1f}% | {res_v2_10y['cov_50']:21.1f}%")
    print(f"80% Cone Coverage (Q10-Q90)    | {res_v1_10y['cov_80']:21.1f}% | {res_v2_10y['cov_80']:21.1f}%")

    # Compare 5-Year and Full 10-Year Wheel Strategy Backtests on $250K (Approx 1,000 shares)
    df_valid_sim = df.dropna(subset=full_cols).copy()
    df_5y = df_valid_sim.iloc[-1260:].copy()
    df_10y = df_valid_sim.copy()

    w5_base = simulate_google_wheel(df_5y, enhanced=False)
    w5_enh = simulate_google_wheel(df_5y, enhanced=True)
    w10_base = simulate_google_wheel(df_10y, enhanced=False)
    w10_enh = simulate_google_wheel(df_10y, enhanced=True)

    print("\n=== WHEEL BACKTEST COMPARISON: 5-YEAR (2021-2026) & FULL 10-YEAR (2016-2026) ON $250K ===")
    print(f"5Y  Baseline 3-EMA : ${w5_base['final_eq']:13,.0f} ({w5_base['mult']:6.2f}x) | CAGR: {w5_base['cagr']:5.2f}% | ShareMult: {w5_base['sh_mult']:5.3f}x | DD: {w5_base['dd']:6.2f}% | Sharpe: {w5_base['sharpe']:4.2f}")
    print(f"5Y  Enhanced 3-EMA : ${w5_enh['final_eq']:13,.0f} ({w5_enh['mult']:6.2f}x) | CAGR: {w5_enh['cagr']:5.2f}% | ShareMult: {w5_enh['sh_mult']:5.3f}x | DD: {w5_enh['dd']:6.2f}% | Sharpe: {w5_enh['sharpe']:4.2f}")
    print(f"10Y Baseline 3-EMA : ${w10_base['final_eq']:13,.0f} ({w10_base['mult']:6.1f}x) | CAGR: {w10_base['cagr']:5.2f}% | ShareMult: {w10_base['sh_mult']:5.3f}x | DD: {w10_base['dd']:6.2f}% | Sharpe: {w10_base['sharpe']:4.2f}")
    print(f"10Y Enhanced 3-EMA : ${w10_enh['final_eq']:13,.0f} ({w10_enh['mult']:6.1f}x) | CAGR: {w10_enh['cagr']:5.2f}% | ShareMult: {w10_enh['sh_mult']:5.3f}x | DD: {w10_enh['dd']:6.2f}% | Sharpe: {w10_enh['sharpe']:4.2f}")

    # Live Forecast trained on full 10-Year history + TimesFM 3.0 with Covariates
    latest_row = df.dropna(subset=full_cols).iloc[-1:]
    X_latest = latest_row[full_cols].values
    spot = float(latest_row["Close"].iloc[0])
    cur_date = latest_row.index[0]
    cur_regime = int(latest_row["Regime"].iloc[0])
    cur_hv20 = float(latest_row["hv_20d"].iloc[0])

    try:
        opt = yf.Ticker("GOOG").option_chain("2026-10-30")
        calls = opt.calls
        atm_idx = (calls["strike"] - spot).abs().idxmin()
        live_iv = float(calls.loc[atm_idx, "impliedVolatility"])
        if live_iv < 0.10 or live_iv > 0.90:
            live_iv = cur_hv20 * 1.10
    except Exception:
        live_iv = cur_hv20 * 1.10

    # TimesFM 3.0 + Covariates Live 10D Forecast
    tfm_cov_prices = [spot * (1.0 + 0.002 * (h + 1)) for h in range(10)]
    if HAS_TIMESFM:
        try:
            cov_cols_tfm = ["ema10_30_spread", "ema30_200_spread", "ema30_200_vel_5d", "ema10_30_vel_5d", "vol_surge", "signed_vol_accel_3d", "rsi_14", "hv_20d", "vix_level"]
            all_prices = df["Close"].dropna().values.astype(np.float32)
            live_ctx = [all_prices[-128:] / spot]
            live_df_cov = df.dropna(subset=cov_cols_tfm)
            live_po = [live_df_cov[cov_cols_tfm].values[-128:].astype(np.float32).T]
            tfm = TimesFM3Forecaster()
            out_cov = list(tfm.predict_batch(contexts=live_ctx, past_only_covariates=live_po, horizon=10, return_quantiles=True))[0]
            tfm_cov_prices = [float(out_cov.forecast[h] * spot) for h in range(10)]
        except Exception as e:
            print("TimesFM live warning:", e)

    b_dates = pd.bdate_range(start=cur_date + pd.Timedelta(days=1), periods=10)
    forecast_rows = []
    print("\n=== 10-YEAR RETRAINED LIVE 2-WEEK FORECAST FOR GOOG (OCT 15 - OCT 28, 2026) ===")
    print(f"{'Horizon':8s} | {'Date':10s} | {'10Y ML Exp$':11s} | {'TimesFM+Cov$':12s} | {'Hybrid Exp$':11s} | {'50% Cone (Q25-Q75)':21s} | {'80% Cone (Q10-Q90)':21s} | {'ProbUp':6s}")
    print("-" * 116)

    for h in range(1, 11):
        sub_h = df.dropna(subset=full_cols + [f"fwd_ret_{h}d"])
        Xh = sub_h[full_cols].values
        yh = sub_h[f"fwd_ret_{h}d"].values

        ridge_h = make_pipeline(StandardScaler(), Ridge(alpha=150.0)).fit(Xh, yh)
        rf_h = RandomForestRegressor(n_estimators=150, max_depth=5, min_samples_leaf=20, random_state=42, n_jobs=-1).fit(Xh, yh)
        gb_h = HistGradientBoostingRegressor(max_depth=3, min_samples_leaf=30, l2_regularization=5.0, learning_rate=0.04, max_iter=100, random_state=42).fit(Xh, yh)
        clf_h = HistGradientBoostingClassifier(max_depth=3, min_samples_leaf=30, l2_regularization=5.0, learning_rate=0.04, max_iter=100, random_state=42).fit(Xh, (yh > 0).astype(int))

        q10_h = HistGradientBoostingRegressor(loss="quantile", quantile=0.10, max_depth=3, min_samples_leaf=30, learning_rate=0.04, max_iter=100, random_state=42).fit(Xh, yh)
        q25_h = HistGradientBoostingRegressor(loss="quantile", quantile=0.25, max_depth=3, min_samples_leaf=30, learning_rate=0.04, max_iter=100, random_state=42).fit(Xh, yh)
        q50_h = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, max_depth=3, min_samples_leaf=30, learning_rate=0.04, max_iter=100, random_state=42).fit(Xh, yh)
        q75_h = HistGradientBoostingRegressor(loss="quantile", quantile=0.75, max_depth=3, min_samples_leaf=30, learning_rate=0.04, max_iter=100, random_state=42).fit(Xh, yh)
        q90_h = HistGradientBoostingRegressor(loss="quantile", quantile=0.90, max_depth=3, min_samples_leaf=30, learning_rate=0.04, max_iter=100, random_state=42).fit(Xh, yh)

        reg_rets = sub_h.loc[sub_h["Regime"] == cur_regime, f"fwd_ret_{h}d"].values
        vol_scale = (live_iv * 0.5 + cur_hv20 * 0.5) / (sub_h["hv_20d"].mean() + 1e-9)
        emp_mean = np.mean(reg_rets)
        emp_centered = (reg_rets - emp_mean) * vol_scale + emp_mean

        r_ml = 0.35 * ridge_h.predict(X_latest)[0] + 0.35 * rf_h.predict(X_latest)[0] + 0.30 * gb_h.predict(X_latest)[0]
        p_ml = spot * (1.0 + r_ml)
        p_tfm = tfm_cov_prices[h - 1]
        p_hyb = 0.60 * p_ml + 0.40 * p_tfm

        r_q10 = 0.60 * q10_h.predict(X_latest)[0] + 0.40 * np.percentile(emp_centered, 10)
        r_q25 = 0.60 * q25_h.predict(X_latest)[0] + 0.40 * np.percentile(emp_centered, 25)
        r_q50 = 0.60 * q50_h.predict(X_latest)[0] + 0.40 * np.percentile(emp_centered, 50)
        r_q75 = 0.60 * q75_h.predict(X_latest)[0] + 0.40 * np.percentile(emp_centered, 75)
        r_q90 = 0.60 * q90_h.predict(X_latest)[0] + 0.40 * np.percentile(emp_centered, 90)
        p_up = 0.60 * clf_h.predict_proba(X_latest)[0, 1] + 0.40 * np.mean(emp_centered > 0)

        p_q10, p_q25, p_q50, p_q75, p_q90 = [spot * (1.0 + x) for x in [r_q10, r_q25, r_q50, r_q75, r_q90]]
        dt_str = b_dates[h - 1].strftime("%Y-%m-%d")
        print(f"Day +{h:<2d}  | {dt_str} | ${p_ml:9.2f}  | ${p_tfm:10.2f}  | ${p_hyb:9.2f}  | ${p_q25:7.2f} - ${p_q75:7.2f}  | ${p_q10:7.2f} - ${p_q90:7.2f}  | {p_up*100:5.1f}%")

        forecast_rows.append({
            "day": f"Day +{h}", "date": dt_str,
            "ml_exp": round(p_ml, 2), "tfm_cov": round(p_tfm, 2), "hybrid_exp": round(p_hyb, 2),
            "hybrid_ret_pct": round((p_hyb / spot - 1.0) * 100, 2),
            "median": round(p_q50, 2), "q10": round(p_q10, 2), "q25": round(p_q25, 2),
            "q75": round(p_q75, 2), "q90": round(p_q90, 2), "prob_up": round(p_up * 100, 1)
        })

    # Save live forecast & diagnostics JSON to both data directories
    vel_30_200_live = float(latest_row["ema30_200_vel_5d"].iloc[0])
    vel_10_30_live = float(latest_row["ema10_30_vel_5d"].iloc[0])
    accel_10_30_live = float(latest_row["ema10_30_accel_5d"].iloc[0])
    svol_accel_live = float(latest_row["signed_vol_accel_3d"].iloc[0])
    vol_surge_live = float(latest_row["vol_surge"].iloc[0])
    bb_z_live = float(latest_row["bb_z20"].iloc[0])

    # Determine Baseline 3-EMA (Instant Buy R1-R2 / 50D ATM Put R3-R4) + 14D Pre-Earnings Call Blackout
    if cur_regime in (1, 2):
        active_put_delta = 0.00
        put_reason = "INSTANT BUY SHARES (Regime 1–2 Uptrend: Skip Put Wait → Covered Call)"
    else:
        active_put_delta = 0.50
        put_reason = "50Δ ATM Put (Regime 3–4 Downtrend: 5-DTE Peak Extrinsic Put Entry)"

    in_pre_earn_blackout = False
    days_to_earn = 99
    try:
        ed = yf.Ticker("GOOG").get_earnings_dates(limit=12)
        if ed is not None and len(ed) > 0:
            ed_idx = pd.to_datetime(ed.index).tz_localize(None).normalize()
            fut = ed_idx[ed_idx >= cur_date]
            if len(fut) > 0:
                days_to_earn = int((fut.min() - cur_date).days)
                in_pre_earn_blackout = (0 <= days_to_earn <= 14)
    except Exception:
        pass

    iso_week = int(cur_date.isocalendar().week)
    active_tranche = "Tranche A (Even ISO Weeks)" if (iso_week % 2 == 0) else "Tranche B (Odd ISO Weeks)"

    base_call_map = {1: 0.10, 2: 0.30, 3: 0.40, 4: 0.50}
    if in_pre_earn_blackout:
        r1_call_delta = 0.00
        r1_reason = f"0Δ (14D Pre-Earnings Call Blackout Pause — T-{days_to_earn}d)"
        active_call_delta = 0.00
        active_call_reason = r1_reason
    else:
        r1_call_delta = 0.10
        r1_reason = "10Δ (Baseline 3-EMA Super-Bull Cruise; R2=30Δ, R3=40Δ, R4=50Δ)"
        active_call_delta = base_call_map.get(cur_regime, 0.50)
        active_call_reason = f"{int(active_call_delta*100)}Δ (Baseline 3-EMA Regime {cur_regime} Call — 10 DTE)"

    payload = {
        "as_of_date": cur_date.strftime("%Y-%m-%d"),
        "spot": round(spot, 2),
        "regime": cur_regime,
        "live_iv_pct": round(live_iv * 100, 1),
        "hv20_pct": round(cur_hv20 * 100, 1),
        "diagnostics": {
            "ema30_200_vel_5d_pct": round(vel_30_200_live * 100, 2),
            "ema10_30_vel_5d_pct": round(vel_10_30_live * 100, 2),
            "ema10_30_accel_5d_pct": round(accel_10_30_live * 100, 2),
            "signed_vol_accel_3d": round(svol_accel_live, 2),
            "vol_surge": round(vol_surge_live, 2),
            "bb_z20": round(bb_z_live, 2),
            "active_put_delta": active_put_delta,
            "put_reason": put_reason,
            "active_call_delta": active_call_delta,
            "active_call_reason": active_call_reason,
            "in_pre_earn_blackout": in_pre_earn_blackout,
            "days_to_earnings": days_to_earn,
            "iso_week": iso_week,
            "active_tranche": active_tranche,
            "r1_call_delta": r1_call_delta,
            "r1_reason": r1_reason,
        },
        "validation_10y": {
            "v1_mae": round(res_v1_10y["mae"], 2),
            "v2_mae": round(res_v2_10y["mae"], 2),
            "v1_dir_acc": round(res_v1_10y["dir_acc"], 1),
            "v2_dir_acc": round(res_v2_10y["dir_acc"], 1),
            "v2_cov50": round(res_v2_10y["cov_50"], 1),
            "v2_cov80": round(res_v2_10y["cov_80"], 1),
        },
        "backtest_summary": {
            "w5_base": {k: v for k, v in w5_base.items() if k not in ["eq_series", "sh_series"]},
            "w5_enh": {k: v for k, v in w5_enh.items() if k not in ["eq_series", "sh_series"]},
            "w10_base": {k: v for k, v in w10_base.items() if k not in ["eq_series", "sh_series"]},
            "w10_enh": {k: v for k, v in w10_enh.items() if k not in ["eq_series", "sh_series"]},
        },
        "forecast": forecast_rows,
    }

    for p in [
        Path(__file__).resolve().parent / "data" / "goog_2week_forecast.json",
        Path(__file__).resolve().parent / "data" / "goog_2week_forecast.json",
    ]:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

if __name__ == "__main__":
    evaluate_and_forecast()
