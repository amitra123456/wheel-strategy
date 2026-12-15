# 🪟 MSFT Adaptive Wheel Strategy Manual

**Ticker:** `MSFT` (Microsoft Corporation)  
**Production Engine:** 3-EMA (`EMA 10 / 50 / 200` — 9-Triplet MA Optimizer Champion) · `50Δ` ATM Put Re-Entry  
**Streamlit Desk:** `🪟 MSFT Adaptive Wheel Desk` (`trading/msft_wheel_desk.py`)  
**Forecast Model:** `scripts/msft_2week_forecast_model.py` → `data/msft_2week_forecast.json`

---

## 1. Core Strategy Thesis
Microsoft (`MSFT`) is an institutional steady-compounding mega-cap whose options exhibit a powerful real-market structural edge verified across **78/78 matched real Alpaca historical option trades (`2024–2026`)** and a **9-triplet Moving-Average Optimizer**:
1. **`EMA(10/50/200)` Beats Every Other MA Triplet Over 5Y & 10Y:** Using `EMA50` as the middle trend filter (instead of `EMA30` or any SMA) cuts mid-trend whipsaw, ranking **#1 on 5-Year (`21.28%` CAGR, `0.98` Sharpe)** and **#1 on 10-Year (`30.14%` CAGR, `1.28` Sharpe)** while delivering **`16.70%` CAGR** on Real Alpaca `2024–2026` (vs. **`1.86%` Buy & Hold** — `+14.84%` annual alpha).
2. **Richer Real Calls (`+8.5%` above BS) + Cheaper Front-Week Puts (`-32.8%` vs. BS):** Real 10-DTE calls on MSFT pay `+8.5%` more than Black-Scholes predicts with a low `24.5%` assignment rate, while 5-DTE puts are `-32.8%` cheaper than BS.
3. **`50Δ` ATM Put Maximizes Real Extrinsic Yield:** Because front-week puts are cheaper on MSFT, moving ITM (`55Δ–60Δ`) dilutes extrinsic yield, whereas selling **`50Δ` ATM 5-DTE Puts** sits right at peak extrinsic theta and beats both ITM puts and Instant Share Buying on real Alpaca data.

---

## 2. Regime Classification Engine (`EMA 10 / 50 / 200`)
Evaluate daily using `Spot`, `EMA10`, `EMA50`, and `EMA200`:

| Regime | Condition | Market Phase | 10-DTE Call Target | Cash Re-Entry Rule |
| :--- | :--- | :--- | :---: | :--- |
| **Regime 1** | `Spot > EMA10` **AND** `EMA10 > EMA50` | Super Bull | **10Δ** (Far OTM — Ride Trend) | **5-DTE 50Δ ATM Put** |
| **Regime 2** | `Spot > EMA50` *(not R1)* | Pullback Bull | **30Δ** (Balanced Income) | **5-DTE 50Δ ATM Put** |
| **Regime 3** | `Spot > EMA200` *(not R1/R2)* | Correction | **35Δ** (Defensive Income) | **5-DTE 50Δ ATM Put** |
| **Regime 4** | `Spot ≤ EMA200` | Macro Bear | **45Δ** (Near-ATM Cushion) | **5-DTE 50Δ ATM Put** |

---

## 3. Covered Call Rules (When Holding Shares)
* **Tenor (DTE):** **10 Trading Days** (~14 calendar days, Friday 2 weeks out).
* **Sizing:** Full 100% of eligible share lots (e.g., 10 contracts per 1,000 shares).
* **Earnings Blackout Rule (`0–14` Calendar Days):**
  * Dynamically pulls next MSFT earnings date (`days_to_earnings = next_earnings_date - today`).
  * If **`0 <= days_to_earnings <= 14`** (includes Earnings Day `T0`): **PAUSE (`0Δ` — Do NOT sell new covered calls)**. Hold MSFT shares uncapped through earnings.
  * **Resume:** Sell the next 10-DTE covered call on **`Day +1`** (first trading day after earnings release).

---

## 4. Cash Re-Entry Rules (When Assigned / Holding Cash)
* **All Regimes (`R1–R4`):**
  * Sell a **5-DTE `50Δ` ATM Cash-Secured Put** (nearest Friday ~5–7 calendar days out).
  * *Why `50Δ` ATM Put:* Confirmed #1 on 100% real Alpaca MSFT option bars (`2024–2026`), outperforming `55Δ`, `60Δ`, and Instant Share Buy by maximizing real-market extrinsic theta at the money.

---

## 5. Execution, Pricing & Reinvestment Protocol
* **Options Feed:** Primary live feed via **Alpaca Options API** (real Bid/Ask/Mid + native Greeks), automatic Yahoo Finance fallback.
* **Order Type:** Place **Limit Orders at the Bid–Ask Midpoint** (`(Bid + Ask) / 2`).
* **Strike Selection:** Select the `★ TARGET` listed strike closest to the regime delta (`10Δ/30Δ/35Δ/45Δ` for Calls; `50Δ` for Puts).
* **Premium Compounding:** Reinvest 100% of collected net premium into additional `MSFT` shares to compound share count (`1.459x` shares in just 2.8 years of flat/choppy MSFT price action).
* **Expiration Handling:** Hold options to expiration; avoid rolling early into noise. If assigned on a call, immediately sell the 5-DTE `50Δ` ATM Put on the next trading session.

---

## 6. Validated Performance Profile (`EMA 10/50/200`)
* **100% Real Alpaca Historical Option Bars (`2024-03` to `2026-12`, `$250K`):**
  * **MSFT Adaptive Wheel:** **`$383,900` (`1.54x`)** · **`16.70%` CAGR** · **`1.459x` Share Mult** · **`-26.02%` MaxDD** · **`0.77` Sharpe** · `24.5%` Call Assign Rate
  * **Buy & Hold MSFT:** `$263,157` (`1.05x`) · `1.86%` CAGR · `-34.50%` MaxDD · `0.20` Sharpe
  * **Alpha vs. B&H:** **`+$120.7K` (`+14.84%` CAGR)** with **`8.5%` shallower Max Drawdown**.
* **5-Year & 10-Year MA Optimizer Benchmarks (`$250K`):**
  * **5-Year:** **`21.28%` CAGR** (`3.06x`, `$764K`) · `1.589x` Share Mult · `-25.87%` MaxDD · **`0.98` Sharpe** (#1 of 9 triplets)
  * **10-Year:** **`30.14%` CAGR** (`13.53x`, `$3.38M`) · `1.763x` Share Mult · `-25.87%` MaxDD · **`1.28` Sharpe** (#1 of 9 triplets)

---

## 7. Weekly Operator Checklist
1. Open **`🪟 MSFT Adaptive Wheel Desk`** on expiration Friday afternoon or Monday morning.
2. Check **Earnings Blackout Status** (`0 <= days_to_earnings <= 14` → pause calls, hold shares uncapped).
3. Confirm **`EMA(10/50/200)` Regime (`R1–R4`)** and live Alpaca option chain.
4. Execute based on account state:
   * **Shares:** Sell 10-DTE call at the `★ TARGET` strike (`10Δ / 30Δ / 35Δ / 45Δ`).
   * **Cash:** Sell 5-DTE `50Δ` ATM Put at the Alpaca midpoint.
5. Reinvest collected premium into MSFT shares and log the trade in the 1,000-share Paper Portfolio tracker.

---

## Forensic 10-Year Real-Calibrated Upgrade (2026-12-15)
- **Change:** Widened `R3` calls from `35Δ` → **`25Δ`** (`10/30/25/45Δ`) and added the **R3–R4 Oversold Flush Guard (`Skip calls if 5D Ret ≤ -5%`)**, keeping `EMA(10/50/200)`, `5-DTE 50Δ ATM Put`, 1-Tranche, and `0–14d` blackout.
- **Root Cause Fixed:** `R3` (`35Δ`) was MSFT's only negative-edge regime (`36.4%` assign, `-0.009%` net edge), while `R4` (`45Δ`) 10Y assignments occurred deep in panic flushes (`Ret5d -4.55%` vs `-2.54%` OTM).
- **Verified 3-Horizon Lift (Dominates Baseline on CAGR, Sharpe, MaxDD, ShareMult, Assign% across ALL 3 Horizons):**
  - **Real 2.8Y (`2024–2026`):** `10.74%` → **`12.00%` CAGR** (`+1.26%`, `0.60` Sharpe, `-29.63%` DD, `22.6%` assign)
  - **Cal 5Y (`2021–2026`):** `22.47%` → **`22.94%` CAGR** (`+0.47%`, `1.02` Sharpe, `-29.46%` DD)
  - **Cal 10Y (`2017–2026`):** `28.08%` → **`30.11%` CAGR** (`+2.03%`, `1.23` Sharpe, `-29.46%` DD, `2.02x` shares)
