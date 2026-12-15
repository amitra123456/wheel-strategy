# 🏥 ISRG Adaptive Wheel Strategy Manual

**Ticker:** `ISRG` (Intuitive Surgical, Inc. — `XLV` Healthcare / MedTech)  
**Production Engine:** 3-EMA (`EMA 10 / 30 / 200`) · R1 Super-Bull `NoCall` · Hybrid Cash Re-Entry  
**Streamlit Desk:** `🏥 ISRG Adaptive Wheel` (`strategies/isrg/wheel_desk.py`)  
**Forecast Model:** `strategies/isrg/forecast_model.py` → `strategies/isrg/data/isrg_2week_forecast.json`

---

## 1. Core Strategy Thesis
Intuitive Surgical (`ISRG`) is the #1 **Healthcare (`XLV`)** wheel candidate, combining zero dividend (no ex-dividend assignment risk), high MedTech implied volatility, and a massive multi-horizon edge over Buy & Hold:
1. **`EMA(10/30/200)` Wins Overall:** Reacts cleanly to ISRG's cyclical MedTech swings across Real 2.8Y, 5Y, and 10Y.
2. **Fixes ISRG's Weakest Regimes (`R1 Super Bull` & `R2 Pullback`):** Over 10 years, selling `10Δ` calls in R1 earned `+0.00%` net edge (`0.26%` premium vs `2.66%` avg miss), while `30Δ` calls in R2 lost `-12.81%` cumulative edge (`39.4%` assignment rate, `4.10%` avg miss). **Pausing calls completely in R1 (`0Δ NoCall`)** and widening **R2 to `25Δ`** boosted **ALL 3 timeframes simultaneously** (`+2.90%` Real, `+1.55%` 5Y, `+0.50%` 10Y).
3. **Hybrid Cash Re-Entry (Instant Buy R1–R2 / `50Δ` ATM Put R3–R4):** Just like GOOG, immediately re-buying ISRG shares during uptrends (`R1–R2`) adds **`+2.91%` Real CAGR** and **`+1.69%` 5Y CAGR** over pure puts, while selling 5-DTE `50Δ` ATM Puts in `R3–R4` harvests elevated bear-market IV.
4. **`0–14d` Pre-Earnings Blackout Is Non-Negotiable:** ISRG regularly gaps `±8%–15%` on da Vinci procedure growth prints; removing the `0–14d` blackout collapses 5Y CAGR from `18.72% → 8.21%` and 10Y from `25.87% → 18.16%`.

---

## 2. Regime Classification Engine (`EMA 10 / 30 / 200`)
Evaluate daily using `Spot`, `EMA10`, `EMA30`, and `EMA200`:

| Regime | Condition | Market Phase | 10-DTE Call Target | Cash Re-Entry Rule |
| :--- | :--- | :--- | :---: | :--- |
| **Regime 1** | `Spot > EMA10` **AND** `EMA10 > EMA30` | Super Bull | **0Δ (`NoCall` — Hold Uncapped)** | **Instant Buy Shares** |
| **Regime 2** | `Spot > EMA30` *(not R1)* | Pullback Bull | **25Δ** (Widened OTM) | **Instant Buy Shares** |
| **Regime 3** | `Spot > EMA200` *(not R1/R2)* | Correction | **35Δ** (Core 10Y Engine) | **5-DTE 50Δ ATM Put** |
| **Regime 4** | `Spot ≤ EMA200` | Macro Bear | **45Δ** (Max Bear Cushion) | **5-DTE 50Δ ATM Put** |

---

## 3. Covered Call Rules (When Holding Shares)
* **Tenor (DTE):** **10 Trading Days** (~14 calendar days, Friday 2 weeks out).
* **Regime 1 (`NoCall`):** Do **NOT** sell covered calls while `Spot > EMA10 > EMA30`. Let ISRG's surgical-robotics breakouts run uncapped.
* **Regimes 2–4:** Sell 10-DTE covered calls at `25Δ / 35Δ / 45Δ` on 100% of eligible share lots.
* **Earnings Blackout (`0–14` Calendar Days):**
  * If **`0 <= days_to_earnings <= 14`** (includes Earnings Day `T0`): **PAUSE (`0Δ`)** — hold shares uncapped through earnings.
  * **Resume:** Re-enter 10-DTE calls (if in R2–R4) on **`Day +1`** after earnings release.

---

## 4. Cash Re-Entry Rules (When Assigned / Holding Cash)
* **In Regime 1 or Regime 2 (Uptrend):**
  * **Buy ISRG shares immediately at market/midpoint** so you never miss a breakout sitting in cash.
* **In Regime 3 or Regime 4 (Downtrend / Correction):**
  * Sell a **5-DTE `50Δ` ATM Cash-Secured Put** at the Alpaca midpoint to harvest peak extrinsic theta and lower cost basis.

---

## 5. Validated Performance Profile (`$250K`, Unadjusted Nominal)
* **100% Real Alpaca Historical Option Bars (`2024-03` to `2026-12`):**
  * **Optimized ISRG Wheel (`EMA 10/30/200`, `0/25/35/45Δ`, Hybrid R1–R2, `0–14d` Blk):** **`15.39%` CAGR** · **`0.65` Sharpe** · **`-34.50%` MaxDD**
  * **Buy & Hold ISRG:** `1.12%` CAGR · `0.20` Sharpe · `-45.61%` MaxDD
  * **Alpha vs. B&H:** **`+14.27%` CAGR** with **`11.1%` shallower Max Drawdown**.
* **5-Year & 10-Year Benchmarks:**
  * **5-Year:** **`18.72%` CAGR** vs. `3.80%` B&H (**`+14.92%` Alpha**)
  * **10-Year:** **`25.87%` CAGR** vs. `18.95%` B&H (**`+6.92%` Alpha**)

---

## 6. Weekly Operator Checklist
1. Open **`🏥 ISRG Adaptive Wheel`** on expiration Friday afternoon or Monday morning.
2. Check **Earnings Blackout Banner** (`0–14d` → pause calls, hold shares uncapped).
3. Confirm **`EMA(10/30/200)` Regime (`R1–R4`)**.
4. Execute based on account state:
   * **Shares:** If `R1`, **hold uncapped (`0Δ`)**; if `R2–R4` and not in blackout, sell 10-DTE call at `★ TARGET` (`25Δ / 35Δ / 45Δ`).
   * **Cash:** **Instant Buy Shares** if `R1–R2`; sell **5-DTE `50Δ` ATM Put** if `R3–R4`.
5. Reinvest collected premium into ISRG shares.

---

## Forensic 10-Year Real-Calibrated Upgrade (2026-12-15)
- **Change:** Switched from `1-Tranche` to **`2-Tranche Staggered (50% Even ISO Weeks / 50% Odd ISO Weeks)`** keeping `EMA(10/30/200)`, `0(NoCall)/25/35/45Δ`, `Hybrid R1–R2 (50Δ Put R3–R4)`, and `0–14d` blackout unchanged (zero curve-fit parameters).
- **Root Cause Fixed:** Halves single-expiry MedTech binary whipsaw concentration across R2–R4 while preserving full R4 high-IV premium harvests.
- **Verified 3-Horizon Lift:**
  - **Real 2.8Y (`2024–2026`):** `12.96%` → **`13.46%` CAGR** (`+0.50%`, `0.60` Sharpe, `-28.60%` vs `-31.96%` DD)
  - **Cal 5Y (`2021–2026`):** `9.97%` → **`13.30%` CAGR** (`+3.33%`, `0.59` Sharpe, `1.39x` shares)
  - **Cal 10Y (`2017–2026`):** `20.30%` → **`22.07%` CAGR** (`+1.77%`, `0.86` Sharpe, `1.29x` shares)
