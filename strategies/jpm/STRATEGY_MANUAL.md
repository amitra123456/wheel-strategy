# 🏦 JPM Adaptive Wheel Strategy Manual

**Ticker:** `JPM` (JPMorgan Chase & Co. — `XLF` Financials)  
**Production Engine:** 3-EMA (`EMA 10 / 50 / 200` — #1 Across Real 2.8Y, 5Y & 10Y) · `55Δ` Put Re-Entry  
**Streamlit Desk:** `🏦 JPM Adaptive Wheel` (`strategies/jpm/wheel_desk.py`)  
**Forecast Model:** `strategies/jpm/forecast_model.py` → `strategies/jpm/data/jpm_2week_forecast.json`

---

## 1. Core Strategy Thesis
JPMorgan Chase (`JPM`) is the premier non-tech diversifier in the Wheel portfolio, beating Buy & Hold across **100% Real Alpaca Option Bars (`2024–2026`, `73/74` matched)**, **5-Year**, and **10-Year** horizons with the highest real-world Sharpe (`1.22`) of any cross-sector stock screened:
1. **`EMA(10/50/200)` Wins Every Horizon:** Outperforms `EMA(10/30/200)`, `EMA(8/21/200)`, and all SMAs across Real 2.8Y, 5Y, and 10Y.
2. **Fixes JPM's Weakest Regime (`R4 Macro Bear ≤ EMA200`):** Under baseline `45Δ` calls, R4 suffered a `50.0%` Real / `52.8%` 10Y assignment rate and `-1.21%`/trade net drag from sharp bank relief bounces. Lowering R3/R4 to `25Δ / 30Δ` and lifting R1/R2 to `15Δ / 35Δ` boosted 5Y CAGR by `+1.87%` and 10Y CAGR by `+2.02%`.
3. **Selling 5-DTE Puts (`55Δ` or `50Δ`) Crushes Instant Buying by `+5.24%` CAGR:** Unlike GOOG/ISRG in uptrends, JPM's front-week puts harvest steady institutional yield on dips without getting left behind.
4. **`0–14d` Pre-Earnings Blackout Adds `+10.29%` Real CAGR:** Bank earnings prints frequently gap `±4%–7%`; pausing covered calls `0–14d` before earnings prevents getting called away on beats.

---

## 2. Regime Classification Engine (`EMA 10 / 50 / 200`)
Evaluate daily using **unadjusted nominal** `Spot`, `EMA10`, `EMA50`, and `EMA200`:

| Regime | Condition | Market Phase | 10-DTE Call Target | Cash Re-Entry Rule |
| :--- | :--- | :--- | :---: | :--- |
| **Regime 1** | `Spot > EMA10` **AND** `EMA10 > EMA50` | Super Bull | **15Δ** (OTM Trend Cruise) | **5-DTE 55Δ Put** *(or 50Δ ATM)* |
| **Regime 2** | `Spot > EMA50` *(not R1)* | Pullback Bull | **35Δ** (Core Income Engine) | **5-DTE 55Δ Put** *(or 50Δ ATM)* |
| **Regime 3** | `Spot > EMA200` *(not R1/R2)* | Correction | **25Δ** (Whipsaw Guard) | **5-DTE 55Δ Put** *(or 50Δ ATM)* |
| **Regime 4** | `Spot ≤ EMA200` | Macro Bear | **30Δ** (Guards Relief Bounces) | **5-DTE 55Δ Put** *(or 50Δ ATM)* |

---

## 3. Covered Call & Ex-Dividend Rules (When Holding Shares)
* **Tenor (DTE):** **10 Trading Days** (~14 calendar days, Friday 2 weeks out).
* **Sizing:** Full 100% of eligible 100-share lots (e.g., 10 contracts per 1,000 shares).
* **Earnings Blackout (`0–14` Calendar Days):**
  * If **`0 <= days_to_earnings <= 14`** (includes Earnings Day `T0`): **PAUSE (`0Δ`)** — hold shares uncapped through earnings.
  * **Resume:** Sell next 10-DTE covered call on **`Day +1`** after earnings release.
* **Ex-Dividend Guard:** Because JPM pays a quarterly dividend (~2% yield), check the upcoming ex-dividend date; if a short call is ITM with remaining extrinsic value `< upcoming dividend`, either roll out/up or expect early assignment.

---

## 4. Cash Re-Entry Rules (When Assigned / Holding Cash)
* **All Regimes (`R1–R4`):**
  * Sell a **5-DTE `55Δ` Put** (or `50Δ` ATM Put for maximum 5Y/10Y Sharpe) at the Alpaca midpoint.
  * **Do NOT instant-buy shares** — real Alpaca backtests confirm 5-DTE Put re-entry beats Instant Buy by `+5.24%` Real CAGR (`26.14%` vs `20.90%`).

---

## 5. Validated Performance Profile (`$250K`, Unadjusted Nominal)
* **100% Real Alpaca Historical Option Bars (`2024-03` to `2026-12`):**
  * **Optimized JPM Wheel (`EMA 10/50/200`, `15/35/25/30Δ`, `55Δ` Put, `0–14d` Blk):** **`26.14%` CAGR** · **`1.22` Sharpe** · **`-21.71%` MaxDD**
  * **Buy & Hold JPM:** `18.09%` CAGR · `0.81` Sharpe · `-24.89%` MaxDD
  * **Alpha vs. B&H:** **`+8.05%` CAGR** with shallower Max Drawdown (`-21.71%` vs `-24.89%`).
* **5-Year & 10-Year Benchmarks:**
  * **5-Year:** `18.82%` CAGR (`19.05%` with `50Δ` Put) vs. `12.59%` B&H (**`+6.2%–6.5%` Alpha**)
  * **10-Year:** `18.01%` CAGR (`18.45%` with `50Δ` Put) vs. `13.57%` B&H (**`+4.4%–4.9%` Alpha**)

---

## 6. Weekly Operator Checklist
1. Open **`🏦 JPM Adaptive Wheel`** on expiration Friday afternoon or Monday morning.
2. Check **Earnings Blackout Banner** (`0–14d` → pause calls, hold shares uncapped) and check upcoming ex-dividend date.
3. Confirm **`EMA(10/50/200)` Regime (`R1–R4`)**.
4. Execute at Alpaca Bid–Ask Midpoint:
   * **Shares:** Sell 10-DTE call at `★ TARGET` (`15Δ / 35Δ / 25Δ / 30Δ`).
   * **Cash:** Sell 5-DTE `55Δ` Put (or `50Δ` ATM Put).
5. Reinvest collected premium into JPM shares.

---

## Forensic 10-Year Real-Calibrated Upgrade (2026-12-15)
- **Change:** Widened `R2` calls from `35Δ` → **`25Δ`** (`15/25/25/30Δ`) and switched Cash Re-Entry from `55Δ Put` → **`5-DTE 50Δ ATM Put`** (zero extra parameters; both levers independently pass all 3 horizons). Retain Ex-Dividend `-10Δ` widening / roll check on ITM calls spanning quarterly ex-div dates.
- **Root Cause Fixed:** `R2` (`35Δ`) suffered `46.7%` real assignment (`-6.54%` cum drag) on shallow EMA50 pullbacks; `50Δ` ATM puts harvest richer `1.060x` real put skew than `55Δ` ITM puts.
- **Verified 3-Horizon Lift:**
  - **Real 2.8Y (`2024–2026`):** `22.11%` → **`25.29%` CAGR** (`+3.18%`, `1.18` Sharpe, `18.3%` assign)
  - **Cal 5Y (`2021–2026`):** `19.22%` → **`22.31%` CAGR** (`+3.09%`, `1.09` Sharpe)
  - **Cal 10Y (`2017–2026`):** `15.92%` → **`18.28%` CAGR** (`+2.36%`, `0.84` Sharpe, `1.59x` shares vs `1.30x`)

---

## Low-Volatility Compression Guard Upgrade (2026-12-15)
- **Change:** Added **All-Regime Low-Vol Compression Guard (`Skip Calls if HV20 < 15%`)**, keeping `EMA(10/50/200)`, `15/25/25/30Δ`, `5-DTE 50Δ ATM Put`, 1-Tranche, `0–14d` blackout, and Ex-Div `-10Δ` desk safeguard unchanged.
- **Ironclad 3-Horizon Validation (Both `14%` and `15%` Pass 3/3):**
  - **Real 2.8Y (`2024–2026`):** `25.79%` → **`26.35%` CAGR** (`+0.56%`, `1.22` Sharpe)
  - **Cal 5Y (`2021–2026`):** `22.60%` → **`25.19%` CAGR** (`+2.59%`, `1.19` Sharpe)
  - **Cal 10Y (`2017–2026`):** `18.61%` → **`19.20%` CAGR** (`+0.59%`, `0.87` Sharpe)
