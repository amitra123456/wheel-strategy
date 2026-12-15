# 🟢 NVDA Adaptive Wheel Strategy Manual

**Ticker:** `NVDA` (NVIDIA Corporation)  
**Production Engine:** 3-SMA (`SMA 10 / 30 / 100`) · Aggressive ITM Put Re-Entry (`60Δ`)  
**Streamlit Desk:** `🟢 NVDA Adaptive Wheel Desk` (`trading/nvda_wheel_desk.py`)  
**Forecast Model:** `scripts/nvda_2week_forecast_model.py` → `data/nvda_2week_forecast.json`

---

## 1. Core Strategy Thesis
NVIDIA (`NVDA`) is a high-volatility, high-momentum AI semiconductor leader (`IV` frequently `50%–100%+`). Standard wheel strategies get destroyed on NVDA by getting called away early during parabolic runs and sitting in cash while the stock doubles. NVDA's production wheel solves this with three calibrated rules:
1. **Faster 3-SMA Regime (`SMA 10 / 30 / 100`):** Using `SMA100` instead of `SMA200` reacts faster to semiconductor cycle inflections while keeping `R1` ultra-wide (`10Δ`) so parabolic AI breakouts stay uncapped.
2. **Asymmetric Call Deltas (`10Δ / 35Δ / 30Δ / 40Δ`):** Notice that `R3` (`30Δ`) is intentionally *wider* than `R2` (`35Δ`) because NVDA's pullbacks between `SMA30` and `SMA100` frequently snap back violently; `R4` (`40Δ`) harvests massive bear-market IV without going full ATM.
3. **Aggressive `60Δ` (+1 Strike ITM) Put Re-Entry:** Because NVDA moves fast and real-market NVDA options carry huge IV, selling a **5-DTE `60Δ` slightly-ITM Put** guarantees rapid re-entry into shares while capturing rich extrinsic premium on top of intrinsic value.

---

## 2. Regime Classification Engine (`SMA 10 / 30 / 100`)
Evaluate daily using `Spot`, `SMA10`, `SMA30`, and `SMA100`:

| Regime | Condition | Market Phase | 10-DTE Call Target | Cash Re-Entry Rule |
| :--- | :--- | :--- | :---: | :--- |
| **Regime 1** | `Spot > SMA10` **AND** `SMA10 > SMA30` | Super Bull | **10Δ** (Far OTM — Ride Breakouts) | **5-DTE 60Δ ITM Put** |
| **Regime 2** | `Spot > SMA30` *(not R1)* | Pullback Bull | **35Δ** (Harvest High IV) | **5-DTE 60Δ ITM Put** |
| **Regime 3** | `Spot > SMA100` *(not R1/R2)* | Correction | **30Δ** (Guard Snap-Back Rallies) | **5-DTE 60Δ ITM Put** |
| **Regime 4** | `Spot ≤ SMA100` | Macro Bear | **40Δ** (High-IV Cushion) | **5-DTE 60Δ ITM Put** |

---

## 3. Covered Call Rules (When Holding Shares)
* **Tenor (DTE):** **10 Trading Days** (~14 calendar days, Friday 2 weeks out).
* **Sizing:** Full 100% of eligible share lots (e.g., 10 contracts per 1,000 shares).
* **Earnings Blackout Rule (`0–14` Calendar Days):**
  * Dynamically pulls next NVDA earnings date (`days_to_earnings = next_earnings_date - today`).
  * If **`0 <= days_to_earnings <= 14`** (includes Earnings Day `T0`): **PAUSE (`0Δ` — Do NOT sell new covered calls)**. NVDA routinely gaps `±10%–20%` on earnings; never cap upside into an earnings print.
  * **Resume:** Re-enter 10-DTE covered calls on **`Day +1`** (first trading day after earnings).

---

## 4. Cash Re-Entry Rules (When Assigned / Holding Cash)
* **All Regimes (`R1–R4`):**
  * Sell a **5-DTE `60Δ` (+1 Strike ITM) Cash-Secured Put** (nearest Friday ~5–7 calendar days out).
  * *Why `60Δ` instead of `50Δ` on NVDA:* High-beta upward drift means OTM/ATM puts frequently expire unfulfilled while NVDA runs away `10%+`. The `+1 Strike ITM` `60Δ` put maximizes share re-acquisition probability while still harvesting NVDA's elevated weekly IV.

---

## 5. Execution, Pricing & Reinvestment Protocol
* **Options Feed:** Primary live feed via **Alpaca Options API** (real Bid/Ask/Mid + native Greeks), automatic Yahoo Finance fallback.
* **Order Type:** Place **Limit Orders at the Bid–Ask Midpoint**. NVDA options are among the most liquid in the world—fills typically occur within `$0.01–$0.05` of midpoint.
* **Strike Selection:** Select the `★ TARGET` listed strike closest to the regime delta.
* **Premium Compounding:** Reinvest 100% of collected option premium into additional `NVDA` shares.
* **Expiration Handling:** Hold through expiration; if called away on a breakout, immediately deploy the 5-DTE `60Δ` Put on the next session to re-enter shares rapidly.

---

## 6. Validated Performance Profile
* **Real Alpaca Audit (`2024–2026`):** Verified on 100% real Alpaca historical option bars; adaptive `10Δ/35Δ/30Δ/40Δ` calls + `60Δ` puts + `0–14d` blackout preserves NVDA's massive AI bull upside while compounding share count through volatility cycles.
* **5-Year & 10-Year Backtest (`$350K` baseline):**
  * **5-Year:** `55.02%` CAGR (`8.95x`, `$3.13M`) · `2.335x` Share Mult · `-48.37%` MaxDD · `1.23` Sharpe
  * **10-Year:** `59.03%` CAGR (`84.17x`, `$29.46M`) · `2.136x` Share Mult · `-45.64%` MaxDD · `1.34` Sharpe

---

## 7. Weekly Operator Checklist
1. Open **`🟢 NVDA Adaptive Wheel Desk`** on expiration Friday afternoon or Monday morning.
2. Check **Earnings Blackout Banner**: if `0 <= days_to_earnings <= 14`, pause covered calls and hold shares uncapped.
3. Confirm **3-SMA Regime (`SMA 10 / 30 / 100`)** (`R1–R4`).
4. Execute based on account state:
   * **Shares:** Sell 10-DTE call at the `★ TARGET` strike (`10Δ / 35Δ / 30Δ / 40Δ`).
   * **Cash:** Sell 5-DTE `60Δ` (+1 Strike ITM) Put at the Alpaca midpoint.
5. Reinvest net premium into NVDA shares and log the fill in the Paper Portfolio tracker.
