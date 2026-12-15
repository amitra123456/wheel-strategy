# 🔵 GOOG Adaptive Wheel Strategy Manual

**Ticker:** `GOOG` (Alphabet Inc.)  
**Production Engine:** 3-EMA (`EMA 10 / 30 / 200`) · 2-Tranche Staggered Cadence · Immediate Share Re-Entry (All Regimes)  
**Streamlit Desk:** `🔵 GOOG Adaptive Wheel Desk` (`trading/googl_wheel_desk.py`)  
**Forecast Model:** `scripts/goog_2week_forecast_model.py` → `data/goog_2week_forecast.json`

---

## 1. Core Strategy Thesis
Alphabet (`GOOG`) exhibits two distinct statistical behaviors verified on 100% real Alpaca historical option bars (`2024–2026`):
1. **Rich Covered Calls (`+15%` above Black-Scholes):** Real 10-DTE OTM/ATM calls on GOOG pay significantly more than theoretical HV-based Black-Scholes estimates, making consistent covered call harvesting the primary alpha engine.
2. **Cheaper Front-Week Puts (`-19.9%` vs. Black-Scholes):** 5-DTE puts on GOOG are discounted in real markets and suffer bear-bounce whipsaws—so GOOG uses **Immediate Share Re-Entry in ALL Regimes (`R1–R4`)** as soon as cash becomes available after a call assignment, going straight back into GOOG's `+15%` richer 10-DTE covered calls.
3. **2-Tranche Staggering:** Splitting the share block 50/50 into **Tranche A (Even ISO Weeks)** and **Tranche B (Odd ISO Weeks)** eliminates single-expiry whipsaw risk and smooths strike placement across consecutive weeks without sacrificing long-term CAGR.

---

## 2. Regime Classification Engine (`EMA 10 / 30 / 200`)
Evaluate daily at market close (or live during trading hours) using `Spot`, `EMA10`, `EMA30`, and `EMA200`:

| Regime | Condition | Market Phase | 10-DTE Call Target | Cash Re-Entry Rule |
| :--- | :--- | :--- | :---: | :--- |
| **Regime 1** | `Spot > EMA10` **AND** `EMA10 > EMA30` | Super Bull | **10Δ** (Far OTM) | **Instant Buy Shares** |
| **Regime 2** | `Spot > EMA30` *(not R1)* | Pullback Bull | **30Δ** (Moderate OTM) | **Instant Buy Shares** |
| **Regime 3** | `Spot > EMA200` *(not R1/R2)* | Correction | **40Δ** (Near ATM) | **Instant Buy Shares** |
| **Regime 4** | `Spot ≤ EMA200` | Macro Bear | **50Δ** (ATM Cushion) | **Instant Buy Shares** |

> **Why R3 = 40Δ and R4 = 50Δ (down from 50Δ/60Δ):** Lowering R3/R4 call deltas cuts assignment rates during violent V-bottom rebounds from ~54% down to ~35–44%, avoiding buyback whipsaws while retaining strong ATM premium (+$145K–$163K over 10Y and shallower Max Drawdown).

---

## 3. Covered Call Rules (When Holding Shares)
* **Tenor (DTE):** **10 Trading Days** (~14 calendar days, typically the Friday 2 weeks out).
* **2-Tranche Staggered Schedule:**
  * Divide total shares into two equal halves (e.g., for 1,000 shares: **5 contracts Tranche A** + **5 contracts Tranche B**).
  * **Even ISO Weeks:** Roll/open **Tranche A** (50% of shares) for a 10-DTE call.
  * **Odd ISO Weeks:** Roll/open **Tranche B** (50% of shares) for a 10-DTE call.
  * Never open both tranches on the same expiration date.
* **Earnings Blackout Rule (`0–14` Calendar Days):**
  * Dynamically check `days_to_earnings = next_earnings_date - today`.
  * If **`0 <= days_to_earnings <= 14`** (includes Earnings Day `T0`): **PAUSE (`0Δ` — Do NOT sell new covered calls)**. Hold shares uncapped through the earnings event.
  * **Resume:** Sell the next scheduled tranche on **`Day +1`** (first trading day *after* earnings release).

---

## 4. Cash Re-Entry Rules (When Assigned / Holding Cash)
* **All Regimes (`R1–R4`):**
  * **Buy GOOG shares immediately at market/midpoint as soon as cash becomes available after call assignment** (skip selling cash-secured puts).
  * *Rationale:* Real Alpaca bars confirm GOOG's 5-DTE puts trade `-19.9%` cheaper than Black-Scholes and suffer R4 whipsaws, whereas immediately re-buying shares restores full upside and puts shares straight back to work harvesting GOOG's `+15%` richer 10-DTE covered calls (`+5.4%` Real CAGR improvement with 2-Tranche Staggering).

---

## 5. Execution, Pricing & Reinvestment Protocol
* **Options Feed:** Primary live feed via **Alpaca Options API** (real Bid/Ask/Mid + native Greeks), automatic Yahoo Finance fallback.
* **Order Type:** Always place **Limit Orders at the Bid–Ask Midpoint** (`(Bid + Ask) / 2`). Walk price by `$0.05` increments only if unfilled after 2–3 minutes.
* **Strike Selection:** Choose the discrete listed strike whose absolute delta is closest to the regime target (`★ TARGET` in the desk UI).
* **Premium Compounding:** Reinvest 100% of net collected option premium into additional `GOOG` shares (fractional or accumulated to 100-share lots) to compound the share multiplier.
* **Expiration Handling:** Let options run to expiration. Do not panic-roll mid-cycle on intraday noise; if assigned on a call, immediately apply the Section 4 Cash Re-Entry Rule on the next session.

---

## 6. Validated Performance Profile
* **Real Alpaca Audit (`2024–2026`):** 2-Tranche Staggered + Immediate Share Re-Buy across all regimes matched `121/121` real Alpaca OCC bars, boosting Real CAGR by **`+5.4%`** over single-tranche put re-entry while cutting Max Drawdown below Buy & Hold.
* **5-Year & 10-Year Baseline (`$250K`):**
  * **5-Year:** `20.66%` CAGR · `2.56x` (`$639K`) · `1.425x` Share Mult · `-28.15%` MaxDD · `0.84` Sharpe
  * **10-Year:** `27.95%` CAGR · `11.34x` (`$2.83M`) · `1.712x` Share Mult · `-28.35%` MaxDD · `1.11` Sharpe

---

## 7. Weekly Operator Checklist
1. Open **`🔵 GOOG Adaptive Wheel Desk`** on Monday morning (or expiration Friday afternoon).
2. Confirm **ISO Week Parity** (`Even` → Tranche A / `Odd` → Tranche B).
3. Check **Earnings Blackout Banner**: if `0 <= days_to_earnings <= 14`, skip selling calls and hold shares uncapped.
4. Check **Current Regime (`R1–R4`)** and **Account State (`SHARES` vs. `CASH`)**:
   * **Shares:** Sell `50%` tranche at the `★ TARGET` 10-DTE call (`10Δ/30Δ/40Δ/50Δ`).
   * **Cash:** **Buy GOOG shares immediately** in all regimes (`R1–R4`) as soon as cash becomes available after call assignment.
5. Log fill in the Paper Portfolio tracker and reinvest collected premium into GOOG shares.
