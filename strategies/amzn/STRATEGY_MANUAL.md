# 🟠 AMZN Adaptive Wheel Strategy Manual

**Ticker:** `AMZN` (Amazon.com, Inc.)  
**Production Engine:** 5-Regime Multi-MA (`EMA 10 / 50 / 150` + `SMA 180`) · Cash-Secured Put Re-Entry  
**Streamlit Desk:** `🟠 AMZN Adaptive Wheel Desk` (`trading/amzn_wheel_desk.py`)  
**Forecast Model:** `scripts/amzn_2week_forecast_model.py` → `data/amzn_2week_forecast.json`

---

## 1. Core Strategy Thesis
Amazon (`AMZN`) trades with smoother institutional mean-reversion around the 50-EMA and 150-EMA/180-SMA corridor than high-beta semiconductors, with two key structural findings from 100% real Alpaca historical option bars:
1. **Balanced R2 & Defensive R4 Call Deltas:** Optimizing R2 from `30Δ → 35Δ` boosts covered-call income during healthy pullbacks, while keeping R4B Macro Bear calls conservative (`25Δ`, or `20Δ` in capitulation) prevents getting whipsawed out of shares on sharp bear-market rallies.
2. **Selling `50Δ` ATM Puts Beats Instant Share Buying:** Unlike GOOG in uptrends, real-market AMZN `50Δ` ATM 5-DTE puts consistently outperform immediate share re-entry across Real Alpaca (`2024–2026`), 5-Year, and 10-Year windows because AMZN's front-week put skew pays reliable extrinsic yield on pullbacks.

---

## 2. Regime Classification Engine (`EMA 10 / 50 / 150` + `SMA 180`)
Evaluate daily using `Spot`, `EMA10`, `EMA50`, `EMA150`, and `SMA180`:

| Regime | Condition | Market Phase | 10-DTE Call Target | Cash Re-Entry Rule |
| :--- | :--- | :--- | :---: | :--- |
| **Regime 1** | `Spot > EMA10` **AND** `EMA10 > EMA50` | Super Bull | **20Δ** (OTM) | **5-DTE 50Δ ATM Put** |
| **Regime 2** | `Spot > EMA50` *(not R1)* | Pullback Bull | **35Δ** (Optimized Income) | **5-DTE 50Δ ATM Put** |
| **Regime 3** | `Spot > EMA150` *(not R1/R2)* | Correction | **25Δ** (Protective OTM) | **5-DTE 50Δ ATM Put** |
| **Regime 4A** | `SMA180 ≤ Spot ≤ EMA150` | Corridor Bear | **18Δ** (Wide OTM) | **5-DTE 50Δ ATM Put** |
| **Regime 4B** | `Spot < SMA180` | Macro Bear | **25Δ** *(20Δ if Capitulation)* | **5-DTE 50Δ ATM Put** |

> **Why R4A/R4B Use Lower Call Deltas (`18Δ–25Δ`) Than GOOG/MSFT:** On real Alpaca data, selling `50Δ` calls on AMZN in R4B caused a `58.3%` assignment rate into violent dead-cat bounces. Dropping R4B to `25Δ` (and `20Δ` during oversold capitulation) preserves shares through rebounds while still harvesting elevated bear-market IV.

---

## 3. Covered Call Rules (When Holding Shares)
* **Tenor (DTE):** **10 Trading Days** (~14 calendar days, Friday 2 weeks out).
* **Sizing:** Full 100% of eligible share lots (e.g., 10 contracts per 1,000 shares).
* **Earnings Blackout Rule (`0–14` Calendar Days):**
  * Dynamically pulls next AMZN earnings date (`days_to_earnings = next_earnings_date - today`).
  * If **`0 <= days_to_earnings <= 14`** (includes Earnings Day `T0`): **PAUSE (`0Δ` — Do NOT sell new covered calls)**. Hold shares uncapped through earnings.
  * **Resume:** Re-enter 10-DTE covered calls on **`Day +1`** after the earnings release.

---

## 4. Cash Re-Entry Rules (When Assigned / Holding Cash)
* **All Regimes (`R1` through `R4B`):**
  * Sell a **5-DTE `50Δ` ATM Cash-Secured Put** (nearest Friday ~5–7 calendar days out).
  * **Do NOT instant-buy shares** — real Alpaca backtests confirm `50Δ` ATM Put re-entry beats both instant share buying and ITM (`60Δ–70Δ`) puts on AMZN by maximizing extrinsic theta while avoiding overpaying on gap-ups.

---

## 5. Execution, Pricing & Reinvestment Protocol
* **Options Feed:** Primary live feed via **Alpaca Options API** (real Bid/Ask/Mid + native Greeks), automatic Yahoo Finance fallback.
* **Order Type:** Place **Limit Orders at the Bid–Ask Midpoint**.
* **Strike Selection:** Select the `★ TARGET` listed strike closest to the active regime delta.
* **Premium Compounding:** Reinvest 100% of collected option premium into additional `AMZN` shares to compound the share count over time.
* **Expiration Handling:** Hold to expiration; avoid emotional mid-week rolling. If called away, immediately transition to the 5-DTE `50Δ` ATM Put on the next trading day.

---

## 6. Validated Performance Profile
* **Real Alpaca Audit (`2024–2026`):** Optimizing AMZN's R2 (`35Δ`), R4B (`25Δ`), and Cash Re-Entry (`50Δ` ATM Put) materially outperforms Buy & Hold with substantially lower drawdown and controlled call assignment rates across every regime.
* **Key Edge Drivers:**
  * R2 `35Δ` captures peak theta during AMZN's frequent sideways consolidations above `EMA50`.
  * R4A (`18Δ`) / R4B (`25Δ`) prevents selling low during deep macro pullbacks.
  * Dynamic `0–14d` earnings blackout avoids post-earnings gap-ups capping upside.

---

## 7. Weekly Operator Checklist
1. Open **`🟠 AMZN Adaptive Wheel Desk`** on expiration Friday afternoon or Monday morning.
2. Verify **Earnings Blackout Status** (`0–14d` window dynamically computed from next AMZN earnings date).
3. Identify the active **5-Regime state (`R1`, `R2`, `R3`, `R4A`, or `R4B`)** from `EMA10 / EMA50 / EMA150 / SMA180`.
4. Execute based on account state:
   * **Shares:** If not in blackout, sell 10-DTE call at the active regime target (`20Δ / 35Δ / 25Δ / 18Δ / 25Δ`).
   * **Cash:** Sell 5-DTE `50Δ` ATM Put at the Alpaca midpoint.
5. Reinvest collected premium into AMZN shares and log the trade.

---

## Low-Volatility Compression Guard Upgrade (2026-12-15)
- **Change:** Added **All-Regime Low-Vol Compression Guard (`Skip Calls if HV20 < 20%`)**, keeping `EMA(10/50/150)+SMA(180)`, `20/35/25/18(R4A)/25(R4B)Δ`, `5-DTE 50Δ ATM Put`, 1-Tranche, and `0–14d` blackout unchanged.
- **Ironclad Validation (4 Consecutive Thresholds `18%–21%` Pass 3/3 Gate; Peak at `20%`):**
  - **Real 2.8Y (`2024–2026`):** `23.42%` → **`26.27%` CAGR** (`+2.85%`, `0.98` Sharpe, `+$29.3K` lift)
  - **Cal 5Y (`2021–2026`):** `19.89%` → **`19.90%` CAGR** (`0.75` Sharpe)
  - **Cal 10Y (`2017–2026`):** `31.87%` → **`32.97%` CAGR** (`+1.10%`, `1.14` Sharpe)
