# 🎡 Adaptive Wheel Strategy Portfolio (`GOOG` · `AMZN` · `NVDA` · `MSFT` · `JPM` · `ISRG`)

A modular, regime-adaptive options wheel trading terminal and research repository validated on **100% real Alpaca historical option bars (`2024–2026`)**, **5-Year**, and **10-Year** backtests.

Each ticker lives in its own self-contained folder under `strategies/<ticker>/` with its dedicated **Strategy Manual**, **Live Streamlit Desk**, **10-Year ML + TimesFM Forecast Model**, and **Data / Paper Portfolio Ledger**.

---

## 📊 Strategy Matrix

| Ticker | Folder | Regime Engine | 10-DTE Call Deltas (`R1 / R2 / R3 / R4`) | Cash Re-Entry Rule | Cadence | Earnings Blackout |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GOOG** | [`strategies/goog/`](strategies/goog/STRATEGY_MANUAL.md) | `EMA(10/30/200)` | `10Δ / 25Δ / 35Δ / 40Δ` *(Skip R3–R4 if 5D Ret ≤ -5%)* | **All Regimes:** Instant Buy Shares Immediately | **2-Tranche Staggered** (`50%` Even / `50%` Odd ISO Weeks) | `0–14d` (incl. `T0`, resume `Day +1`) |
| **AMZN** | [`strategies/amzn/`](strategies/amzn/STRATEGY_MANUAL.md) | `EMA(10/50/150)` + `SMA(180)` | `20Δ / 35Δ / 25Δ / 18Δ (R4A) / 25Δ (R4B)` | **All Regimes:** 5-DTE `50Δ` ATM Put | Full 100% block (10 DTE) | `0–14d` (incl. `T0`, resume `Day +1`) |
| **NVDA** | [`strategies/nvda/`](strategies/nvda/STRATEGY_MANUAL.md) | `SMA(10/30/100)` | `10Δ / 35Δ / 30Δ / 40Δ` | **All Regimes:** 5-DTE `60Δ` (+1 Strike ITM) Put | Full 100% block (10 DTE) | `0–14d` (incl. `T0`, resume `Day +1`) |
| **MSFT** | [`strategies/msft/`](strategies/msft/STRATEGY_MANUAL.md) | `EMA(10/50/200)` | `10Δ / 30Δ / 35Δ / 45Δ` | **All Regimes:** 5-DTE `50Δ` ATM Put | Full 100% block (10 DTE) | `0–14d` (incl. `T0`, resume `Day +1`) |
| **JPM** | [`strategies/jpm/`](strategies/jpm/STRATEGY_MANUAL.md) | `EMA(10/50/200)` | `15Δ / 35Δ / 25Δ / 30Δ` | **All Regimes:** 5-DTE `55Δ` Put *(or `50Δ`)* | Full 100% block (10 DTE) | `0–14d` (incl. `T0`, resume `Day +1`) |
| **ISRG** | [`strategies/isrg/`](strategies/isrg/STRATEGY_MANUAL.md) | `EMA(10/30/200)` | `0Δ (NoCall) / 25Δ / 35Δ / 45Δ` | **R1–R2:** Instant Buy Shares<br>**R3–R4:** 5-DTE `50Δ` ATM Put | Full 100% block (10 DTE) | `0–14d` (incl. `T0`, resume `Day +1`) |

---

## 📁 Repository Structure

```text
wheel-strategy/
├── app.py                              # Unified Streamlit Terminal (GOOG, AMZN, NVDA, MSFT)
├── requirements.txt
├── .env.example                        # Template for Alpaca API credentials
├── shared/
│   └── alpaca_options_feed.py          # Live Alpaca options chain + native Greeks (YF fallback)
└── strategies/
    ├── goog/
    │   ├── STRATEGY_MANUAL.md
    │   ├── wheel_desk.py
    │   ├── forecast_model.py
    │   └── data/
    ├── amzn/
    │   ├── STRATEGY_MANUAL.md
    │   ├── wheel_desk.py
    │   ├── forecast_model.py
    │   └── data/
    ├── nvda/
    │   ├── STRATEGY_MANUAL.md
    │   ├── wheel_desk.py
    │   ├── forecast_model.py
    │   └── data/
    ├── msft/
    │   ├── STRATEGY_MANUAL.md
    │   ├── wheel_desk.py
    │   ├── forecast_model.py
    │   ├── ma_regime_optimizer.py
    │   └── data/
    ├── jpm/
    │   ├── STRATEGY_MANUAL.md
    │   ├── wheel_desk.py
    │   ├── forecast_model.py
    │   └── data/
    └── isrg/
        ├── STRATEGY_MANUAL.md
        ├── wheel_desk.py
        ├── forecast_model.py
        └── data/
```

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/amitra123456/wheel-strategy.git
cd wheel-strategy

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Configure Alpaca live options feed
cp .env.example .env
# Edit .env with APCA_API_KEY_ID and APCA_API_SECRET_KEY
# (If omitted, the desks automatically fall back to Yahoo Finance)

# 4. Launch the Streamlit terminal
streamlit run app.py
```

### Refreshing 10-Year ML + TimesFM Forecast Cones
Each ticker's forecast model can be refreshed independently:
```bash
python strategies/goog/forecast_model.py
python strategies/amzn/forecast_model.py
python strategies/nvda/forecast_model.py
python strategies/msft/forecast_model.py
python strategies/jpm/forecast_model.py
python strategies/isrg/forecast_model.py
```
