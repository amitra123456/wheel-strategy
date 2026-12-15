"""
Shared Alpaca Live Options Feed Helper for ANT_SOX Wheel Desks.
Uses OptionHistoricalDataClient.get_option_chain() with credentials from .env
(APCA_API_KEY_ID, APCA_API_SECRET_KEY) to return real-time/OPRA Bid, Ask, Last,
Implied Volatility, and native Greeks (Delta) in the exact DataFrame schema
expected by googl_wheel_desk.py and amzn_wheel_desk.py.
"""

import os
import re
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except Exception:
    pass

_OCC_RE = re.compile(r"^([A-Z]+)(\d{6})([CP])(\d{8})$")


def _parse_occ(sym: str):
    m = _OCC_RE.match(sym)
    if not m:
        return None
    root, yymmdd, cp, k_raw = m.groups()
    strike = int(k_raw) / 1000.0
    return root, yymmdd, cp, strike


def fetch_alpaca_option_chain_df(
    symbol: str,
    exp_str: str,
    spot: float,
    strike_window: float = 80.0,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Fetches live option chain snapshots from Alpaca for (symbol, exp_str).
    Returns (puts_df, calls_df, source_label). On failure returns (empty, empty, 'NONE').
    """
    key = os.getenv("APCA_API_KEY_ID")
    secret = os.getenv("APCA_API_SECRET_KEY")
    if not key or not secret or not exp_str:
        return pd.DataFrame(), pd.DataFrame(), "NONE"

    try:
        from alpaca.data.historical.option import OptionHistoricalDataClient
        from alpaca.data.requests import OptionChainRequest

        client = OptionHistoricalDataClient(key, secret)
        lo_k = max(1.0, float(spot) - float(strike_window))
        hi_k = float(spot) + float(strike_window)
        req = OptionChainRequest(
            underlying_symbol=symbol.upper(),
            expiration_date=exp_str,
            strike_price_gte=lo_k,
            strike_price_lte=hi_k,
        )
        chain = client.get_option_chain(req)
        if not chain:
            return pd.DataFrame(), pd.DataFrame(), "NONE"

        put_rows = []
        call_rows = []
        for occ_sym, snap in chain.items():
            parsed = _parse_occ(occ_sym)
            if not parsed:
                continue
            _, _, cp, strike = parsed
            q = getattr(snap, "latest_quote", None)
            t = getattr(snap, "latest_trade", None)
            g = getattr(snap, "greeks", None)

            bid = float(q.bid_price) if (q is not None and q.bid_price is not None) else 0.0
            ask = float(q.ask_price) if (q is not None and q.ask_price is not None) else 0.0
            last_px = float(t.price) if (t is not None and t.price is not None) else (
                round((bid + ask) / 2.0, 2) if (bid > 0 and ask > 0) else 0.0
            )
            iv = float(snap.implied_volatility) if getattr(snap, "implied_volatility", None) is not None else np.nan
            delta_val = float(g.delta) if (g is not None and g.delta is not None) else np.nan

            row = {
                "contractSymbol": occ_sym,
                "strike": float(strike),
                "bid": bid,
                "ask": ask,
                "lastPrice": last_px,
                "impliedVolatility": iv,
                "delta_alpaca": delta_val,
                "volume": int(t.size) if (t is not None and getattr(t, "size", None) is not None) else 0,
                "openInterest": 0,
                "data_source": "ALPACA",
            }
            if cp == "P":
                put_rows.append(row)
            else:
                call_rows.append(row)

        puts_df = pd.DataFrame(put_rows).sort_values("strike").reset_index(drop=True) if put_rows else pd.DataFrame()
        calls_df = pd.DataFrame(call_rows).sort_values("strike").reset_index(drop=True) if call_rows else pd.DataFrame()
        if puts_df.empty and calls_df.empty:
            return pd.DataFrame(), pd.DataFrame(), "NONE"
        return puts_df, calls_df, "ALPACA"
    except Exception:
        return pd.DataFrame(), pd.DataFrame(), "NONE"
