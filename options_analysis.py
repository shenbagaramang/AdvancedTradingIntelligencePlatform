"""
options_analysis.py - Options Chain Analysis & Smart Money Tracking
Fetches NSE options data and computes PCR, Max Pain, OI signals
"""

import requests
import pandas as pd
import numpy as np
import json
import time
import logging
from datetime import datetime
from typing import Optional, Dict, Tuple

logger = logging.getLogger(__name__)

NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120",
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Referer": "https://www.nseindia.com/option-chain",
}

NSE_OPTION_CHAIN_URL = "https://www.nseindia.com/api/option-chain-indices?symbol={symbol}"
NSE_SESSION_URL = "https://www.nseindia.com"


def _get_nse_session() -> requests.Session:
    """Create a valid NSE session with required cookies."""
    session = requests.Session()
    try:
        session.get(NSE_SESSION_URL, headers=NSE_HEADERS, timeout=10)
        time.sleep(1)
    except Exception as e:
        logger.warning(f"NSE session init failed: {e}")
    return session


def fetch_options_chain(symbol: str = "NIFTY") -> Optional[Dict]:
    """
    Fetch live options chain from NSE.
    Falls back to synthetic data if NSE is unreachable.
    """
    session = _get_nse_session()
    url = NSE_OPTION_CHAIN_URL.format(symbol=symbol)
    try:
        resp = session.get(url, headers=NSE_HEADERS, timeout=15)
        if resp.status_code == 200:
            return resp.json()
    except Exception as e:
        logger.warning(f"NSE options fetch failed: {e}. Using synthetic data.")
    return _generate_synthetic_options(symbol)


def _generate_synthetic_options(symbol: str = "NIFTY") -> Dict:
    """Generate realistic synthetic options data for demo/fallback."""
    np.random.seed(int(datetime.now().strftime("%H%M")) % 100)

    if symbol == "NIFTY":
        spot = np.random.uniform(22000, 23500)
        step = 50
    else:  # BANKNIFTY
        spot = np.random.uniform(48000, 52000)
        step = 100

    atm = round(spot / step) * step
    strikes = [atm + (i * step) for i in range(-15, 16)]

    records = []
    for strike in strikes:
        moneyness = (strike - spot) / spot
        call_oi = max(100, int(np.random.exponential(500000) * np.exp(-abs(moneyness) * 20)))
        put_oi = max(100, int(np.random.exponential(500000) * np.exp(-abs(moneyness) * 20)))
        call_oi_chg = int(np.random.normal(call_oi * 0.05, call_oi * 0.1))
        put_oi_chg = int(np.random.normal(put_oi * 0.05, put_oi * 0.1))

        intrinsic_call = max(0, spot - strike)
        intrinsic_put = max(0, strike - spot)
        time_val = abs(moneyness) * 200 + np.random.uniform(10, 80)
        call_ltp = round(intrinsic_call + time_val, 2)
        put_ltp = round(intrinsic_put + time_val, 2)

        records.append({
            "strikePrice": strike,
            "CE": {
                "openInterest": call_oi,
                "changeinOpenInterest": call_oi_chg,
                "totalTradedVolume": int(call_oi * np.random.uniform(0.1, 0.5)),
                "lastPrice": call_ltp,
                "impliedVolatility": round(np.random.uniform(10, 30), 2),
                "change": round(np.random.uniform(-50, 50), 2),
            },
            "PE": {
                "openInterest": put_oi,
                "changeinOpenInterest": put_oi_chg,
                "totalTradedVolume": int(put_oi * np.random.uniform(0.1, 0.5)),
                "lastPrice": put_ltp,
                "impliedVolatility": round(np.random.uniform(10, 30), 2),
                "change": round(np.random.uniform(-50, 50), 2),
            }
        })

    return {
        "records": {
            "data": records,
            "underlyingValue": spot,
            "timestamp": datetime.now().strftime("%d-%b-%Y %H:%M:%S"),
            "strikePrices": strikes
        },
        "filtered": {"data": records}
    }


EXPECTED_OPT_COLS = [
    "strike", "call_oi", "call_oi_chg", "call_vol", "call_ltp", "call_iv",
    "put_oi", "put_oi_chg", "put_vol", "put_ltp", "put_iv"
]

def _empty_options_df() -> pd.DataFrame:
    return pd.DataFrame(columns=EXPECTED_OPT_COLS)

def parse_options_chain(data: Dict) -> Tuple[pd.DataFrame, float]:
    """Parse raw options chain JSON into a structured DataFrame."""
    if not data or not isinstance(data, dict):
        return _empty_options_df(), 0.0

    records = data.get("records", {}).get("data", [])
    spot_price = data.get("records", {}).get("underlyingValue", 0)

    rows = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        strike = rec.get("strikePrice", 0)
        ce = rec.get("CE", {}) or {}
        pe = rec.get("PE", {}) or {}
        rows.append({
            "strike": float(strike or 0),
            "call_oi": float(ce.get("openInterest", 0) or 0),
            "call_oi_chg": float(ce.get("changeinOpenInterest", 0) or 0),
            "call_vol": float(ce.get("totalTradedVolume", 0) or 0),
            "call_ltp": float(ce.get("lastPrice", 0) or 0),
            "call_iv": float(ce.get("impliedVolatility", 0) or 0),
            "put_oi": float(pe.get("openInterest", 0) or 0),
            "put_oi_chg": float(pe.get("changeinOpenInterest", 0) or 0),
            "put_vol": float(pe.get("totalTradedVolume", 0) or 0),
            "put_ltp": float(pe.get("lastPrice", 0) or 0),
            "put_iv": float(pe.get("impliedVolatility", 0) or 0),
        })

    if not rows:
        return _empty_options_df(), float(spot_price)

    df = pd.DataFrame(rows)
    for col in EXPECTED_OPT_COLS:
        if col not in df.columns:
            df[col] = 0.0

    df = df.sort_values("strike").reset_index(drop=True)
    return df, float(spot_price)


def calculate_pcr(df: pd.DataFrame) -> Dict:
    """Calculate Put-Call Ratio (OI based and Volume based)."""
    total_call_oi = df["call_oi"].sum()
    total_put_oi = df["put_oi"].sum()
    total_call_vol = df["call_vol"].sum()
    total_put_vol = df["put_vol"].sum()

    pcr_oi = round(total_put_oi / total_call_oi, 3) if total_call_oi > 0 else 0
    pcr_vol = round(total_put_vol / total_call_vol, 3) if total_call_vol > 0 else 0

    if pcr_oi >= 1.3:
        sentiment = "Extremely Bullish (Contrarian)"
        color = "🟢"
    elif pcr_oi >= 1.0:
        sentiment = "Bullish"
        color = "🟢"
    elif pcr_oi >= 0.7:
        sentiment = "Neutral"
        color = "🟡"
    elif pcr_oi >= 0.5:
        sentiment = "Bearish"
        color = "🔴"
    else:
        sentiment = "Extremely Bearish"
        color = "🔴"

    return {
        "pcr_oi": pcr_oi,
        "pcr_vol": pcr_vol,
        "total_call_oi": total_call_oi,
        "total_put_oi": total_put_oi,
        "sentiment": sentiment,
        "color": color
    }


def calculate_max_pain(df: pd.DataFrame) -> float:
    """
    Calculate Max Pain level - the strike where options writers
    lose the least money (buyers lose the most).
    """
    if df.empty:
        return 0

    strikes = df["strike"].values
    max_pain_loss = {}

    for target_strike in strikes:
        call_loss = ((target_strike - strikes) * df["call_oi"].values).clip(min=0).sum()
        put_loss = ((strikes - target_strike) * df["put_oi"].values).clip(min=0).sum()
        max_pain_loss[target_strike] = call_loss + put_loss

    max_pain = min(max_pain_loss, key=max_pain_loss.get)
    return float(max_pain)


def get_support_resistance(df: pd.DataFrame) -> Dict:
    """Identify key support and resistance from OI."""
    if df.empty:
        return {"support": 0, "resistance": 0}

    max_put_oi_idx = df["put_oi"].idxmax()
    max_call_oi_idx = df["call_oi"].idxmax()

    support = df.loc[max_put_oi_idx, "strike"]
    resistance = df.loc[max_call_oi_idx, "strike"]

    return {
        "support": float(support),
        "resistance": float(resistance),
        "support_oi": int(df.loc[max_put_oi_idx, "put_oi"]),
        "resistance_oi": int(df.loc[max_call_oi_idx, "call_oi"])
    }


def get_oi_signals(df: pd.DataFrame, spot: float) -> Dict:
    """
    Derive bullish/bearish signals from OI change patterns.
    Smart money leaves footprints in OI changes.
    """
    if df.empty:
        return {"signal": "NEUTRAL", "reasons": []}

    # OTM calls and puts
    otm_calls = df[df["strike"] > spot]
    otm_puts = df[df["strike"] < spot]

    call_oi_build = otm_calls["call_oi_chg"].sum()
    put_oi_build = otm_puts["put_oi_chg"].sum()
    call_oi_unwind = otm_calls[otm_calls["call_oi_chg"] < 0]["call_oi_chg"].sum()
    put_oi_unwind = otm_puts[otm_puts["put_oi_chg"] < 0]["put_oi_chg"].sum()

    reasons = []
    bull_score = 0
    bear_score = 0

    if call_oi_build > 500000:
        bear_score += 2
        reasons.append(f"Call OI build-up: {call_oi_build:,.0f} (Resistance forming)")
    if put_oi_build > 500000:
        bull_score += 2
        reasons.append(f"Put OI build-up: {put_oi_build:,.0f} (Support forming)")
    if call_oi_unwind < -200000:
        bull_score += 3
        reasons.append(f"Call OI unwinding (Shorts covering - Bullish)")
    if put_oi_unwind < -200000:
        bear_score += 3
        reasons.append(f"Put OI unwinding (Longs exiting - Bearish)")

    if bull_score > bear_score + 2:
        signal = "BULLISH"
    elif bear_score > bull_score + 2:
        signal = "BEARISH"
    else:
        signal = "NEUTRAL"

    return {
        "signal": signal,
        "bull_score": bull_score,
        "bear_score": bear_score,
        "call_oi_build": int(call_oi_build),
        "put_oi_build": int(put_oi_build),
        "reasons": reasons
    }


def get_full_options_analysis(symbol: str = "NIFTY") -> Dict:
    """Main entry point: full options analysis for a given index."""
    raw_data = fetch_options_chain(symbol)
    df, spot = parse_options_chain(raw_data)

    # If parsing failed or returned empty, force synthetic
    if df.empty or "call_oi" not in df.columns:
        raw_data = _generate_synthetic_options(symbol)
        df, spot = parse_options_chain(raw_data)

    pcr = calculate_pcr(df)
    max_pain = calculate_max_pain(df)
    sr = get_support_resistance(df)
    oi_signals = get_oi_signals(df, spot)

    return {
        "symbol": symbol,
        "spot": spot,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "options_df": df,
        "pcr": pcr,
        "max_pain": max_pain,
        "support_resistance": sr,
        "oi_signals": oi_signals
    }
