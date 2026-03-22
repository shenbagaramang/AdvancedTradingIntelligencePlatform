"""
fii_dii.py - FII/DII Activity Tracker
Fetches and analyzes Foreign & Domestic Institutional Investor flows
"""

import requests
import pandas as pd
import numpy as np
import sqlite3
import logging
from datetime import datetime, timedelta
from typing import Optional, Dict, List

logger = logging.getLogger(__name__)
DB_PATH = "trading_data.db"

NSE_FII_URL = "https://www.nseindia.com/api/fiidiiTradeReact"
NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120",
    "Referer": "https://www.nseindia.com/reports/fii-dii",
    "Accept": "application/json"
}


def fetch_fii_dii_data() -> pd.DataFrame:
    """
    Fetch FII/DII data from NSE. Falls back to synthetic generation.
    Returns DataFrame with columns: date, fii_buy, fii_sell, fii_net, dii_buy, dii_sell, dii_net
    """
    try:
        session = requests.Session()
        session.get("https://www.nseindia.com", headers=NSE_HEADERS, timeout=10)
        resp = session.get(NSE_FII_URL, headers=NSE_HEADERS, timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            df = _parse_nse_fii(data)
            if not df.empty:
                _cache_fii_data(df)
                return df
    except Exception as e:
        logger.warning(f"NSE FII fetch failed: {e}. Generating synthetic data.")

    cached = _load_cached_fii()
    if not cached.empty:
        return cached

    return _generate_synthetic_fii()


def _parse_nse_fii(data) -> pd.DataFrame:
    """Parse NSE FII/DII JSON response."""
    records = []
    try:
        for item in data:
            records.append({
                "date": item.get("date", ""),
                "fii_buy": float(str(item.get("fiiBuyValue", "0")).replace(",", "")),
                "fii_sell": float(str(item.get("fiiSellValue", "0")).replace(",", "")),
                "fii_net": float(str(item.get("fiiNetValue", "0")).replace(",", "")),
                "dii_buy": float(str(item.get("diiBuyValue", "0")).replace(",", "")),
                "dii_sell": float(str(item.get("diiSellValue", "0")).replace(",", "")),
                "dii_net": float(str(item.get("diiNetValue", "0")).replace(",", "")),
            })
    except Exception as e:
        logger.warning(f"FII parse error: {e}")
    return pd.DataFrame(records)


def _generate_synthetic_fii(days: int = 30) -> pd.DataFrame:
    """Generate realistic synthetic FII/DII flows for demonstration."""
    np.random.seed(42)
    dates = [datetime.now() - timedelta(days=i) for i in range(days, 0, -1)]
    dates = [d for d in dates if d.weekday() < 5]  # Only trading days

    records = []
    fii_trend = 0
    dii_trend = 0

    for d in dates:
        # FII tends to be more volatile
        fii_trend += np.random.normal(0, 500)
        fii_trend = np.clip(fii_trend, -3000, 3000)
        fii_buy = round(np.random.uniform(8000, 20000) + max(0, fii_trend), 2)
        fii_sell = round(np.random.uniform(8000, 20000) + max(0, -fii_trend), 2)
        fii_net = round(fii_buy - fii_sell, 2)

        # DII tends to buy when FII sells (natural counterbalance)
        dii_bias = -fii_net * 0.3 + np.random.normal(0, 300)
        dii_buy = round(np.random.uniform(5000, 15000) + max(0, dii_bias), 2)
        dii_sell = round(np.random.uniform(5000, 15000) + max(0, -dii_bias), 2)
        dii_net = round(dii_buy - dii_sell, 2)

        records.append({
            "date": d.strftime("%d-%b-%Y"),
            "fii_buy": fii_buy,
            "fii_sell": fii_sell,
            "fii_net": fii_net,
            "dii_buy": dii_buy,
            "dii_sell": dii_sell,
            "dii_net": dii_net
        })

    return pd.DataFrame(records)


def _cache_fii_data(df: pd.DataFrame):
    """Cache FII/DII data to SQLite."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS fii_dii_cache (
            date TEXT PRIMARY KEY,
            fii_buy REAL, fii_sell REAL, fii_net REAL,
            dii_buy REAL, dii_sell REAL, dii_net REAL
        )
    """)
    for _, row in df.iterrows():
        conn.execute("""
            INSERT OR REPLACE INTO fii_dii_cache VALUES (?,?,?,?,?,?,?)
        """, (row["date"], row["fii_buy"], row["fii_sell"], row["fii_net"],
              row["dii_buy"], row["dii_sell"], row["dii_net"]))
    conn.commit()
    conn.close()


def _load_cached_fii() -> pd.DataFrame:
    """Load FII/DII data from cache."""
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query("SELECT * FROM fii_dii_cache ORDER BY date DESC LIMIT 30", conn)
        conn.close()
        return df
    except:
        return pd.DataFrame()


def analyze_fii_dii(df: pd.DataFrame) -> Dict:
    """
    Analyze FII/DII trends and produce market sentiment signals.
    """
    if df.empty:
        return {"signal": "NEUTRAL", "trend": "No Data"}

    # Last 5 days
    recent = df.head(5) if len(df) >= 5 else df
    fii_net_5d = recent["fii_net"].sum()
    dii_net_5d = recent["dii_net"].sum()

    # Latest day
    latest = df.iloc[0]
    fii_today = latest["fii_net"]
    dii_today = latest["dii_net"]

    # Trend analysis
    if len(df) >= 10:
        fii_ma5 = df.head(5)["fii_net"].mean()
        fii_ma10 = df.head(10)["fii_net"].mean()
        fii_trend_improving = fii_ma5 > fii_ma10
    else:
        fii_trend_improving = fii_net_5d > 0

    # Signal logic
    reasons = []
    confidence = 50

    if fii_net_5d > 5000 and dii_net_5d > 2000:
        signal = "STRONG BULLISH"
        confidence = 85
        reasons.append("Both FII & DII net buyers (5-day)")
    elif fii_net_5d > 3000:
        signal = "BULLISH"
        confidence = 70
        reasons.append("FII net positive (5-day flow)")
    elif fii_net_5d < -5000 and dii_net_5d < -2000:
        signal = "STRONG BEARISH"
        confidence = 80
        reasons.append("Both FII & DII net sellers")
    elif fii_net_5d < -3000:
        signal = "BEARISH"
        confidence = 65
        reasons.append("FII net negative (sell-off)")
    elif dii_net_5d > 3000 and fii_net_5d < 0:
        signal = "CAUTIOUS BULLISH"
        confidence = 55
        reasons.append("DII supporting, FII selling")
    else:
        signal = "NEUTRAL"
        confidence = 50

    if fii_trend_improving:
        reasons.append("FII buying trend accelerating")
        confidence = min(95, confidence + 5)

    if fii_today > 2000:
        reasons.append(f"Strong FII buying today: ₹{fii_today:,.0f} Cr")
    elif fii_today < -2000:
        reasons.append(f"FII selling today: ₹{fii_today:,.0f} Cr")

    # Rolling stats
    fii_5d_avg = recent["fii_net"].mean()
    dii_5d_avg = recent["dii_net"].mean()

    return {
        "signal": signal,
        "confidence": confidence,
        "reasons": reasons,
        "fii_net_5d": round(fii_net_5d, 2),
        "dii_net_5d": round(dii_net_5d, 2),
        "fii_today": round(fii_today, 2),
        "dii_today": round(dii_today, 2),
        "fii_5d_avg": round(fii_5d_avg, 2),
        "dii_5d_avg": round(dii_5d_avg, 2),
        "fii_trend_improving": fii_trend_improving
    }


def get_fii_dii_summary() -> Dict:
    """Main entry: fetch data + analysis."""
    df = fetch_fii_dii_data()
    analysis = analyze_fii_dii(df)
    return {
        "data": df,
        "analysis": analysis,
        "timestamp": datetime.now().strftime("%H:%M:%S %d-%b-%Y")
    }
