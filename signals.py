"""
signals.py - Advanced Signal Engine (Level 3)
Multi-factor trading signal generation with confidence scoring
"""

import pandas as pd
import numpy as np
import sqlite3
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)
DB_PATH = "trading_data.db"


def _compute_ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _compute_macd(series: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
    ema12 = _compute_ema(series, 12)
    ema26 = _compute_ema(series, 26)
    macd_line = ema12 - ema26
    signal_line = _compute_ema(macd_line, 9)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    close = df["close"]
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _compute_bollinger(series: pd.Series, period: int = 20) -> Tuple[pd.Series, pd.Series, pd.Series]:
    mid = series.rolling(period).mean()
    std = series.rolling(period).std()
    upper = mid + 2 * std
    lower = mid - 2 * std
    return upper, mid, lower


def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add all technical indicators to OHLCV DataFrame."""
    if df is None or len(df) < 30:
        return df

    df = df.copy()
    close = df["close"]
    volume = df["volume"]

    # Trend EMAs
    df["ema20"] = _compute_ema(close, 20)
    df["ema50"] = _compute_ema(close, 50)
    df["ema200"] = _compute_ema(close, 200)

    # Momentum
    df["rsi"] = _compute_rsi(close)
    df["macd"], df["macd_signal"], df["macd_hist"] = _compute_macd(close)

    # Volatility
    df["atr"] = _compute_atr(df)
    df["bb_upper"], df["bb_mid"], df["bb_lower"] = _compute_bollinger(close)

    # Volume
    df["vol_sma20"] = volume.rolling(20).mean()
    df["vol_spike"] = volume / df["vol_sma20"].replace(0, np.nan)

    # Price relative to EMAs
    df["above_ema20"] = close > df["ema20"]
    df["above_ema50"] = close > df["ema50"]
    df["above_ema200"] = close > df["ema200"]

    # Breakout detection
    df["52w_high"] = df["high"].rolling(252).max()
    df["52w_low"] = df["low"].rolling(252).min()
    df["near_52w_high"] = close >= df["52w_high"] * 0.97

    return df


def analyze_trend(df: pd.DataFrame) -> Dict:
    """EMA alignment-based trend analysis."""
    if df is None or len(df) < 10:
        return {"score": 0, "label": "Unknown", "reasons": []}

    latest = df.iloc[-1]
    score = 0
    reasons = []

    if latest.get("above_ema20"):
        score += 15
        reasons.append("Price above EMA 20")
    else:
        score -= 10
        reasons.append("Price below EMA 20 (bearish)")

    if latest.get("above_ema50"):
        score += 20
        reasons.append("Price above EMA 50")
    else:
        score -= 15

    if latest.get("above_ema200"):
        score += 25
        reasons.append("Price above EMA 200 (strong bull)")
    else:
        score -= 20
        reasons.append("Price below EMA 200 (bear zone)")

    ema20 = latest.get("ema20", 0)
    ema50 = latest.get("ema50", 0)
    ema200 = latest.get("ema200", 0)
    if ema20 > ema50 > ema200:
        score += 15
        reasons.append("EMA alignment: 20 > 50 > 200 (Perfect Bull)")

    label = "Strong Bull" if score >= 50 else "Bull" if score >= 20 else "Neutral" if score >= 0 else "Bear" if score >= -20 else "Strong Bear"
    return {"score": score, "label": label, "reasons": reasons}


def analyze_momentum(df: pd.DataFrame) -> Dict:
    """RSI + MACD momentum analysis."""
    if df is None or len(df) < 10:
        return {"score": 0, "label": "Unknown", "reasons": []}

    latest = df.iloc[-1]
    score = 0
    reasons = []

    rsi = latest.get("rsi", 50)
    if rsi > 70:
        score += 10
        reasons.append(f"RSI overbought ({rsi:.1f}) — momentum strong but caution")
    elif rsi > 55:
        score += 20
        reasons.append(f"RSI bullish zone ({rsi:.1f})")
    elif rsi > 45:
        score += 5
        reasons.append(f"RSI neutral ({rsi:.1f})")
    elif rsi > 30:
        score -= 10
        reasons.append(f"RSI bearish zone ({rsi:.1f})")
    else:
        score += 5
        reasons.append(f"RSI oversold ({rsi:.1f}) — potential reversal")

    macd_hist = latest.get("macd_hist", 0)
    macd_line = latest.get("macd", 0)
    if macd_hist is not None and not pd.isna(macd_hist):
        if macd_hist > 0 and macd_line > 0:
            score += 20
            reasons.append("MACD bullish crossover confirmed")
        elif macd_hist > 0:
            score += 10
            reasons.append("MACD histogram positive")
        elif macd_hist < 0 and macd_line < 0:
            score -= 20
            reasons.append("MACD bearish — both below zero")
        else:
            score -= 5

    label = "Strong" if score >= 30 else "Positive" if score >= 10 else "Neutral" if score >= -5 else "Negative"
    return {"score": score, "label": label, "reasons": reasons, "rsi": round(rsi, 1)}


def analyze_volume(df: pd.DataFrame) -> Dict:
    """Volume spike and confirmation analysis."""
    if df is None or len(df) < 5:
        return {"score": 0, "reasons": []}

    latest = df.iloc[-1]
    recent = df.iloc[-5:]
    score = 0
    reasons = []

    vol_spike = latest.get("vol_spike", 1)
    if vol_spike is not None and not pd.isna(vol_spike):
        if vol_spike >= 3:
            score += 25
            reasons.append(f"Massive volume spike ({vol_spike:.1f}x avg)")
        elif vol_spike >= 2:
            score += 18
            reasons.append(f"Strong volume surge ({vol_spike:.1f}x avg)")
        elif vol_spike >= 1.5:
            score += 10
            reasons.append(f"Above-avg volume ({vol_spike:.1f}x)")
        elif vol_spike < 0.7:
            score -= 5
            reasons.append("Low volume — weak conviction")

    # Increasing volume trend
    vols = recent["volume"].values
    if len(vols) >= 3 and vols[-1] > vols[-3]:
        score += 5
        reasons.append("Volume trending up")

    return {"score": score, "reasons": reasons, "vol_spike": round(float(vol_spike or 1), 2)}


def analyze_breakout(df: pd.DataFrame) -> Dict:
    """Detect price breakouts with volume confirmation."""
    if df is None or len(df) < 10:
        return {"score": 0, "reasons": [], "breakout": False}

    latest = df.iloc[-1]
    score = 0
    reasons = []
    breakout = False

    if latest.get("near_52w_high"):
        score += 20
        reasons.append("Near 52-week high — Breakout zone")
        breakout = True

    bb_upper = latest.get("bb_upper")
    bb_lower = latest.get("bb_lower")
    close = latest.get("close")

    if bb_upper and close:
        if close > bb_upper:
            score += 15
            reasons.append("Bollinger Band breakout (upper)")
        elif close < bb_lower:
            score -= 15
            reasons.append("Bollinger breakdown (below lower band)")

    return {"score": score, "reasons": reasons, "breakout": breakout}


def generate_signal(
    df: pd.DataFrame,
    symbol: str = "",
    sector_score: float = 0,
    fii_score: float = 0,
    options_score: float = 0
) -> Dict:
    """
    Generate final multi-factor trading signal.
    Combines: Trend + Momentum + Volume + Breakout + Sector + FII + Options
    """
    if df is None or len(df) < 30:
        # Try to get last price from whatever rows we have
        try:
            _price = float(df["close"].iloc[-1]) if df is not None and len(df) > 0 else 0.0
        except Exception:
            _price = 0.0
        return {
            "symbol": symbol,
            "signal": "INSUFFICIENT DATA",
            "signal_color": "#6B7280",
            "confidence": 0,
            "price": _price,
            "rsi": 50.0,
            "vol_spike": 1.0,
            "reasons": ["Not enough historical data"],
            "components": {},
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        }

    df_with_indicators = compute_all_indicators(df)

    trend = analyze_trend(df_with_indicators)
    momentum = analyze_momentum(df_with_indicators)
    volume = analyze_volume(df_with_indicators)
    breakout = analyze_breakout(df_with_indicators)

    # Weighted composite score
    total_score = (
        trend["score"] * 0.30 +
        momentum["score"] * 0.25 +
        volume["score"] * 0.20 +
        breakout["score"] * 0.10 +
        sector_score * 0.08 +
        fii_score * 0.07
    )

    # Add options overlay
    if options_score > 0:
        total_score += options_score * 0.05

    # Convert to confidence (0-100)
    raw_score = total_score
    confidence = min(95, max(5, int(50 + raw_score)))

    # Signal classification
    if confidence >= 78:
        signal = "STRONG BUY"
        signal_color = "#00C853"
    elif confidence >= 63:
        signal = "BUY"
        signal_color = "#69F0AE"
    elif confidence >= 45:
        signal = "HOLD"
        signal_color = "#FFD740"
    elif confidence >= 30:
        signal = "SELL"
        signal_color = "#FF6D00"
    else:
        signal = "STRONG SELL"
        signal_color = "#D50000"

    # Aggregate reasons
    all_reasons = (
        trend["reasons"] +
        momentum["reasons"] +
        volume["reasons"] +
        breakout["reasons"]
    )
    if sector_score > 5:
        all_reasons.append("Strong sector momentum supporting")
    if fii_score > 5:
        all_reasons.append("FII buying activity detected")
    if options_score > 5:
        all_reasons.append("Options data confirms bullish bias")

    # Latest price info
    latest = df_with_indicators.iloc[-1]
    price = float(latest.get("close", 0))
    rsi_val = momentum.get("rsi", 50)

    result = {
        "symbol": symbol,
        "signal": signal,
        "signal_color": signal_color,
        "confidence": confidence,
        "price": round(price, 2),
        "rsi": rsi_val,
        "vol_spike": volume.get("vol_spike", 1),
        "reasons": all_reasons[:6],  # Top 6 reasons
        "components": {
            "trend": trend["score"],
            "momentum": momentum["score"],
            "volume": volume["score"],
            "breakout": breakout["score"],
            "sector": sector_score,
            "fii": fii_score
        },
        "timestamp": datetime.now().strftime("%H:%M:%S")
    }

    # Log to DB
    _log_signal(result)
    return result


def _log_signal(signal: Dict):
    """Log signal to SQLite for historical analysis."""
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("""
            INSERT INTO signals_log (symbol, signal, confidence, reasons, timestamp)
            VALUES (?, ?, ?, ?, ?)
        """, (
            signal["symbol"],
            signal["signal"],
            signal["confidence"],
            " | ".join(signal["reasons"]),
            signal["timestamp"]
        ))
        conn.commit()
        conn.close()
    except:
        pass


def run_backtest(df: pd.DataFrame, mode: str = "swing") -> Dict:
    """
    Mini backtest engine.
    mode: 'swing' (daily, 1 year) or 'intraday' (5m, 30 days)
    """
    if df is None or len(df) < 50:
        return {"error": "Insufficient data for backtest"}

    df_ind = compute_all_indicators(df)
    df_ind = df_ind.dropna().copy()

    signals = []
    for i in range(50, len(df_ind)):
        row = df_ind.iloc[i]
        prev = df_ind.iloc[i - 1]

        # Simple signal rules for backtest
        buy = (
            row["above_ema20"] and
            row["rsi"] > 50 and row["rsi"] < 70 and
            row["macd_hist"] > 0 and
            row["vol_spike"] > 1.2
        )
        sell = (
            not row["above_ema20"] and
            row["rsi"] < 50 and
            row["macd_hist"] < 0
        )

        if buy:
            signals.append(("BUY", row["close"], df_ind.index[i]))
        elif sell:
            signals.append(("SELL", row["close"], df_ind.index[i]))

    # Calculate P&L from signal pairs
    trades = []
    position = None
    for sig, price, ts in signals:
        if sig == "BUY" and position is None:
            position = {"entry": price, "entry_ts": ts}
        elif sig == "SELL" and position is not None:
            pnl = (price - position["entry"]) / position["entry"] * 100
            trades.append({"entry": position["entry"], "exit": price, "pnl_pct": pnl})
            position = None

    if not trades:
        return {"error": "No completed trades in backtest period", "signals_count": len(signals)}

    pnls = [t["pnl_pct"] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    accuracy = len(wins) / len(pnls) * 100 if pnls else 0
    avg_win = np.mean(wins) if wins else 0
    avg_loss = abs(np.mean(losses)) if losses else 0.01
    profit_factor = (sum(wins) / abs(sum(losses))) if losses else float("inf")

    # Max drawdown
    cumulative = np.cumsum(pnls)
    running_max = np.maximum.accumulate(cumulative)
    drawdown = running_max - cumulative
    max_drawdown = float(np.max(drawdown)) if len(drawdown) > 0 else 0

    return {
        "total_trades": len(pnls),
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "accuracy_pct": round(accuracy, 1),
        "profit_factor": round(float(profit_factor), 2) if profit_factor != float("inf") else 99.0,
        "avg_win_pct": round(avg_win, 2),
        "avg_loss_pct": round(avg_loss, 2),
        "max_drawdown_pct": round(max_drawdown, 2),
        "total_return_pct": round(float(np.sum(pnls)), 2),
        "mode": mode
    }


def batch_scan_stocks(
    symbols: List[str],
    fetch_fn,
    sector_scores: Dict = None,
    fii_score: float = 0,
    mode: str = "daily"
) -> pd.DataFrame:
    """
    Scan multiple stocks and generate signals for all.
    fetch_fn: callable(symbol) -> DataFrame
    """
    results = []
    for sym in symbols:
        try:
            df = fetch_fn(sym)
            if df is None or len(df) < 30:
                continue
            sec_score = 0
            if sector_scores:
                for sector, stocks in __import__("sector_rotation").SECTOR_STOCKS.items():
                    if sym in stocks:
                        sec_score = sector_scores.get(sector, 0)
                        break
            sig = generate_signal(df, symbol=sym, sector_score=sec_score, fii_score=fii_score)
            results.append(sig)
        except Exception as e:
            logger.debug(f"Signal gen failed for {sym}: {e}")

    if not results:
        return pd.DataFrame()

    df_out = pd.DataFrame([{
        "Symbol": r["symbol"],
        "Signal": r["signal"],
        "Confidence": r["confidence"],
        "Price": r["price"],
        "RSI": r["rsi"],
        "Vol Spike": r["vol_spike"],
        "Top Reason": r["reasons"][0] if r["reasons"] else "",
        "Timestamp": r["timestamp"]
    } for r in results])

    df_out = df_out.sort_values("Confidence", ascending=False).reset_index(drop=True)
    return df_out
