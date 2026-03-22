# TradeSense AI — Level 3 Advanced Trading Intelligence Platform
## NSE/BSE Real-Time Market Scanner

---

## 🏗️ Architecture

```
trading_platform/
├── app.py                  # Main Streamlit UI (all 6 tabs)
├── live_data.py            # Live market data engine (yfinance + SQLite cache)
├── options_analysis.py     # Options chain: PCR, Max Pain, OI signals
├── fii_dii.py              # FII/DII activity tracker
├── sector_rotation.py      # Sector rotation detection engine
├── signals.py              # Multi-factor signal engine + backtest
├── requirements.txt        # Python dependencies
├── trading_data.db         # Auto-created SQLite database
└── README.md               # This file
```

---

## ⚙️ Setup Instructions

### 1. Prerequisites
- Python 3.9 or higher
- pip (package manager)

### 2. Create Virtual Environment (Recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the Platform
```bash
streamlit run app.py
```

The app will open at: **http://localhost:8501**

---

## 📡 Data Sources

| Feature           | Primary Source     | Fallback               |
|-------------------|--------------------|------------------------|
| Stock OHLCV       | yfinance           | SQLite cache           |
| Index Data        | yfinance (^NSEI)   | Synthetic simulation   |
| Options Chain     | NSE India API      | Synthetic generation   |
| FII/DII Data      | NSE India API      | Synthetic simulation   |
| Sector Rotation   | NSE Sector indices | Stock-level aggregation|

> **Note:** NSE India's API sometimes blocks automated requests. The platform gracefully falls back to realistic synthetic data for demonstration purposes.

---

## 🖥️ Feature Guide

### Tab 1: Scanner
- Select stocks to scan (5–50 from Nifty 50)
- Filter by sector, signal type, minimum confidence
- View signal distribution chart and interactive heatmap
- Signals: STRONG BUY → BUY → HOLD → SELL → STRONG SELL

### Tab 2: Live Market
- Candlestick chart with EMA 20/50/200 overlays
- Bollinger Bands, Volume, RSI sub-plots
- Toggle Daily or Intraday (5m/15m) mode
- Per-stock signal display

### Tab 3: Options Chain
- NIFTY or BANKNIFTY options chain
- PCR (OI and Volume), Max Pain, Support/Resistance
- OI distribution bar chart with spot/max pain markers
- Color-highlighted table: support (green) / resistance (red)

### Tab 4: Sector Rotation
- Performance for 8 sectors: Banking, IT, Pharma, FMCG, Energy, Auto, Metals, Realty
- 1D / 5D / 20D returns + volume ratio
- Rotation message: "Money flowing into: BANKING"
- Market cycle phase detection
- Top 5 stocks in leading sector

### Tab 5: Portfolio / FII Tracker / Alerts
- FII/DII net flows: daily + 5-day rolling
- Signal: STRONG BULLISH / BULLISH / NEUTRAL / BEARISH
- Combined flow chart with 5D moving average
- Smart alert feed from scanner signals

### Tab 6: Backtest
- Swing mode: 1 year of daily data
- Intraday mode: 5-day 5m candles
- EMA + RSI + MACD + Volume spike strategy
- Output: Accuracy %, Profit Factor, Max Drawdown, Total Return

---

## 📊 Signal Engine Logic

**Confidence Score Formula:**
```
Score = Trend(30%) + Momentum(25%) + Volume(20%) + Breakout(10%) + Sector(8%) + FII(7%)
```

**Trend Factors:**
- Price above EMA 20/50/200
- EMA alignment (20 > 50 > 200 = Perfect Bull)

**Momentum Factors:**
- RSI zone (50–70 = Bullish, <30 = Oversold/Reversal potential)
- MACD histogram direction + MACD line position

**Volume Factors:**
- Volume spike vs 20-day average (3x = Massive, 2x = Strong, 1.5x = Elevated)

**Breakout Factors:**
- Near 52-week high
- Bollinger Band breakout

---

## ⚡ Performance Notes

- SQLite cache prevents redundant API calls
- yfinance requests throttled with 50ms delay
- Cache TTL: 60s (intraday), 300s (daily), 180s (options), 600s (FII)
- Batch scanning limited to 50 stocks max per session
- Auto-refresh available at 5-minute intervals

---

## ⚠️ Disclaimer

This platform is **for educational and research purposes only**.  
It does **not constitute financial advice**.  
Past signal performance does not guarantee future results.  
Always consult a SEBI-registered investment advisor before trading.  
The authors accept no liability for trading losses.

---

## 🔧 Troubleshooting

**App won't start:**
```bash
pip install --upgrade streamlit yfinance plotly
```

**NSE data unavailable:**
The app automatically uses synthetic data — this is expected behavior when NSE blocks requests. All calculations and UI features remain fully functional.

**yfinance rate limit:**
Wait 1–2 minutes between large scans. The SQLite cache will serve previously fetched data.

**`pandas-ta` import error:**
```bash
pip install pandas-ta --upgrade
```
# AdvancedTradingIntelligencePlatform
# AdvancedTradingIntelligencePlatform
