"""
live_data.py - Live Market Data Engine
Fetches intraday and daily OHLCV data with caching via SQLite
"""

import yfinance as yf
import pandas as pd
import numpy as np
import sqlite3
import time
import logging
from datetime import datetime, timedelta
from typing import Optional, Dict, List

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DB_PATH = "trading_data.db"
NSE_SUFFIX = ".NS"
BSE_SUFFIX = ".BO"

# ─────────────────────────────────────────────────────────────────────────────
# NIFTY 50
# ─────────────────────────────────────────────────────────────────────────────
NIFTY50_STOCKS = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
    "HINDUNILVR", "SBIN", "BHARTIARTL", "KOTAKBANK", "ITC",
    "LT", "HCLTECH", "AXISBANK", "ASIANPAINT", "MARUTI",
    "SUNPHARMA", "TITAN", "BAJFINANCE", "WIPRO", "ULTRACEMCO",
    "ONGC", "NTPC", "POWERGRID", "TECHM", "NESTLEIND",
    "TATAMOTORS", "TATASTEEL", "JSWSTEEL", "COALINDIA", "BPCL",
    "DRREDDY", "CIPLA", "APOLLOHOSP", "DIVISLAB", "EICHERMOT",
    "BAJAJFINSV", "ADANIPORTS", "BRITANNIA", "HINDALCO", "GRASIM",
    "INDUSINDBK", "M&M", "HEROMOTOCO", "TATACONSUM", "SBILIFE",
    "HDFCLIFE", "BAJAJ-AUTO", "UPL", "LTIM", "ADANIENT",
]

# ─────────────────────────────────────────────────────────────────────────────
# NIFTY NEXT 50  (ranks 51–100 by free-float market cap)
# ─────────────────────────────────────────────────────────────────────────────
NIFTY_NEXT50_STOCKS = [
    "ADANIGREEN", "ADANIPOWER", "ADANITOTAL", "ATGL", "AWL",
    "BAJAJHLDNG", "BANKBARODA", "BERGEPAINT", "BOSCHLTD", "CANBK",
    "CHOLAFIN", "COLPAL", "CUMMINSIND", "DLF", "DMART",
    "GAIL", "GODREJCP", "GODREJPROP", "HAL", "HAVELLS",
    "ICICIGI", "ICICIPRULI", "INDHOTEL", "INDUSTOWER", "IRCTC",
    "JINDALSTEL", "LICI", "LUPIN", "MARICO", "MCDOWELL-N",
    "MUTHOOTFIN", "NAUKRI", "NHPC", "NMDC", "OFSS",
    "PAGEIND", "PEL", "PIDILITIND", "PIIND", "PNBHOUSING",
    "POLYCAB", "PVR", "RECLTD", "SAIL", "SHRIRAMFIN",
    "SIEMENS", "SRF", "TORNTPHARM", "TRENT", "VEDL",
]

# ─────────────────────────────────────────────────────────────────────────────
# NIFTY MIDCAP 150  (ranks 101–250)
# ─────────────────────────────────────────────────────────────────────────────
NIFTY_MIDCAP150_STOCKS = [
    "ABCAPITAL", "ABFRL", "ABIRLANUVO", "ACC", "AIAENG",
    "AJANTPHARM", "ALKEM", "AMARAJABAT", "AMBUJACEM", "APOLLOTYRE",
    "APLAPOLLO", "APTUS", "ASTRAL", "ATUL", "AUBANK",
    "AUROPHARMA", "BANDHANBNK", "BATAINDIA", "BAYERCROP", "BHARATFORG",
    "BHEL", "BIOCON", "BLUESTARCO", "BRIGADE", "CANFINHOME",
    "CARBORUNIV", "CASTROLIND", "CESC", "CHAMBLFERT", "CHOLAHLDNG",
    "COALINDIA", "COFORGE", "CONCOR", "CRISIL", "CROMPTON",
    "DABUR", "DALBHARAT", "DEEPAKFERT", "DEEPAKNTR", "DELTACORP",
    "EMAMILTD", "ENGINERSIN", "ESCORTS", "EXIDEIND", "FACT",
    "FEDERALBNK", "FINCABLES", "FLUOROCHEM", "FORTIS", "FSL",
    "GLENMARK", "GLAXO", "GMRINFRA", "GNFC", "GRINDWELL",
    "GSPL", "GUJGASLTD", "HAPPSTMNDS", "HSCL", "HUDCO",
    "IDFCFIRSTB", "IIFL", "INDIGOPNTS", "INDIGO", "IOB",
    "IPCALAB", "IRFC", "ISEC", "IEX", "JBCHEPHARM",
    "JKCEMENT", "JKLAKSHMI", "JKPAPER", "JPPOWER", "JSWENERGY",
    "JUBLFOOD", "JUBLINGREA", "KAJARIACER", "KALPATPOWR", "KANSAINER",
    "KFINTECH", "KIMS", "KPITTECH", "KRBL", "KSB",
    "LAURUSLABS", "LAXMIMACH", "LICHSGFIN", "LINDEINDIA", "LTTS",
    "LUXIND", "MAHINDCIE", "MANAPPURAM", "MAZDOCK", "METROPOLIS",
    "MFSL", "MGLAMINES", "MIDHANI", "MINDTREE", "MOTILALOFS",
    "MRF", "MTAR", "NATCOPHARM", "NAVINFLUOR", "NIACL",
    "NLCINDIA", "NOCIL", "NUVOCO", "OBEROIRLTY", "OLAELEC",
    "OIL", "ORIENTCEM", "PAGEIND", "PATATKIN", "PCBL",
    "PERSISTENT", "PGHH", "PHOENIXLTD", "PRESTIGE", "PRINCEPIPE",
    "RADICO", "RAILTEL", "RAINBOW", "RAJRATAN", "RELAXO",
    "ROSSARI", "ROUTE", "RPOWER", "SBICARD", "SCHAEFFLER",
    "SEQUENT", "SHYAMMETL", "SKFINDIA", "SOBHA", "SONACOMS",
    "STARHEALTH", "SUNTV", "SUPRAJIT", "SUPREMEIND", "SUVENPHAR",
    "TANLA", "TATACHEM", "TATACOMM", "TATAINVEST", "TATATECH",
    "TEAMLEASE", "TEJASNET", "TEXRAIL", "THERMAX", "TIINDIA",
    "TIMKEN", "TTML", "UCOBANK", "UJJIVANSFB", "UNIONBANK",
    "USHAMART", "UTIAMC", "VAIBHAVGBL", "VARROC", "VBL",
    "VIJAYABANK", "VSTIND", "WELCORP", "WELSPUNLIV", "WHIRLPOOL",
    "WOCKPHARMA", "XCHANGING", "ZEEL", "ZENTEC", "ZOMATO",
]

# ─────────────────────────────────────────────────────────────────────────────
# NIFTY SMALLCAP 250  (ranks 251–500)
# ─────────────────────────────────────────────────────────────────────────────
NIFTY_SMALLCAP250_STOCKS = [
    "AARTIDRUGS", "AARTIIND", "AAVAS", "ABSL", "ACCELYA",
    "ACKRUTI", "ACL", "ACMESOLAR", "ADANIGAS", "ADSL",
    "AFFLE", "AGROPHOS", "AHIMSA", "AHLUCONT", "AJMERA",
    "AJOONI", "AKZOINDIA", "ALEMBICLTD", "ALKYLAMINE", "ALLCARGO",
    "ALLETEC", "ALPHAGEO", "AMBIKCO", "AMJUMBO", "AMPL",
    "ANANTRAJ", "ANGELONE", "ANURAS", "APCOTEXIND", "APOLLOPIPE",
    "ARMANFIN", "ARTNIRMAN", "ARVIND", "ASAHIINDIA", "ASHIANA",
    "ASHOKLEY", "ASKAUTOLTD", "ASMS", "ATGL", "ATOMBER",
    "AVANTIFEED", "AVNL", "AXISCADES", "AZAD", "BAFNA",
    "BAJAJCON", "BAJAJHCARE", "BAJFINANCE", "BALAJI", "BALKRISHNA",
    "BALRAMCHIN", "BALU", "BALUFORGE", "BANARISUG", "BASF",
    "BBTCL", "BCG", "BEML", "BFUTILITIE", "BGRENERGY",
    "BIGBLOC", "BIKAJI", "BIRLAMONEY", "BJTELECOM", "BLISSGVS",
    "BLKASHYAP", "BLS", "BMETALS", "BOHRAIND", "BPCL",
    "BRLF", "BRNL", "BROOKS", "BSE", "BSOFT",
    "BUTTERFLY", "CALCOM", "CAMPUS", "CAPACITE", "CAREERP",
    "CARERATING", "CARTRADE", "CCL", "CEATLTD", "CENTRUM",
    "CENTURYPLY", "CENTURYTEX", "CERA", "CGCL", "CHALET",
    "CHEMFAB", "CHEMPLASTS", "CIGNITI", "CINEVISTA", "CLEAN",
    "CLNINDIA", "COALINDIA", "COCHINSHIP", "COMPUSOFT", "CONFIPET",
    "CONTROLPR", "COSMOFILM", "CRAFTSMAN", "CREDITACC", "CROWN",
    "CSBBANK", "CUPID", "CYIENT", "DAAWAT", "DADHA",
    "DCAL", "DECCANCE", "DELHI", "DELTACORP", "DEVYANI",
    "DFMFOODS", "DHANI", "DHANUKA", "DHARMAJ", "DHUNINV",
    "DIGISPICE", "DLINKINDIA", "DOLAT", "DOLLAR", "DREDGECORP",
    "DWARKESH", "DYNPRO", "E2E", "EASEMYTRIP", "ECLERX",
    "EDELWEISS", "EIMCOELECO", "ELECTCAST", "ELGIEQUIP", "ELIXIR",
    "EMKAY", "EMMBI", "EPIGRAL", "ERIS", "ESABINDIA",
    "ESAFSFB", "ETHOSLTD", "EXCEL", "EXLSERVICE", "FAIRCHEMOR",
    "FAZE3Q", "FILATEX", "FINOLEXPIP", "FIVESTAR", "FLEXITUFF",
    "FLFL", "FMGOETZE", "FOODSIN", "FOSELAIND", "FUSION",
    "GANDHAR", "GANESHHOUC", "GARFIBRES", "GATEWAY", "GICRE",
    "GILDANLGE", "GMBREW", "GOCLCORP", "GODREJAGRO", "GOKEX",
    "GPPL", "GRANULES", "GRAVITA", "GREAVESCOT", "GREENPOWER",
    "GTLINFRA", "GTPL", "GUJARATGAS", "GULFPETRO", "GULFOILLUB",
    "GUSTRAMED", "HAPPYFORGE", "HARDWYN", "HARIOMTWR", "HBLPOWER",
    "HDFCAMC", "HEMIPROP", "HEG", "HERITGFOOD", "HFCL",
    "HIKAL", "HIMATSEIDE", "HINDCOPPER", "HINDZINC", "HONEYWELAUT",
    "HONASA", "HPAL", "HSCL", "IBREALEST", "ICRA",
    "IDBI", "IDEAFORGE", "IDFC", "IEX", "IGPL",
    "IIFLSEC", "IMAGICAA", "IMFA", "INDIAMART", "INDIAONLINE",
    "INDIASHLTR", "INDNIPPON", "INDO", "INDOBORAX", "INDORAMA",
    "INDOTHAI", "INDOWIND", "INFOLLION", "INFY", "INGERRAND",
    "INOXGREEN", "INOXWIND", "INSECTICID", "INVENTURE", "IPL",
    "IRCON", "IRB", "ISEC", "ITDC", "IXIGO",
    "JAYAGROGN", "JAYNECOIND", "JBMA", "JCHAC", "JKIL",
    "JMA", "JMFINANCIL", "JNKIND", "JPASSOCIAT", "JYOTHYLAB",
    "KANPUR", "KARDA", "KARURVYSYA", "KESORAMIND", "KEYFINSERV",
    "KHADIM", "KHAITANLTD", "KILITCH", "KIRIINDUS", "KIRLOSENG",
    "KIRLPNU", "KIRLSBROS", "KOPRAN", "KOTHARIPRO", "KPELSG",
    "LAXMIMACH", "LCC", "LGBBROSLTD", "LINC", "LLOYDSENGG",
    "LODHA", "LORDSCHLO", "MAHASTEEL", "MAHINDLIFE", "MAJESCO",
    "MALLCOM", "MANINFRA", "MARATHON", "MASFIN", "MASTEK",
    "MATRIMONY", "MAWANASUG", "MAXESTATES", "MAYURUNIQ", "MEDICAMEN",
    "MEGH", "MHRIL", "MIRZAINT", "MMFL", "MOLDTKPAC",
    "MONGSPI", "MONTECARLO", "MOSCHIP", "MOTISONS", "MPHASIS",
    "MPS", "MRPL", "MUFIN", "MUKKA", "NACLIND",
    "NAGAFERT", "NAHARINDUS", "NAUKRI", "NAVNETEDUL", "NBCC",
    "NDTV", "NESCO", "NETFN", "NEWGEN", "NEXTMEDIA",
    "NFL", "NIITLTD", "NIITTECH", "NILKAMAL", "NIPPOBATRY",
    "NITIRAJ", "NLC", "NSLNISP", "NURECA", "NUVAMA",
]

# ─────────────────────────────────────────────────────────────────────────────
# NIFTY 500 = 50 + NEXT50 + MIDCAP150 + SMALLCAP250  (de-duplicated)
# ─────────────────────────────────────────────────────────────────────────────
def _dedup(lst):
    seen = set()
    out = []
    for x in lst:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

NIFTY500_STOCKS = _dedup(
    NIFTY50_STOCKS +
    NIFTY_NEXT50_STOCKS +
    NIFTY_MIDCAP150_STOCKS +
    NIFTY_SMALLCAP250_STOCKS
)

NIFTY_MIDCAP250_STOCKS = _dedup(NIFTY_NEXT50_STOCKS + NIFTY_MIDCAP150_STOCKS)

# ─────────────────────────────────────────────────────────────────────────────
# UNIVERSE REGISTRY  — used by the sidebar dropdown
# ─────────────────────────────────────────────────────────────────────────────
STOCK_UNIVERSES = {
    "Nifty 50":          NIFTY50_STOCKS,
    "Nifty Next 50":     NIFTY_NEXT50_STOCKS,
    "Nifty Midcap 150":  NIFTY_MIDCAP150_STOCKS,
    "Nifty Smallcap 250": NIFTY_SMALLCAP250_STOCKS,
    "Nifty Midcap 250":  NIFTY_MIDCAP250_STOCKS,
    "Nifty 500":         NIFTY500_STOCKS,
}

# ─────────────────────────────────────────────────────────────────────────────
# SECTOR STOCKS  (expanded to cover mid/small cap)
# ─────────────────────────────────────────────────────────────────────────────
SECTOR_STOCKS = {
    "Banking": [
        "HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK",
        "INDUSINDBK", "BANDHANBNK", "FEDERALBNK", "IDFCFIRSTB", "AUBANK",
        "KARURVYSYA", "CSBBANK", "IDBI", "UNIONBANK", "CANBK", "BANKBARODA",
    ],
    "IT": [
        "TCS", "INFY", "HCLTECH", "WIPRO", "TECHM", "LTIM", "MPHASIS",
        "PERSISTENT", "COFORGE", "KPITTECH", "HAPPSTMNDS", "CYIENT",
        "ECLERX", "NIITTECH", "MASTEK", "NEWGEN", "TANLA",
    ],
    "Pharma": [
        "SUNPHARMA", "DRREDDY", "CIPLA", "DIVISLAB", "APOLLOHOSP",
        "BIOCON", "AUROPHARMA", "TORNTPHARM", "ALKEM", "LUPIN",
        "GLENMARK", "IPCALAB", "NATCOPHARM", "LAURUSLABS", "GRANULES",
        "AJANTPHARM", "ERIS", "WOCKPHARMA", "JBCHEPHARM",
    ],
    "FMCG": [
        "HINDUNILVR", "ITC", "NESTLEIND", "BRITANNIA", "TATACONSUM",
        "DABUR", "GODREJCP", "MARICO", "COLPAL", "EMAMILTD",
        "RADICO", "BIKAJI", "DEVYANI", "VBL", "JUBLFOOD",
        "VSTIND", "MCDOWELL-N", "AVANTIFEED",
    ],
    "Energy": [
        "RELIANCE", "ONGC", "BPCL", "IOC", "NTPC", "POWERGRID",
        "ADANIGREEN", "TATAPOWER", "GAIL", "OIL", "MRPL",
        "NHPC", "INOXWIND", "ADANIPOWER", "JPPOWER",
    ],
    "Auto": [
        "MARUTI", "TATAMOTORS", "M&M", "HEROMOTOCO", "BAJAJ-AUTO",
        "EICHERMOT", "ASHOKLEY", "MOTHERSON", "BOSCHLTD", "BHARATFORG",
        "APOLLOTYRE", "CEATLTD", "MRF", "ESCORTS", "SUPRAJIT",
        "SONACOMS", "TIINDIA", "CRAFTSMAN",
    ],
    "Metals": [
        "TATASTEEL", "JSWSTEEL", "HINDALCO", "COALINDIA", "VEDL",
        "SAIL", "NMDC", "MOIL", "HINDCOPPER", "HINDZINC",
        "JINDALSTEL", "WELCORP", "SHYAMMETL", "APLAPOLLO", "GRAVITA",
    ],
    "Realty": [
        "DLF", "GODREJPROP", "OBEROIRLTY", "PRESTIGE", "LODHA",
        "BRIGADE", "SOBHA", "PHOENIXLTD", "MAHINDLIFE", "ANANTRAJ",
        "AJMERA", "IBREALEST", "MAXESTATES", "MONTECARLO", "NESCO",
    ],
    "Capital Goods": [
        "LT", "HAL", "BHEL", "SIEMENS", "ABB", "HAVELLS",
        "POLYCAB", "THERMAX", "ENGINERSIN", "KALPATPOWR",
        "GRINDWELL", "ELGIEQUIP", "KIRLOSENG", "CUMMINSIND",
    ],
    "Finance (NBFC)": [
        "BAJFINANCE", "BAJAJFINSV", "CHOLAFIN", "MUTHOOTFIN", "MANAPPURAM",
        "SHRIRAMFIN", "LICHSGFIN", "PNBHOUSING", "CANFINHOME", "IIFL",
        "CREDITACC", "ARMANFIN", "FIVESTAR", "MASFIN", "FUSION",
    ],
    "Telecom": [
        "BHARTIARTL", "INDUSTOWER", "TTML", "TEJASNET",
        "RAILTEL", "GTPL", "HFCL", "GTLINFRA",
    ],
    "Chemicals": [
        "PIDILITIND", "DEEPAKNTR", "NAVINFLUOR", "AAVAS", "SRF",
        "ATUL", "ALKYLAMINE", "NOCIL", "FLUOROCHEM", "PCBL",
        "DEEPAKFERT", "CHAMBLFERT", "GNFC", "AARTIDRUGS", "AARTIIND",
    ],
}

# ─────────────────────────────────────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS ohlcv_cache (
            symbol TEXT, interval TEXT, timestamp TEXT,
            open REAL, high REAL, low REAL, close REAL, volume REAL,
            PRIMARY KEY (symbol, interval, timestamp)
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS signals_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT, signal TEXT, confidence REAL, reasons TEXT, timestamp TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS market_metadata (
            key TEXT PRIMARY KEY, value TEXT, updated_at TEXT
        )
    """)
    conn.commit()
    conn.close()


def _symbol_to_yf(symbol: str) -> str:
    return symbol.replace("&", "") + NSE_SUFFIX


# ─────────────────────────────────────────────────────────────────────────────
# DATA FETCHING
# ─────────────────────────────────────────────────────────────────────────────
def fetch_daily_data(symbol: str, period: str = "1y") -> Optional[pd.DataFrame]:
    yf_symbol = _symbol_to_yf(symbol)
    try:
        ticker = yf.Ticker(yf_symbol)
        df = ticker.history(period=period, interval="1d")
        if df.empty:
            return _load_cached_ohlcv(symbol, "1d")
        df.index = pd.to_datetime(df.index)
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.columns = ["open", "high", "low", "close", "volume"]
        df["symbol"] = symbol
        _cache_ohlcv(df, symbol, "1d")
        return df
    except Exception as e:
        logger.warning(f"yfinance daily fetch failed for {symbol}: {e}")
        return _load_cached_ohlcv(symbol, "1d")


def fetch_intraday_data(symbol: str, interval: str = "5m") -> Optional[pd.DataFrame]:
    yf_symbol = _symbol_to_yf(symbol)
    try:
        ticker = yf.Ticker(yf_symbol)
        df = ticker.history(period="5d", interval=interval)
        if df.empty:
            return _load_cached_ohlcv(symbol, interval)
        df.index = pd.to_datetime(df.index)
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.columns = ["open", "high", "low", "close", "volume"]
        df["symbol"] = symbol
        _cache_ohlcv(df, symbol, interval)
        return df
    except Exception as e:
        logger.warning(f"Intraday fetch failed for {symbol}: {e}")
        return _load_cached_ohlcv(symbol, interval)


def _cache_ohlcv(df: pd.DataFrame, symbol: str, interval: str):
    conn = sqlite3.connect(DB_PATH)
    rows = [
        (symbol, interval, str(ts),
         row["open"], row["high"], row["low"], row["close"], row["volume"])
        for ts, row in df.iterrows()
    ]
    conn.executemany("""
        INSERT OR REPLACE INTO ohlcv_cache
        (symbol, interval, timestamp, open, high, low, close, volume)
        VALUES (?,?,?,?,?,?,?,?)
    """, rows)
    conn.commit()
    conn.close()


def _load_cached_ohlcv(symbol: str, interval: str) -> Optional[pd.DataFrame]:
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query(
            "SELECT * FROM ohlcv_cache WHERE symbol=? AND interval=? ORDER BY timestamp",
            conn, params=(symbol, interval)
        )
        conn.close()
        if df.empty:
            return None
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.set_index("timestamp")
        return df
    except:
        return None


def get_quote(symbol: str) -> Dict:
    yf_symbol = _symbol_to_yf(symbol)
    try:
        ticker = yf.Ticker(yf_symbol)
        info = ticker.fast_info
        hist = ticker.history(period="2d", interval="1d")
        if len(hist) >= 2:
            prev_close = hist["Close"].iloc[-2]
            curr_close = hist["Close"].iloc[-1]
            change = curr_close - prev_close
            change_pct = (change / prev_close) * 100
        else:
            curr_close = getattr(info, "last_price", 0)
            change = 0
            change_pct = 0
        return {
            "symbol": symbol,
            "price": round(float(curr_close), 2),
            "change": round(float(change), 2),
            "change_pct": round(float(change_pct), 2),
            "volume": int(getattr(info, "three_month_average_volume", 0)),
            "market_cap": getattr(info, "market_cap", 0),
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        }
    except Exception as e:
        logger.warning(f"Quote fetch failed for {symbol}: {e}")
        return {"symbol": symbol, "price": 0, "change": 0, "change_pct": 0,
                "volume": 0, "market_cap": 0}


def get_index_data() -> Dict:
    indices = {
        "NIFTY 50":    "^NSEI",
        "BANK NIFTY":  "^NSEBANK",
        "NIFTY IT":    "^CNXIT",
        "NIFTY PHARMA":"^CNXPHARMA",
        "SENSEX":      "^BSESN",
    }
    result = {}
    for name, ticker_sym in indices.items():
        try:
            t = yf.Ticker(ticker_sym)
            hist = t.history(period="2d", interval="1d")
            if len(hist) >= 2:
                prev = hist["Close"].iloc[-2]
                curr = hist["Close"].iloc[-1]
                chg = curr - prev
                chg_pct = (chg / prev) * 100
            else:
                curr, chg, chg_pct = 0, 0, 0
            result[name] = {
                "value": round(float(curr), 2),
                "change": round(float(chg), 2),
                "change_pct": round(float(chg_pct), 2),
            }
        except:
            result[name] = {"value": 0, "change": 0, "change_pct": 0}
    return result


def fetch_bulk_quotes(symbols: List[str]) -> pd.DataFrame:
    records = []
    for sym in symbols:
        try:
            yf_sym = _symbol_to_yf(sym)
            t = yf.Ticker(yf_sym)
            hist = t.history(period="6d", interval="1d")
            if len(hist) >= 2:
                prev = hist["Close"].iloc[-2]
                curr = hist["Close"].iloc[-1]
                vol = hist["Volume"].iloc[-1]
                avg_vol = hist["Volume"].mean()
                chg_pct = ((curr - prev) / prev) * 100
                vol_spike = vol / avg_vol if avg_vol > 0 else 1
                records.append({
                    "symbol": sym,
                    "price": round(float(curr), 2),
                    "change_pct": round(float(chg_pct), 2),
                    "volume": int(vol),
                    "vol_spike": round(float(vol_spike), 2),
                })
        except:
            pass
        time.sleep(0.05)
    return pd.DataFrame(records) if records else pd.DataFrame()


# Initialize DB on import
init_db()
