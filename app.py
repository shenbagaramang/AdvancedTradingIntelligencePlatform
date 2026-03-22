"""
app.py - Level 3 Advanced Trading Intelligence Platform
NSE/BSE Market Scanner for Indian Markets
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

# Module imports
from live_data import (
    fetch_daily_data, fetch_intraday_data, get_index_data,
    fetch_bulk_quotes, get_quote, init_db,
    NIFTY50_STOCKS, NIFTY_NEXT50_STOCKS, NIFTY_MIDCAP150_STOCKS,
    NIFTY_SMALLCAP250_STOCKS, NIFTY_MIDCAP250_STOCKS, NIFTY500_STOCKS,
    STOCK_UNIVERSES, SECTOR_STOCKS,
)
from options_analysis import get_full_options_analysis
from fii_dii import get_fii_dii_summary
from sector_rotation import (
    fetch_all_sector_data, detect_sector_rotation,
    get_top_stocks_in_sector, get_sector_heatmap_data, SECTOR_COLORS
)
from signals import (
    compute_all_indicators, generate_signal,
    run_backtest, batch_scan_stocks
)

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="TradeSense AI — NSE/BSE Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS — Dark Hedge Fund Aesthetic
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --bg-primary: #0A0D14;
    --bg-card: #111520;
    --bg-card2: #161B27;
    --accent-green: #00D4AA;
    --accent-red: #FF4757;
    --accent-gold: #FFD700;
    --accent-blue: #4A9EFF;
    --accent-purple: #A78BFA;
    --text-primary: #E8EAF0;
    --text-muted: #6B7280;
    --border: rgba(255,255,255,0.07);
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg-primary);
    color: var(--text-primary);
}

/* Main header */
.platform-header {
    background: linear-gradient(135deg, #0A0D14 0%, #111520 50%, #0D1117 100%);
    border-bottom: 1px solid var(--border);
    padding: 1.2rem 2rem;
    margin: -1rem -1rem 1.5rem -1rem;
    display: flex;
    align-items: center;
    gap: 1rem;
}

.platform-title {
    font-family: 'Space Mono', monospace;
    font-size: 1.4rem;
    font-weight: 700;
    color: var(--accent-green);
    letter-spacing: 0.05em;
}

.platform-subtitle {
    font-size: 0.75rem;
    color: var(--text-muted);
    letter-spacing: 0.1em;
    text-transform: uppercase;
}

.live-badge {
    background: rgba(0, 212, 170, 0.15);
    border: 1px solid var(--accent-green);
    color: var(--accent-green);
    padding: 0.2rem 0.6rem;
    border-radius: 4px;
    font-size: 0.65rem;
    font-family: 'Space Mono', monospace;
    letter-spacing: 0.1em;
    animation: pulse 2s infinite;
}

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.6; }
}

/* Index cards */
.index-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem 1.2rem;
    position: relative;
    overflow: hidden;
}

.index-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
}

.index-card.bullish::before { background: var(--accent-green); }
.index-card.bearish::before { background: var(--accent-red); }

.index-name {
    font-size: 0.65rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: var(--text-muted);
    font-family: 'Space Mono', monospace;
}

.index-value {
    font-family: 'Space Mono', monospace;
    font-size: 1.4rem;
    font-weight: 700;
    margin: 0.2rem 0;
}

.index-change-pos { color: var(--accent-green); }
.index-change-neg { color: var(--accent-red); }

/* Signal badges */
.signal-badge {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 4px;
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.08em;
}

.signal-strong-buy { background: rgba(0,200,83,0.2); color: #00C853; border: 1px solid #00C853; }
.signal-buy { background: rgba(105,240,174,0.15); color: #69F0AE; border: 1px solid #69F0AE; }
.signal-hold { background: rgba(255,215,64,0.15); color: #FFD740; border: 1px solid #FFD740; }
.signal-sell { background: rgba(255,109,0,0.15); color: #FF6D00; border: 1px solid #FF6D00; }
.signal-strong-sell { background: rgba(213,0,0,0.2); color: #FF1744; border: 1px solid #FF1744; }

/* Metric cards */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1.2rem;
    text-align: center;
}

.metric-label {
    font-size: 0.65rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-muted);
    margin-bottom: 0.4rem;
}

.metric-value {
    font-family: 'Space Mono', monospace;
    font-size: 1.6rem;
    font-weight: 700;
}

/* Section headers */
.section-header {
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    color: var(--text-muted);
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.5rem;
    margin-bottom: 1rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #080B10 !important;
    border-right: 1px solid var(--border) !important;
}

/* Streamlit overrides */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-card) !important;
    border-radius: 8px;
    padding: 4px;
    gap: 4px;
}

.stTabs [data-baseweb="tab"] {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.7rem !important;
    letter-spacing: 0.08em !important;
    color: var(--text-muted) !important;
    border-radius: 6px !important;
}

.stTabs [aria-selected="true"] {
    background: rgba(0, 212, 170, 0.15) !important;
    color: var(--accent-green) !important;
}

/* Tables */
.stDataFrame { border: 1px solid var(--border) !important; border-radius: 8px; }

/* Alert boxes */
.alert-bullish {
    background: rgba(0,212,170,0.08);
    border: 1px solid rgba(0,212,170,0.3);
    border-left: 3px solid var(--accent-green);
    border-radius: 6px;
    padding: 0.8rem 1rem;
    margin: 0.5rem 0;
}

.alert-bearish {
    background: rgba(255,71,87,0.08);
    border: 1px solid rgba(255,71,87,0.3);
    border-left: 3px solid var(--accent-red);
    border-radius: 6px;
    padding: 0.8rem 1rem;
    margin: 0.5rem 0;
}

.alert-neutral {
    background: rgba(255,215,0,0.08);
    border: 1px solid rgba(255,215,0,0.3);
    border-left: 3px solid var(--accent-gold);
    border-radius: 6px;
    padding: 0.8rem 1rem;
    margin: 0.5rem 0;
}

/* Hide Streamlit branding */
#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
if "last_refresh" not in st.session_state:
    st.session_state.last_refresh = datetime.now()
if "scan_results" not in st.session_state:
    st.session_state.scan_results = pd.DataFrame()
if "alerts" not in st.session_state:
    st.session_state.alerts = []

init_db()

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="platform-header">
    <div>
        <div class="platform-title">⬡ TRADESENSE AI</div>
        <div class="platform-subtitle">NSE/BSE Advanced Trading Intelligence Platform — Level 3</div>
    </div>
    <div style="margin-left:auto; display:flex; align-items:center; gap:1rem;">
        <div class="live-badge">● LIVE</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Control Panel")

    mode = st.radio("Trading Mode", ["Swing (Daily)", "Intraday (5m/15m)"], index=0)
    interval = "1d" if "Swing" in mode else st.selectbox("Candle Interval", ["5m", "15m"], index=0)

    st.divider()

    sector_filter = st.multiselect(
        "Sector Filter",
        options=list(SECTOR_STOCKS.keys()) + ["All"],
        default=["All"]
    )

    signal_filter = st.multiselect(
        "Signal Filter",
        ["STRONG BUY", "BUY", "HOLD", "SELL", "STRONG SELL"],
        default=["STRONG BUY", "BUY"]
    )

    min_confidence = st.slider("Min Confidence Score", 0, 100, 60)

    st.divider()

    UNIVERSE_LABELS = list(STOCK_UNIVERSES.keys()) + ["Custom"]
    stock_list_choice = st.selectbox("Stock Universe", UNIVERSE_LABELS, index=0)

    if stock_list_choice == "Custom":
        custom_stocks = st.text_area("Enter symbols (comma-separated)", "RELIANCE,TCS,INFY")
        watch_list = [s.strip().upper() for s in custom_stocks.split(",") if s.strip()]
    else:
        watch_list = STOCK_UNIVERSES[stock_list_choice]

    universe_size = len(watch_list)
    st.caption(f"Universe: **{universe_size:,}** stocks")

    # Cap advice per universe
    if universe_size <= 50:
        default_scan = min(50, universe_size)
        max_scan = universe_size
    elif universe_size <= 100:
        default_scan = 50
        max_scan = universe_size
    elif universe_size <= 250:
        default_scan = 75
        max_scan = min(200, universe_size)
    else:
        default_scan = 100
        max_scan = min(300, universe_size)

    auto_refresh = st.toggle("Auto-Refresh (5 min)", value=False)
    if st.button("🔄 Refresh Now", use_container_width=True):
        st.session_state.last_refresh = datetime.now()
        st.cache_data.clear()
        st.rerun()

    st.caption(f"Last refresh: {st.session_state.last_refresh.strftime('%H:%M:%S')}")
    st.caption("Data: NSE + yfinance | DB: SQLite")

# ─────────────────────────────────────────────
# INDEX DASHBOARD (TOP)
# ─────────────────────────────────────────────
@st.cache_data(ttl=300)
def cached_index_data():
    return get_index_data()

index_data = cached_index_data()

cols = st.columns(5)
index_items = list(index_data.items())
for i, col in enumerate(cols):
    if i < len(index_items):
        name, data = index_items[i]
        chg = data["change_pct"]
        cls = "bullish" if chg >= 0 else "bearish"
        sign = "+" if chg >= 0 else ""
        chg_class = "index-change-pos" if chg >= 0 else "index-change-neg"
        with col:
            st.markdown(f"""
            <div class="index-card {cls}">
                <div class="index-name">{name}</div>
                <div class="index-value">{data['value']:,.0f}</div>
                <div class="{chg_class}" style="font-family:'Space Mono';font-size:0.85rem;">
                    {sign}{data['change']:,.0f} ({sign}{chg:.2f}%)
                </div>
            </div>
            """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# MAIN TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📡 Scanner",
    "📈 Live Market",
    "🔗 Options Chain",
    "🔄 Sector Rotation",
    "💼 Portfolio / Alerts",
    "🧪 Backtest"
])

# ════════════════════════════════════════════
# TAB 1: SCANNER
# ════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">Advanced Signal Scanner</div>', unsafe_allow_html=True)

    # Universe info banner
    _cap_labels = {
        "Nifty 50": "Large Cap", "Nifty Next 50": "Large Cap",
        "Nifty Midcap 150": "Mid Cap", "Nifty Smallcap 250": "Small Cap",
        "Nifty Midcap 250": "Mid Cap", "Nifty 500": "Large + Mid + Small Cap",
        "Custom": "Custom",
    }
    _cap = _cap_labels.get(stock_list_choice, "")
    st.markdown(f"""
    <div style="display:flex;gap:1rem;margin-bottom:0.8rem;flex-wrap:wrap;">
        <div style="background:rgba(74,158,255,0.1);border:1px solid rgba(74,158,255,0.3);
             border-radius:6px;padding:0.4rem 0.9rem;font-size:0.75rem;font-family:'Space Mono',monospace;">
            📦 Universe: <strong>{stock_list_choice}</strong>
        </div>
        <div style="background:rgba(0,212,170,0.1);border:1px solid rgba(0,212,170,0.3);
             border-radius:6px;padding:0.4rem 0.9rem;font-size:0.75rem;font-family:'Space Mono',monospace;">
            📊 {universe_size:,} stocks &nbsp;|&nbsp; {_cap}
        </div>
        <div style="background:rgba(167,139,250,0.1);border:1px solid rgba(167,139,250,0.3);
             border-radius:6px;padding:0.4rem 0.9rem;font-size:0.75rem;font-family:'Space Mono',monospace;">
            🏷️ 12 Sectors tracked
        </div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns([3, 1])
    with c1:
        _max_scan = max_scan if "max_scan" in dir() else len(watch_list)
        _default = default_scan if "default_scan" in dir() else min(20, _max_scan)
        scan_count = st.slider(
            "Stocks to Scan",
            min_value=5,
            max_value=_max_scan,
            value=_default,
            help="Larger scans take longer. Use sector filter to narrow scope."
        )
    with c2:
        run_scan = st.button("▶ Run Scan", use_container_width=True, type="primary")

    if run_scan or not st.session_state.scan_results.empty:
        if run_scan:
            symbols_to_scan = watch_list[:scan_count]
            if "All" not in sector_filter and sector_filter:
                sector_syms = []
                for sec in sector_filter:
                    sector_syms.extend(SECTOR_STOCKS.get(sec, []))
                symbols_to_scan = [s for s in symbols_to_scan if s in sector_syms] or symbols_to_scan

            with st.spinner(f"Scanning {len(symbols_to_scan)} stocks..."):
                # FII score
                fii_summary = get_fii_dii_summary()
                fii_conf = fii_summary["analysis"].get("confidence", 50)
                fii_score = (fii_conf - 50) * 0.2

                # Sector scores
                sector_df = fetch_all_sector_data()
                sector_scores = {}
                if not sector_df.empty and "sector" in sector_df.columns and "ret_5d" in sector_df.columns:
                    for _, row in sector_df.iterrows():
                        sector_scores[row["sector"]] = row["ret_5d"] * 2

                fetch_fn = fetch_intraday_data if "Intraday" in mode else fetch_daily_data
                results = []
                prog = st.progress(0)
                for idx, sym in enumerate(symbols_to_scan):
                    df = fetch_fn(sym)
                    sec_score = 0
                    for sec, stocks in SECTOR_STOCKS.items():
                        if sym in stocks:
                            sec_score = sector_scores.get(sec, 0)
                            break
                    sig = generate_signal(df, symbol=sym, sector_score=sec_score, fii_score=fii_score)
                    results.append(sig)
                    prog.progress((idx + 1) / len(symbols_to_scan))
                    time.sleep(0.05)
                prog.empty()

                scan_df = pd.DataFrame([{
                    "Symbol":     r.get("symbol", ""),
                    "Signal":     r.get("signal", "—"),
                    "Confidence": r.get("confidence", 0),
                    "Price":      r.get("price", 0.0),
                    "RSI":        r.get("rsi", 0.0),
                    "Vol Spike":  r.get("vol_spike", 1.0),
                    "Top Reason": r["reasons"][0] if r.get("reasons") else "—",
                } for r in results if r.get("signal") != "INSUFFICIENT DATA"])
                scan_df = scan_df.sort_values("Confidence", ascending=False).reset_index(drop=True)
                st.session_state.scan_results = scan_df

                # Add strong signal alerts
                strong_signals = [r for r in results if r["signal"] in ["STRONG BUY", "BUY"] and r["confidence"] >= min_confidence]
                for ss in strong_signals[:5]:
                    alert = {
                        "symbol": ss["symbol"],
                        "signal": ss["signal"],
                        "confidence": ss["confidence"],
                        "reason": ss["reasons"][0] if ss["reasons"] else "",
                        "time": datetime.now().strftime("%H:%M:%S")
                    }
                    if alert not in st.session_state.alerts:
                        st.session_state.alerts.insert(0, alert)
                st.session_state.alerts = st.session_state.alerts[:20]

        results_df = st.session_state.scan_results
        if not results_df.empty:
            # Filter by signal and confidence
            filtered = results_df.copy()
            if signal_filter:
                filtered = filtered[filtered["Signal"].isin(signal_filter)]
            filtered = filtered[filtered["Confidence"] >= min_confidence]

            # Summary metrics
            mc1, mc2, mc3, mc4 = st.columns(4)
            with mc1:
                sb = len(results_df[results_df["Signal"] == "STRONG BUY"])
                st.markdown(f'<div class="metric-card"><div class="metric-label">Strong Buy</div><div class="metric-value" style="color:#00C853">{sb}</div></div>', unsafe_allow_html=True)
            with mc2:
                b = len(results_df[results_df["Signal"] == "BUY"])
                st.markdown(f'<div class="metric-card"><div class="metric-label">Buy</div><div class="metric-value" style="color:#69F0AE">{b}</div></div>', unsafe_allow_html=True)
            with mc3:
                ss = len(results_df[results_df["Signal"].isin(["SELL", "STRONG SELL"])])
                st.markdown(f'<div class="metric-card"><div class="metric-label">Sell Signals</div><div class="metric-value" style="color:#FF4757">{ss}</div></div>', unsafe_allow_html=True)
            with mc4:
                avg_conf = results_df["Confidence"].mean()
                st.markdown(f'<div class="metric-card"><div class="metric-label">Avg Confidence</div><div class="metric-value" style="color:#4A9EFF">{avg_conf:.0f}</div></div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Signal distribution bar chart
            sig_counts = results_df["Signal"].value_counts()
            sig_colors = {
                "STRONG BUY": "#00C853", "BUY": "#69F0AE",
                "HOLD": "#FFD740", "SELL": "#FF6D00", "STRONG SELL": "#FF1744"
            }
            fig_dist = go.Figure(go.Bar(
                x=sig_counts.index.tolist(),
                y=sig_counts.values.tolist(),
                marker_color=[sig_colors.get(s, "#888") for s in sig_counts.index],
                text=sig_counts.values,
                textposition="outside"
            ))
            fig_dist.update_layout(
                title="Signal Distribution",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E8EAF0", family="Space Mono"),
                height=250,
                margin=dict(t=40, b=20, l=20, r=20),
                showlegend=False,
                xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.05)")
            )
            st.plotly_chart(fig_dist, use_container_width=True)

            # Main results table with color coding
            st.markdown(f"**{len(filtered)} stocks match your filters**")

            def color_signal(val):
                colors = {
                    "STRONG BUY": "background-color: rgba(0,200,83,0.2); color: #00C853; font-weight: bold",
                    "BUY": "background-color: rgba(105,240,174,0.15); color: #69F0AE",
                    "HOLD": "background-color: rgba(255,215,64,0.15); color: #FFD740",
                    "SELL": "background-color: rgba(255,109,0,0.15); color: #FF6D00",
                    "STRONG SELL": "background-color: rgba(213,0,0,0.2); color: #FF1744; font-weight: bold"
                }
                return colors.get(val, "")

            def color_confidence(val):
                if val >= 75:
                    return "color: #00C853; font-weight: bold"
                elif val >= 60:
                    return "color: #69F0AE"
                elif val >= 45:
                    return "color: #FFD740"
                else:
                    return "color: #FF4757"

            styled = filtered.style\
                .applymap(color_signal, subset=["Signal"])\
                .applymap(color_confidence, subset=["Confidence"])\
                .format({"Price": "₹{:.2f}", "Confidence": "{:.0f}", "RSI": "{:.1f}", "Vol Spike": "{:.2f}x"})

            st.dataframe(styled, use_container_width=True, height=400)

            # Heatmap
            st.markdown('<div class="section-header" style="margin-top:1.5rem">Market Heatmap</div>', unsafe_allow_html=True)
            hm_df = results_df.copy()
            hm_df["sector"] = hm_df["Symbol"].apply(lambda s: next(
                (sec for sec, stocks in SECTOR_STOCKS.items() if s in stocks), "Other"
            ))
            fig_hm = px.treemap(
                hm_df,
                path=["sector", "Symbol"],
                values="Confidence",
                color="Confidence",
                color_continuous_scale=["#D50000", "#FF6D00", "#FFD740", "#69F0AE", "#00C853"],
                color_continuous_midpoint=50,
                hover_data=["Signal", "Price", "RSI"]
            )
            fig_hm.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E8EAF0"),
                height=400,
                margin=dict(t=20, b=10, l=10, r=10),
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_hm, use_container_width=True)

# ════════════════════════════════════════════
# TAB 2: LIVE MARKET
# ════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">Live Market — OHLCV Chart</div>', unsafe_allow_html=True)

    chart_sym = st.selectbox("Select Stock", watch_list, index=0, key="chart_sym")

    @st.cache_data(ttl=60 if "Intraday" in mode else 300)
    def get_chart_data(sym, interval):
        if interval == "1d":
            return fetch_daily_data(sym, period="6mo")
        return fetch_intraday_data(sym, interval=interval)

    chart_df = get_chart_data(chart_sym, interval)

    if chart_df is not None and not chart_df.empty:
        chart_df_ind = compute_all_indicators(chart_df)

        # Candlestick + Volume + RSI
        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            row_heights=[0.6, 0.2, 0.2],
            vertical_spacing=0.02,
            subplot_titles=("", "Volume", "RSI")
        )

        # Candlestick
        fig.add_trace(go.Candlestick(
            x=chart_df_ind.index,
            open=chart_df_ind["open"],
            high=chart_df_ind["high"],
            low=chart_df_ind["low"],
            close=chart_df_ind["close"],
            name="OHLC",
            increasing_line_color="#00D4AA",
            decreasing_line_color="#FF4757"
        ), row=1, col=1)

        # EMAs
        for ema, color in [("ema20", "#4A9EFF"), ("ema50", "#FFD700"), ("ema200", "#A78BFA")]:
            if ema in chart_df_ind.columns:
                fig.add_trace(go.Scatter(
                    x=chart_df_ind.index, y=chart_df_ind[ema],
                    name=ema.upper(), line=dict(color=color, width=1.2, dash="dot"),
                    opacity=0.8
                ), row=1, col=1)

        # BB
        if "bb_upper" in chart_df_ind.columns:
            fig.add_trace(go.Scatter(
                x=chart_df_ind.index, y=chart_df_ind["bb_upper"],
                line=dict(color="rgba(167,139,250,0.4)", width=1), name="BB Upper", showlegend=False
            ), row=1, col=1)
            fig.add_trace(go.Scatter(
                x=chart_df_ind.index, y=chart_df_ind["bb_lower"],
                line=dict(color="rgba(167,139,250,0.4)", width=1), name="BB Lower",
                fill="tonexty", fillcolor="rgba(167,139,250,0.05)", showlegend=False
            ), row=1, col=1)

        # Volume
        colors_vol = ["#00D4AA" if c >= o else "#FF4757"
                      for c, o in zip(chart_df_ind["close"], chart_df_ind["open"])]
        fig.add_trace(go.Bar(
            x=chart_df_ind.index, y=chart_df_ind["volume"],
            marker_color=colors_vol, name="Volume", opacity=0.7
        ), row=2, col=1)

        # RSI
        if "rsi" in chart_df_ind.columns:
            fig.add_trace(go.Scatter(
                x=chart_df_ind.index, y=chart_df_ind["rsi"],
                line=dict(color="#4A9EFF", width=1.5), name="RSI"
            ), row=3, col=1)
            fig.add_hline(y=70, line_dash="dash", line_color="rgba(255,71,87,0.5)", row=3, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="rgba(0,212,170,0.5)", row=3, col=1)

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#0D1117",
            font=dict(color="#E8EAF0", family="DM Sans"),
            height=600,
            margin=dict(t=20, b=20, l=20, r=20),
            legend=dict(bgcolor="rgba(0,0,0,0.3)", font=dict(size=10)),
            xaxis_rangeslider_visible=False
        )
        for i in [1, 2, 3]:
            fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)", row=i, col=1)
            fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)", row=i, col=1)

        st.plotly_chart(fig, use_container_width=True)

        # Quick signal for selected stock
        sig = generate_signal(chart_df, symbol=chart_sym)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Signal", sig.get("signal", "—"))
        with c2:
            st.metric("Confidence", f"{sig.get('confidence', 0)}")
        with c3:
            rsi_val = sig.get("rsi", 0)
            st.metric("RSI", f"{float(rsi_val):.1f}" if rsi_val else "—")
        with c4:
            vs_val = sig.get("vol_spike", 1.0)
            st.metric("Vol Spike", f"{float(vs_val):.2f}x" if vs_val else "—")
    else:
        st.warning(f"Could not load data for {chart_sym}. Try another symbol.")

# ════════════════════════════════════════════
# TAB 3: OPTIONS CHAIN
# ════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">Options Chain Analysis — Smart Money Tracker</div>', unsafe_allow_html=True)

    opt_sym = st.radio("Index", ["NIFTY", "BANKNIFTY"], horizontal=True)

    @st.cache_data(ttl=180)
    def get_options_data(sym):
        return get_full_options_analysis(sym)

    with st.spinner("Fetching options chain..."):
        opt_data = get_options_data(opt_sym)

    # Key metrics row
    spot = opt_data["spot"]
    pcr = opt_data["pcr"]
    max_pain = opt_data["max_pain"]
    sr = opt_data["support_resistance"]
    oi_sig = opt_data["oi_signals"]

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Spot Price</div><div class="metric-value" style="color:#4A9EFF">{spot:,.0f}</div></div>', unsafe_allow_html=True)
    with m2:
        pcr_color = "#00D4AA" if pcr["pcr_oi"] >= 1 else "#FF4757"
        st.markdown(f'<div class="metric-card"><div class="metric-label">PCR (OI)</div><div class="metric-value" style="color:{pcr_color}">{pcr["pcr_oi"]:.3f}</div></div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Max Pain</div><div class="metric-value" style="color:#FFD700">{max_pain:,.0f}</div></div>', unsafe_allow_html=True)
    with m4:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Support (Puts)</div><div class="metric-value" style="color:#00D4AA">{sr["support"]:,.0f}</div></div>', unsafe_allow_html=True)
    with m5:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Resistance (Calls)</div><div class="metric-value" style="color:#FF4757">{sr["resistance"]:,.0f}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # PCR sentiment
    sent_color = "#00D4AA" if "Bullish" in pcr["sentiment"] else "#FF4757" if "Bearish" in pcr["sentiment"] else "#FFD700"
    css_cls = "alert-bullish" if "Bullish" in pcr["sentiment"] else "alert-bearish" if "Bearish" in pcr["sentiment"] else "alert-neutral"
    st.markdown(f"""
    <div class="{css_cls}">
        <strong>{pcr['color']} PCR Sentiment: {pcr['sentiment']}</strong><br>
        <small>PCR OI: {pcr['pcr_oi']} | PCR Vol: {pcr['pcr_vol']} | Total Call OI: {pcr['total_call_oi']:,} | Total Put OI: {pcr['total_put_oi']:,}</small>
    </div>
    """, unsafe_allow_html=True)

    # OI signals
    if oi_sig["reasons"]:
        for reason in oi_sig["reasons"]:
            st.markdown(f"<small>→ {reason}</small>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    opt_df = opt_data["options_df"]
    if not opt_df.empty:
        # OI Chart
        atm_strikes = opt_df[
            (opt_df["strike"] >= spot * 0.97) &
            (opt_df["strike"] <= spot * 1.03)
        ]
        display_df = opt_df[
            (opt_df["strike"] >= spot * 0.95) &
            (opt_df["strike"] <= spot * 1.05)
        ].copy()

        fig_oi = go.Figure()
        fig_oi.add_trace(go.Bar(
            x=display_df["strike"], y=display_df["call_oi"],
            name="Call OI", marker_color="#FF4757", opacity=0.8
        ))
        fig_oi.add_trace(go.Bar(
            x=display_df["strike"], y=display_df["put_oi"],
            name="Put OI", marker_color="#00D4AA", opacity=0.8
        ))
        fig_oi.add_vline(x=spot, line_dash="dash", line_color="#FFD700",
                         annotation_text=f"Spot: {spot:,.0f}", annotation_font_color="#FFD700")
        fig_oi.add_vline(x=max_pain, line_dash="dot", line_color="#A78BFA",
                         annotation_text=f"Max Pain: {max_pain:,.0f}", annotation_font_color="#A78BFA")

        fig_oi.update_layout(
            title="Open Interest Distribution",
            barmode="overlay",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#0D1117",
            font=dict(color="#E8EAF0", family="DM Sans"),
            height=380,
            margin=dict(t=40, b=20, l=20, r=20),
            legend=dict(bgcolor="rgba(0,0,0,0.3)"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)")
        )
        st.plotly_chart(fig_oi, use_container_width=True)

        # Options Table
        st.markdown('<div class="section-header">Options Chain Table</div>', unsafe_allow_html=True)
        table_cols = ["strike", "call_oi", "call_oi_chg", "call_ltp", "put_ltp", "put_oi_chg", "put_oi"]
        table_df = display_df[table_cols].copy()
        table_df.columns = ["Strike", "Call OI", "Call OI Chg", "Call LTP", "Put LTP", "Put OI Chg", "Put OI"]

        def highlight_sr(row):
            styles = [""] * len(row)
            if row["Strike"] == sr["support"]:
                styles = ["background-color: rgba(0,212,170,0.2)"] * len(row)
            elif row["Strike"] == sr["resistance"]:
                styles = ["background-color: rgba(255,71,87,0.2)"] * len(row)
            elif abs(row["Strike"] - spot) < 50:
                styles = ["background-color: rgba(255,215,0,0.1)"] * len(row)
            return styles

        styled_opt = table_df.style.apply(highlight_sr, axis=1)\
            .format({"Call OI": "{:,.0f}", "Put OI": "{:,.0f}",
                     "Call OI Chg": "{:+,.0f}", "Put OI Chg": "{:+,.0f}",
                     "Call LTP": "{:.2f}", "Put LTP": "{:.2f}"})
        st.dataframe(styled_opt, use_container_width=True, height=350)

# ════════════════════════════════════════════
# TAB 4: SECTOR ROTATION
# ════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">Sector Rotation Scanner</div>', unsafe_allow_html=True)

    @st.cache_data(ttl=300)
    def get_sector_analysis():
        df = fetch_all_sector_data()
        rotation = detect_sector_rotation(df)
        return df, rotation

    with st.spinner("Analyzing sector rotation..."):
        sec_df, rotation = get_sector_analysis()

    # Rotation headline
    st.markdown(f"""
    <div class="alert-bullish">
        <strong>🔄 {rotation['rotation_message']}</strong><br>
        <strong style="color:#FF4757">📉 {rotation['outflow_message']}</strong><br>
        <small>Market Phase: {rotation['cycle_phase']}</small>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Sector performance chart
    if not sec_df.empty:
        fig_sec = go.Figure()
        colors = [SECTOR_COLORS.get(s, "#888") for s in sec_df["sector"]]

        fig_sec.add_trace(go.Bar(
            name="1D Return", x=sec_df["sector"], y=sec_df["ret_1d"],
            marker_color=["#00D4AA" if v >= 0 else "#FF4757" for v in sec_df["ret_1d"]],
            opacity=0.9
        ))
        fig_sec.add_trace(go.Scatter(
            name="5D Return", x=sec_df["sector"], y=sec_df["ret_5d"],
            mode="markers+lines", line=dict(color="#4A9EFF", width=2),
            marker=dict(size=8, color="#4A9EFF")
        ))
        fig_sec.add_trace(go.Scatter(
            name="20D Return", x=sec_df["sector"], y=sec_df["ret_20d"],
            mode="markers+lines", line=dict(color="#FFD700", width=2, dash="dot"),
            marker=dict(size=6, color="#FFD700")
        ))

        fig_sec.update_layout(
            title="Sector Performance Comparison",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#0D1117",
            font=dict(color="#E8EAF0", family="DM Sans"),
            height=400,
            barmode="group",
            margin=dict(t=40, b=20, l=20, r=20),
            legend=dict(bgcolor="rgba(0,0,0,0.3)"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)", ticksuffix="%")
        )
        st.plotly_chart(fig_sec, use_container_width=True)

        # Ranked table
        if "ranked_sectors" in rotation:
            rank_df = rotation["ranked_sectors"][["sector", "ret_1d", "ret_5d", "ret_20d", "vol_ratio", "vol_adjusted_score"]].copy()
            rank_df.columns = ["Sector", "1D %", "5D %", "20D %", "Vol Ratio", "Score"]
            rank_df = rank_df.sort_values("Score", ascending=False).reset_index(drop=True)
            rank_df.index = rank_df.index + 1

            def color_pct(val):
                if val > 2: return "color: #00C853; font-weight: bold"
                elif val > 0: return "color: #69F0AE"
                elif val > -2: return "color: #FF6D00"
                else: return "color: #FF1744; font-weight: bold"

            styled_rank = rank_df.style\
                .applymap(color_pct, subset=["1D %", "5D %", "20D %"])\
                .format({"1D %": "{:.2f}%", "5D %": "{:.2f}%", "20D %": "{:.2f}%",
                         "Vol Ratio": "{:.2f}x", "Score": "{:.2f}"})
            st.dataframe(styled_rank, use_container_width=True)

    # Top stocks in leading sector
    st.markdown(f'<div class="section-header" style="margin-top:1.5rem">Top Stocks — {rotation["strongest_sector"]}</div>', unsafe_allow_html=True)
    with st.spinner(f"Loading {rotation['strongest_sector']} leaders..."):
        top_stocks = get_top_stocks_in_sector(rotation["strongest_sector"])

    if not top_stocks.empty:
        fig_top = go.Figure(go.Bar(
            x=top_stocks["symbol"], y=top_stocks["ret_5d"],
            marker_color=["#00D4AA" if v >= 0 else "#FF4757" for v in top_stocks["ret_5d"]],
            text=[f"₹{p:,.0f}" for p in top_stocks["price"]],
            textposition="outside"
        ))
        fig_top.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#0D1117",
            font=dict(color="#E8EAF0", family="DM Sans"),
            height=300,
            margin=dict(t=20, b=20, l=20, r=20),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)", ticksuffix="%"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)")
        )
        st.plotly_chart(fig_top, use_container_width=True)
        st.dataframe(top_stocks.style.format({
            "price": "₹{:.2f}", "ret_1d": "{:.2f}%",
            "ret_5d": "{:.2f}%", "vol_spike": "{:.2f}x"
        }), use_container_width=True)

# ════════════════════════════════════════════
# TAB 5: PORTFOLIO / FII TRACKER / ALERTS
# ════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-header">FII/DII Activity Tracker</div>', unsafe_allow_html=True)

    @st.cache_data(ttl=600)
    def get_fii_data():
        return get_fii_dii_summary()

    with st.spinner("Loading FII/DII data..."):
        fii_data = get_fii_data()

    analysis = fii_data["analysis"]
    fii_df = fii_data["data"]

    # FII Signal
    sig_css = "alert-bullish" if "BULLISH" in analysis["signal"] else "alert-bearish" if "BEARISH" in analysis["signal"] else "alert-neutral"
    st.markdown(f"""
    <div class="{sig_css}">
        <strong>Institutional Activity: {analysis['signal']}</strong>
        (Confidence: {analysis['confidence']}%)<br>
        {"<br>".join([f"→ {r}" for r in analysis['reasons'][:3]])}
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # FII Metrics
    f1, f2, f3, f4 = st.columns(4)
    fii_color = "#00D4AA" if analysis["fii_today"] > 0 else "#FF4757"
    dii_color = "#00D4AA" if analysis["dii_today"] > 0 else "#FF4757"
    with f1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">FII Today</div><div class="metric-value" style="color:{fii_color}">₹{analysis["fii_today"]:,.0f}Cr</div></div>', unsafe_allow_html=True)
    with f2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">DII Today</div><div class="metric-value" style="color:{dii_color}">₹{analysis["dii_today"]:,.0f}Cr</div></div>', unsafe_allow_html=True)
    with f3:
        fii5_color = "#00D4AA" if analysis["fii_net_5d"] > 0 else "#FF4757"
        st.markdown(f'<div class="metric-card"><div class="metric-label">FII Net 5D</div><div class="metric-value" style="color:{fii5_color}">₹{analysis["fii_net_5d"]:,.0f}Cr</div></div>', unsafe_allow_html=True)
    with f4:
        dii5_color = "#00D4AA" if analysis["dii_net_5d"] > 0 else "#FF4757"
        st.markdown(f'<div class="metric-card"><div class="metric-label">DII Net 5D</div><div class="metric-value" style="color:{dii5_color}">₹{analysis["dii_net_5d"]:,.0f}Cr</div></div>', unsafe_allow_html=True)

    # FII/DII Chart
    if not fii_df.empty:
        fig_fii = go.Figure()
        fig_fii.add_trace(go.Bar(
            x=fii_df["date"], y=fii_df["fii_net"],
            name="FII Net",
            marker_color=["#00D4AA" if v >= 0 else "#FF4757" for v in fii_df["fii_net"]],
            opacity=0.9
        ))
        fig_fii.add_trace(go.Bar(
            x=fii_df["date"], y=fii_df["dii_net"],
            name="DII Net",
            marker_color=["#4A9EFF" if v >= 0 else "#FF6D00" for v in fii_df["dii_net"]],
            opacity=0.7
        ))
        fig_fii.add_trace(go.Scatter(
            x=fii_df["date"],
            y=(fii_df["fii_net"] + fii_df["dii_net"]).rolling(5).mean(),
            name="Combined (5D MA)",
            line=dict(color="#FFD700", width=2),
            mode="lines"
        ))
        fig_fii.update_layout(
            title="FII/DII Net Flows (₹ Crores)",
            barmode="group",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#0D1117",
            font=dict(color="#E8EAF0", family="DM Sans"),
            height=380,
            margin=dict(t=40, b=20, l=20, r=20),
            legend=dict(bgcolor="rgba(0,0,0,0.3)"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)")
        )
        st.plotly_chart(fig_fii, use_container_width=True)

    # Smart Alerts
    st.markdown('<div class="section-header" style="margin-top:1rem">🔔 Smart Alerts</div>', unsafe_allow_html=True)
    if st.session_state.alerts:
        for alert in st.session_state.alerts[:10]:
            css = "alert-bullish" if alert["signal"] in ["STRONG BUY", "BUY"] else "alert-bearish"
            st.markdown(f"""
            <div class="{css}" style="margin-bottom:0.4rem;">
                <strong>{alert['symbol']}</strong>
                — <span style="font-family:Space Mono;font-size:0.8rem">{alert['signal']}</span>
                (Conf: {alert['confidence']}%) &nbsp;|&nbsp;
                <small>{alert['reason']}</small> &nbsp;|&nbsp;
                <small style="color:#6B7280">{alert['time']}</small>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("Run the scanner to generate alerts. Strong Buy/Sell signals will appear here.")

# ════════════════════════════════════════════
# TAB 6: BACKTEST
# ════════════════════════════════════════════
with tab6:
    st.markdown('<div class="section-header">Mini Backtest Engine</div>', unsafe_allow_html=True)

    bc1, bc2 = st.columns(2)
    with bc1:
        bt_sym = st.selectbox("Stock for Backtest", watch_list, index=0)
    with bc2:
        bt_mode = st.radio("Backtest Mode", ["swing", "intraday"], horizontal=True)

    if st.button("▶ Run Backtest", type="primary"):
        with st.spinner(f"Running {bt_mode} backtest on {bt_sym}..."):
            if bt_mode == "swing":
                bt_df = fetch_daily_data(bt_sym, period="1y")
            else:
                bt_df = fetch_intraday_data(bt_sym, interval="5m")

            if bt_df is not None and len(bt_df) >= 50:
                result = run_backtest(bt_df, mode=bt_mode)

                if "error" not in result:
                    st.markdown(f"### Backtest Results — {bt_sym} ({bt_mode.title()} Strategy)")
                    r1, r2, r3, r4 = st.columns(4)
                    with r1:
                        acc_color = "#00D4AA" if result["accuracy_pct"] >= 55 else "#FF4757"
                        st.markdown(f'<div class="metric-card"><div class="metric-label">Accuracy</div><div class="metric-value" style="color:{acc_color}">{result["accuracy_pct"]:.1f}%</div></div>', unsafe_allow_html=True)
                    with r2:
                        pf_color = "#00D4AA" if result["profit_factor"] >= 1.5 else "#FFD700" if result["profit_factor"] >= 1 else "#FF4757"
                        st.markdown(f'<div class="metric-card"><div class="metric-label">Profit Factor</div><div class="metric-value" style="color:{pf_color}">{result["profit_factor"]:.2f}</div></div>', unsafe_allow_html=True)
                    with r3:
                        dd_color = "#00D4AA" if result["max_drawdown_pct"] < 5 else "#FF4757"
                        st.markdown(f'<div class="metric-card"><div class="metric-label">Max Drawdown</div><div class="metric-value" style="color:{dd_color}">{result["max_drawdown_pct"]:.1f}%</div></div>', unsafe_allow_html=True)
                    with r4:
                        ret_color = "#00D4AA" if result["total_return_pct"] >= 0 else "#FF4757"
                        st.markdown(f'<div class="metric-card"><div class="metric-label">Total Return</div><div class="metric-value" style="color:{ret_color}">{result["total_return_pct"]:.1f}%</div></div>', unsafe_allow_html=True)

                    st.markdown("<br>", unsafe_allow_html=True)

                    detail_cols = st.columns(3)
                    with detail_cols[0]:
                        st.metric("Total Trades", result["total_trades"])
                    with detail_cols[1]:
                        st.metric("Winning Trades", result["winning_trades"])
                    with detail_cols[2]:
                        st.metric("Losing Trades", result["losing_trades"])

                    # Rating
                    rating = "⭐⭐⭐⭐⭐ Excellent" if result["accuracy_pct"] >= 65 and result["profit_factor"] >= 2 else \
                             "⭐⭐⭐⭐ Good" if result["accuracy_pct"] >= 55 and result["profit_factor"] >= 1.5 else \
                             "⭐⭐⭐ Average" if result["accuracy_pct"] >= 50 else "⭐⭐ Poor"

                    st.markdown(f"""
                    <div class="alert-neutral" style="margin-top:1rem">
                        <strong>Strategy Rating: {rating}</strong><br>
                        <small>Avg Win: {result['avg_win_pct']:.2f}% | Avg Loss: {result['avg_loss_pct']:.2f}% | Win/Loss Ratio: {result['avg_win_pct']/max(result['avg_loss_pct'],0.01):.2f}x</small>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.error(f"Backtest error: {result['error']}")
            else:
                st.error("Insufficient data for backtest. Try a different stock or mode.")

# ─────────────────────────────────────────────
# AUTO-REFRESH
# ─────────────────────────────────────────────
if auto_refresh:
    time.sleep(300)
    st.rerun()

# Footer
st.markdown("""
<div style="text-align:center; padding:2rem 0 1rem; color:#374151; font-size:0.7rem; font-family:'Space Mono',monospace;">
    TRADESENSE AI v3.0 — NSE/BSE Intelligence Platform<br>
    ⚠️ For educational purposes only. Not financial advice. Trade at your own risk.
</div>
""", unsafe_allow_html=True)
