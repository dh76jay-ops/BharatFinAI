from data.stock_data import get_data
from core.indicators import calc_indicators
from core.trust_engine import get_trust_scores
from core.signals import get_signal
from ai.prompts import BOOK_KNOWLEDGE
from ui.styles import CUSTOM_CSS
from ui.risk_tab import render_risk_tab
from ui.market_scanner_tab import render_advanced_market_scanner
from data.feedback import save_feedback, load_feedback
import streamlit as st
from textblob import TextBlob
import pandas as pd
import numpy as np
from groq import Groq
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import heapq
import os
from newsapi import NewsApiClient
import yfinance as yf
import calendar
from core.ai_comparison_engine import (
    FACTOR_WEIGHTS,
    analyze_stock,
    calculate_position_size,
    normalize_symbol,
    weighted_research_score,
)
from core.ai_comparison_timeline import (
    normalize_comparison_symbol,
    clean_history,
    calculate_price_metrics,
    divergence_evidence,
    build_timeline_figure,
    ai_evidence_payload,
)

@st.cache_data(ttl=300)
def get_stock_data(symbol, period, auto_adjust=True):
    """Cached Yahoo Finance history; auto_adjust selects adjusted/raw Close."""
    return yf.Ticker(symbol).history(period=period, auto_adjust=auto_adjust)

def section_title(text):
    st.markdown(f"""
<div style="display:flex;align-items:center;gap:8px;margin:1rem 0 0.6rem;">
<div style="width:3px;height:15px;background:#00C9A7;border-radius:2px;"></div>
<span style="font-size:0.72rem;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;color:#8B90A0;">{text}</span>
</div>
    """, unsafe_allow_html=True)

try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except:
    pass

    api_key = st.secrets.get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY")
    

st.set_page_config(
    page_title="BharatFinAI",
    page_icon="📈",
    layout="wide",

initial_sidebar_state="expanded"
)

#st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
# ============================================================
# BHARATFINAI — MINIMAL PREMIUM UI
# ============================================================

CUSTOM_CSS = """
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* ================= GLOBAL ================= */

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 80% 0%, rgba(255,255,255,0.025), transparent 30%),
        #0B0D10;
    color: #E8EAED;
}

/* Main container */
.block-container {
    max-width: 1450px;
    padding-top: 2.2rem;
    padding-bottom: 4rem;
}

/* Remove excessive Streamlit top spacing */
[data-testid="stHeader"] {
    background: transparent;
}

/* ================= SIDEBAR ================= */

section[data-testid="stSidebar"] {
    background: #0E1013;
    border-right: 1px solid #1D2025;
}

section[data-testid="stSidebar"] > div {
    padding: 1.5rem 1.15rem;
}

section[data-testid="stSidebar"] * {
    font-family: 'Inter', sans-serif;
}

.sidebar-brand {
    padding: 4px 4px 24px 4px;
}

.sidebar-brand .brand-name {
    font-size: 18px;
    font-weight: 700;
    letter-spacing: -0.4px;
    color: #F4F5F6;
}

.sidebar-brand .brand-sub {
    margin-top: 5px;
    font-size: 11px;
    color: #858A93;
    letter-spacing: 0.2px;
}

/* ================= HEADINGS ================= */

h1, h2, h3 {
    color: #F3F4F6 !important;
    letter-spacing: -0.5px;
}

h1 {
    font-weight: 700 !important;
}

h2, h3 {
    font-weight: 600 !important;
}

p {
    color: #9A9FA8;
}

/* ================= CARDS ================= */

.bf-card {
    background: #111419;
    border: 1px solid #20242A;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 14px;
}

.bf-card:hover {
    border-color: #2A2F37;
}

.bf-label {
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: #777D87;
    font-weight: 600;
}

.bf-value {
    margin-top: 7px;
    font-size: 25px;
    font-weight: 600;
    color: #F2F3F5;
}

.bf-muted {
    color: #777D87;
    font-size: 12px;
}

/* ================= METRICS ================= */

[data-testid="stMetric"] {
    background: #111419;
    border: 1px solid #20242A;
    border-radius: 12px;
    padding: 16px;
}

[data-testid="stMetricLabel"] {
    color: #7F858F !important;
    font-size: 11px !important;
}

[data-testid="stMetricValue"] {
    color: #F2F3F5 !important;
    font-size: 22px !important;
    font-weight: 600 !important;
}

[data-testid="stMetricDelta"] {
    font-size: 12px !important;
}

/* ================= BUTTONS ================= */

.stButton > button {
    border-radius: 9px;
    border: 1px solid #292E35;
    background: #15181D;
    color: #E9EBEF;
    font-weight: 500;
    min-height: 40px;
    transition: all 0.15s ease;
}

.stButton > button:hover {
    border-color: #59616D;
    background: #1A1E24;
    color: #FFFFFF;
}

.stButton > button[kind="primary"] {
    background: #E8EAED;
    color: #0B0D10;
    border: none;
}

.stButton > button[kind="primary"]:hover {
    background: #FFFFFF;
}

/* ================= INPUTS ================= */

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] > div,
.stTextArea textarea {
    background: #111419 !important;
    color: #E8EAED !important;
    border: 1px solid #252A31 !important;
    border-radius: 9px !important;
}

.stTextInput input:focus,
.stNumberInput input:focus,
.stTextArea textarea:focus {
    border-color: #555D68 !important;
    box-shadow: none !important;
}

/* ================= TABS ================= */

.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: transparent;
    border-bottom: 1px solid #20242A;
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #777D87;
    border-radius: 7px 7px 0 0;
    padding: 10px 14px;
    font-size: 12px;
}

.stTabs [data-baseweb="tab"]:hover {
    color: #D8DBDF;
}

.stTabs [aria-selected="true"] {
    color: #F2F3F5 !important;
    background: #15181D;
}

/* ================= DIVIDERS ================= */

hr {
    border-color: #20242A !important;
}

/* ================= ALERTS ================= */

div[data-testid="stAlert"] {
    border-radius: 10px;
    border: 1px solid #252A31;
    background: #111419;
}

/* ================= PROGRESS ================= */

div[data-testid="stProgressBar"] {
    background: #20242A;
    border-radius: 99px;
}

div[data-testid="stProgressBar"] > div {
    border-radius: 99px;
}

/* ================= DATAFRAME ================= */

[data-testid="stDataFrame"] {
    border: 1px solid #20242A;
    border-radius: 10px;
    overflow: hidden;
}

/* ================= EXPANDER ================= */

.streamlit-expanderHeader {
    background: #111419 !important;
    border: 1px solid #20242A !important;
    border-radius: 9px !important;
}

/* ================= CAPTION ================= */

.stCaption {
    color: #6F757E !important;
}

/* ================= CUSTOM HEADER ================= */

.bf-header {
    padding: 4px 0 24px 0;
}

.bf-header-top {
    display: flex;
    align-items: center;
    gap: 10px;
}

.bf-logo {
    width: 34px;
    height: 34px;
    border-radius: 9px;
    background: #F1F3F5;
    color: #0B0D10;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 14px;
}

.bf-title {
    font-size: 26px;
    font-weight: 700;
    letter-spacing: -0.8px;
    color: #F5F6F7;
}

.bf-subtitle {
    margin-top: 7px;
    font-size: 12px;
    color: #777D87;
}

/* ================= SECTION LABEL ================= */

.bf-section {
    display: flex;
    align-items: center;
    gap: 9px;
    margin: 22px 0 12px 0;
}

.bf-section-line {
    width: 3px;
    height: 17px;
    border-radius: 5px;
    background: #DDE1E6;
}

.bf-section-title {
    font-size: 12px;
    font-weight: 600;
    color: #C9CDD2;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}

/* ================= MOBILE ================= */

@media (max-width: 768px) {

    .block-container {
        padding: 1rem;
    }

    .bf-title {
        font-size: 22px;
    }

    [data-testid="stMetricValue"] {
        font-size: 18px !important;
    }

}

</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────
#with st.sidebar:
   # st.markdown("## 📈 BharatFinAI")
    #st.markdown("*Hindi AI Stock Analyzer*")
    #st.divider()
    #st.markdown("**Quick Stocks:**")
    #st.markdown("RELIANCE • TCS • HDFCBANK\nINFY • WIPRO • SBIN\nTATAMOTORS • ADANIENT\nMARUTI • SUNPHARMA")
    #st.divider()
    #st.markdown("**Indicators Guide:**")
with st.sidebar:

    st.markdown("""
    <div class="sidebar-brand">
        <div class="brand-name">BharatFinAI</div>
        <div class="brand-sub">
            Financial Intelligence for Indian Markets
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("")

    st.markdown(
        "<div class='bf-label'>Quick Access</div>",
        unsafe_allow_html=True
    )

    quick_stocks = [
        "RELIANCE",
        "TCS",
        "HDFCBANK",
        "INFY",
        "SBIN",
        "TATAMOTORS",
        "MARUTI",
        "SUNPHARMA"
    ]

    for stock in quick_stocks:
        if st.button(
            stock,
            key=f"quick_{stock}",
            use_container_width="stretch"
        ):
            st.session_state["watch_stock"] = stock

    st.markdown("---")

    st.markdown(
        "<div class='bf-label'>Market Signals</div>",
        unsafe_allow_html=True
    )

    st.markdown("""
    <div style="
        font-size:12px;
        line-height:2;
        color:#858A93;
        margin-top:8px;
    ">
        <b style="color:#D8DBDF;">RSI</b> &nbsp; Momentum<br>
        <b style="color:#D8DBDF;">MACD</b> &nbsp; Trend confirmation<br>
        <b style="color:#D8DBDF;">Volume</b> &nbsp; Market participation<br>
        <b style="color:#D8DBDF;">SMA</b> &nbsp; Trend structure
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.caption(
        "Educational research platform. "
        "Always verify information independently."
    )

    WATCHLIST_FILE = "data/watchlist.csv"
    st.markdown("🔴 RSI > 70 = Overbought\n💚 RSI < 30 = Oversold\n📈 MACD Bullish = Uptrend\n🔊 Vol > 1.5x = Strong")
    st.divider()
    st.caption("⚠️ Sirf educational purpose.\nInvest apni research ke baad karein.")

    WATCHLIST_FILE = "data/watchlist.csv"

if not os.path.exists(WATCHLIST_FILE):
    pd.DataFrame(columns=["Symbol"]).to_csv(WATCHLIST_FILE, index=False)

PORTFOLIO_FILE = "data/portfolio.csv"

if not os.path.exists(PORTFOLIO_FILE):
    pd.DataFrame(
        columns=["Symbol", "Quantity", "BuyPrice"]
    ).to_csv(PORTFOLIO_FILE, index=False)

# Portfolio File
PORTFOLIO_FILE = "data/portfolio.csv"

# Portfolio Section
st.sidebar.divider()

st.sidebar.subheader("💼 Portfolio")

p_symbol = st.sidebar.text_input("Portfolio Stock", key="portfolio_stock")

p_qty = st.sidebar.number_input(
    "Quantity",
    min_value=1,
    step=1
)

p_buy = st.sidebar.number_input(
    "Buy Price",
    min_value=0.0,
    step=1.0
)

st.sidebar.markdown("---")

sell_symbol = st.sidebar.text_input(
    "Sell Stock",
    key="sell_stock"
)

if st.sidebar.button("Sell Stock"):
    df_port = pd.read_csv(PORTFOLIO_FILE)

    df_port = df_port[
        df_port["Symbol"] != sell_symbol.upper()
    ]

    df_port.to_csv(PORTFOLIO_FILE, index=False)

    st.sidebar.success(
        f"{sell_symbol.upper()} Sold!"
    )

if st.sidebar.button("Add To Portfolio"):

    df_port = pd.read_csv(PORTFOLIO_FILE)

    df_port.loc[len(df_port)] = [
        p_symbol.upper(),
        p_qty,
        p_buy
    ]

    df_port.to_csv(PORTFOLIO_FILE, index=False)





    st.sidebar.success("Portfolio Updated!")
    st.sidebar.markdown("### 📊 Current Portfolio")

df_port = pd.read_csv(PORTFOLIO_FILE)

if len(df_port) > 0:
    st.sidebar.dataframe(df_port, use_container_width="stretch")
    # Portfolio Summary

    total_investment = (df_port["Quantity"] * df_port["BuyPrice"]).sum()

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📈 Portfolio Summary")

    st.sidebar.metric(
        "Total Investment",
        f"₹{total_investment:,.2f}"
    )
    current_value = 0
    portfolio_rows = []

    for _, row in df_port.iterrows():
        try:
            stock_symbol = row["Symbol"]
            qty = row["Quantity"]

            yf_symbol = stock_symbol if stock_symbol.endswith(".NS") else stock_symbol + ".NS"
            ticker = yf.Ticker(yf_symbol)
            hist = ticker.history(period="5d")

            if not hist.empty:
                current_price = hist["Close"].iloc[-1]
                current_value += current_price * qty

                investment = row["Quantity"] * row["BuyPrice"]
                stock_value = current_price * qty
                stock_pl = stock_value - investment
                stock_pl_pct = (stock_pl / investment * 100) if investment > 0 else 0

                portfolio_rows.append({
                    "Symbol": stock_symbol,
                    "Qty": qty,
                    "Buy Price": row["BuyPrice"],
                    "Current Price": round(current_price, 2),
                    "Investment": round(investment, 2),
                    "Current Value": round(stock_value, 2),
                    "P/L": round(stock_pl, 2),
                    "P/L %": round(stock_pl_pct, 2)
                })

        except Exception as e:
            print(e)

    profit_loss = current_value - total_investment
    return_pct = (profit_loss / total_investment * 100) if total_investment > 0 else 0

    if portfolio_rows:
        st.sidebar.markdown("---")
        st.sidebar.markdown("### Portfolio Analytics")

        portfolio_df = pd.DataFrame(portfolio_rows)

        st.sidebar.dataframe(
            portfolio_df,
            use_container_width="stretch"
        )

        st.sidebar.metric(
            "Current Value",
            f"₹{current_value:,.2f}"
        )

        st.sidebar.metric(
            "Profit / Loss",
            f"₹{profit_loss:,.2f}",
            f"{return_pct:.2f}%"
        )
        
# Portfolio Health Score
stock_count = len(df_port)
diversification_score = min(stock_count * 20, 100)

return_pct = float(return_pct) if "return_pct" in locals() else 0

profit_score = 100 if return_pct > 10 else 75 if return_pct > 0 else 50 if return_pct > -10 else 25

health_score = int((diversification_score * 0.4) + (profit_score * 0.6))

st.sidebar.markdown("---")
st.sidebar.markdown("### 🧠 Portfolio Health Score")

st.sidebar.metric(
    "Health Score",
    f"{health_score}/100"
)

with st.sidebar:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:8px;margin:1.2rem 0 0.8rem;">
      <div style="width:3px;height:15px;background:#00C9A7;border-radius:2px;"></div>
      <span style="font-size:0.72rem;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;color:#8B90A0;">📌 Executive Portfolio Summary</span>
    </div>
    """, unsafe_allow_html=True)
    risk_level = "LOW RISK"
    portfolio_grade = "A"
    main_weakness = "No major weakness detected"
    suggested_action = "Portfolio looks stable"

    if health_score < 40:
        risk_level = "HIGH RISK"
        portfolio_grade = "D"
        main_weakness = "High risk compared to expected return"
        suggested_action = "Immediate rebalancing required"
    elif health_score < 60:
        risk_level = "MEDIUM RISK"
        portfolio_grade = "C"
        main_weakness = "Portfolio needs optimization"
        suggested_action = "Reduce risky exposure"
    elif health_score < 80:
        risk_level = "LOW-MEDIUM RISK"
        portfolio_grade = "B"
        main_weakness = "Minor concentration risk"
        suggested_action = "Improve diversification"

    st.markdown(f"""
    <div style="background:#16181F;border:1px solid #252836;border-radius:14px;padding:1rem 1.2rem;margin-bottom:0.8rem;">
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.8rem;margin-bottom:0.8rem;">
        <div style="background:#1C1F2A;border-radius:8px;padding:0.7rem 1rem;">
          <div style="font-size:0.6rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#555A6E;margin-bottom:4px;">Risk Level</div>
          <div style="font-size:1rem;font-weight:700;font-family:'JetBrains Mono',monospace;color:#F59E0B;">{risk_level}</div>
        </div>
        <div style="background:#1C1F2A;border-radius:8px;padding:0.7rem 1rem;">
          <div style="font-size:0.6rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#555A6E;margin-bottom:4px;">Portfolio Grade</div>
          <div style="font-size:1rem;font-weight:700;font-family:'JetBrains Mono',monospace;color:#00C9A7;">{portfolio_grade}</div>
        </div>
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.8rem;">
        <div style="background:#0D1F3C;border:1px solid rgba(59,130,246,0.3);border-radius:8px;padding:0.6rem 1rem;font-size:0.75rem;color:#BFDBFE;">⚠️ {main_weakness}</div>
        <div style="background:#2D2008;border:1px solid rgba(245,158,11,0.3);border-radius:8px;padding:0.6rem 1rem;font-size:0.75rem;color:#FFE0A3;">💡 {suggested_action}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    section_title("---")
    section_title("🎯 AI Confidence Meter")

    confidence = min(95, max(50, health_score))

    st.progress(confidence / 100)

    st.metric(
        "AI Confidence",
        f"{confidence}%"
    )

    if confidence >= 80:
        st.success("🟢 High Confidence")
    elif confidence >= 60:
        st.warning("🟡 Medium Confidence")
    else:
        st.error("🔴 Low Confidence")

st.sidebar.progress(health_score / 100)

if health_score >= 75:
    st.sidebar.success("Strong Portfolio ✅")
elif health_score >= 50:
    st.sidebar.warning("Average Portfolio ⚠️")
else:
    st.sidebar.error("Weak Portfolio 🚨")

st.sidebar.caption(
    f"Stocks: {stock_count} | Diversification Score: {diversification_score}/100"
)

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚠️ Risk Meter")

if diversification_score < 40:
    risk_level = "HIGH RISK 🔴"
elif diversification_score < 70:
    risk_level = "MEDIUM RISK 🟡"
else:
    risk_level = "LOW RISK 🟢"

st.sidebar.metric("Risk Level", risk_level)

# AI Portfolio Suggestion
st.sidebar.markdown("---")
st.sidebar.markdown("### 🤖 AI Portfolio Suggestion")

if stock_count == 1:
    st.sidebar.warning("Only 1 stock hai. Diversification low hai.")
    st.sidebar.info("Suggestion: 3-5 alag sector ke stocks add karo.")

elif stock_count < 4:
    st.sidebar.warning("Portfolio thoda concentrated hai.")
    st.sidebar.info("Suggestion: Banking, IT, FMCG, Auto jaise sectors mix karo.")

else:
    st.sidebar.success("Diversification better lag rahi hai.")

if return_pct < -10:
    st.sidebar.error("Portfolio loss high hai. Risk review karo.")
elif return_pct < 0:
    st.sidebar.warning("Portfolio negative hai. Panic sell mat karo, analysis check karo.")
elif return_pct > 10:
    st.sidebar.success("Portfolio profitable hai. Partial profit booking consider kar sakte ho.")
else:
    st.sidebar.info("Portfolio stable zone me hai.")
    
profit_loss = 0

st.sidebar.metric(
        "Profit / Loss",
        f"₹{profit_loss:,.2f}",
        f"{return_pct:.2f}%"
    )
#     # Portfolio Allocation Chart

# fig_pie = go.Figure(
#     data=[
#         go.Pie(
#             labels=df_port["Symbol"],
#             values=df_port["Quantity"] * df_port["BuyPrice"],
#             hole=0.45
#         )
#     ]
# )

# fig_pie.update_layout(
#     title="Portfolio Allocation",
#     height=300,
#     template="plotly_dark"
# )


            
#else:
 #   st.sidebar.info("No stocks added")

new_stock = st.sidebar.text_input("Add Stock Symbol", key="watchlist_stock_input")

if st.sidebar.button("Add To Watchlist"):
    df_watch = pd.read_csv(WATCHLIST_FILE)

    if new_stock.upper() not in df_watch["Symbol"].values:
        df_watch.loc[len(df_watch)] = [new_stock.upper()]
        df_watch.to_csv(WATCHLIST_FILE, index=False)
        st.sidebar.success("Added!")

if "watch_stock" in st.session_state:
    default_stock = st.session_state["watch_stock"]
else:
    default_stock = "RELIANCE"

df_watch = pd.read_csv(WATCHLIST_FILE)

st.sidebar.markdown("### My Watchlist")
st.sidebar.markdown("---")
st.sidebar.markdown("### 📈 Watchlist Live Prices")

for stock in df_watch["Symbol"]:
    try:
        yf_symbol = stock if stock.endswith(".NS") else stock + ".NS"
        hist = yf.Ticker(yf_symbol).history(period="1d")

        if not hist.empty:
            price = hist["Close"].iloc[-1]
            st.sidebar.metric(stock, f"₹{price:,.2f}")
        else:
            st.sidebar.warning(f"{stock} data nahi mila")

    except:
        st.sidebar.warning(f"{stock} error")

for stock in df_watch["Symbol"]:

    col1, col2, col3 = st.sidebar.columns([3, 1, 1])

    with col1:
        st.write(f"📈 {stock}")

    with col2:
        if st.button("Go", key=f"go_{stock}"):
            st.session_state["watch_stock"] = stock

    with col3:
        if st.button("❌", key=f"remove_{stock}"):
            df_watch = df_watch[df_watch["Symbol"] != stock]
            df_watch.to_csv(WATCHLIST_FILE, index=False)
            st.sidebar.success(f"{stock} removed")
            st.rerun()

with st.sidebar:
    st.markdown("### 📊 Feedback Records")

    feedback_df = load_feedback()

    if not feedback_df.empty:

        st.dataframe(


            feedback_df,
            use_container_width="stretch",
            hide_index=True
        )

        feedback_csv = feedback_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "📥 Feedback CSV Download",
            feedback_csv,
            "bharatfinai_feedback.csv",
            "text/csv"
        )

    else:
        st.info("Abhi koi feedback nahi mila.")

    st.markdown("### 💬 Feedback Section")
    st.caption("Aapka feedback BharatFinAI ko better banane me help karega.")

    name = st.text_input("Naam")
    city = st.text_input("City")

    user_type_fb = st.selectbox(
        "Aapka level",
        ["Beginner", "Student", "Investor", "Trader", "Other"]
    )

    rating = st.slider("Rating", 1, 5, 4)

    confusion = st.text_area("Kya confusing laga?")

    suggestion = st.text_area("Kya improve karna chahiye?")

    if st.button("✅ Feedback Submit"):

        save_feedback(
            name,
            city,
            user_type_fb,
            rating,
            confusion,
            suggestion
        )

        st.success("Thank you! Feedback save ho gaya ✅")   
st.markdown("""
<div class="bf-header">

<div class="bf-header-top">

<div class="bf-logo">
BF
</div>

<div class="bf-title">
BharatFinAI
</div>

</div>

<div class="bf-subtitle">
AI-powered financial intelligence for Indian markets
&nbsp;·&nbsp;
NSE / BSE
&nbsp;·&nbsp;
Research
&nbsp;·&nbsp;
Risk
</div>

</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# TABS
# ─────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6, tab7  = st.tabs([
    "Stock Analysis",
    "Market Scanner",
    " AI Comparison",
    "Quant",
    "Monte Carlo",
    "Risk",
    "Portfolio"  
])


# ─────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────
 
# ─────────────────────────────────────────
# BALANCE SHEET
# ─────────────────────────────────────────

@st.cache_data(ttl=3600)
def get_balance_sheet(symbol):

    try:

        yf_symbol = symbol.upper()

        if not yf_symbol.endswith(".NS"):
            yf_symbol = yf_symbol + ".NS"

        ticker = yf.Ticker(yf_symbol)

        balance_sheet = ticker.balance_sheet

        if balance_sheet is None or balance_sheet.empty:
            return None

        return balance_sheet

    except Exception:
        return None

def get_news_sentiment(stock):
    try:
        newsapi = NewsApiClient(
            api_key=os.getenv("NEWS_API_KEY")
        )

        news = newsapi.get_everything(
            q=stock,
            language="en",
            sort_by="publishedAt",
            page_size=10
        )

        headlines = [
            article["title"]
            for article in news["articles"]
            if article.get("title")
        ]

        if not headlines:
            return "Neutral", 0

        total = 0

        for headline in headlines:
            total += TextBlob(headline).sentiment.polarity

        avg = total / len(headlines)

        if avg > 0.1:
            return "Positive", 10
        elif avg < -0.1:
            return "Negative", -10
        else:
            return "Neutral", 0

    except Exception:
        return "Neutral", 0


# ─────────────────────────────────────────
# NEWS + SENTIMENT ENGINE (helpers)
# ─────────────────────────────────────────
import re as _re

_POSITIVE_TERMS = [
    "surge", "surges", "jump", "jumps", "soar", "soars", "rally", "rallies",
    "gain", "gains", "record profit", "beats estimates", "beat estimates",
    "upgrade", "upgrades", "outperform", "bags order", "wins order",
    "order win", "strong growth", "profit rises", "profit jumps", "dividend",
    "bonus", "buyback", "expansion", "approval", "approved", "breakthrough",
    "all-time high", "top pick", "buy rating",
]

_NEGATIVE_TERMS = [
    "plunge", "plunges", "tumble", "tumbles", "slump", "slumps", "fall",
    "falls", "drop", "drops", "miss estimates", "misses estimates",
    "downgrade", "downgrades", "underperform", "probe", "fraud", "penalty",
    "fined", "lawsuit", "default", "loss widens", "profit falls",
    "profit drops", "resigns", "resignation", "raid", "ban", "recall",
    "weak growth", "sell rating", "layoff", "layoffs",
]

_POS_RE = [_re.compile(r"\b" + _re.escape(t) + r"\b") for t in _POSITIVE_TERMS]
_NEG_RE = [_re.compile(r"\b" + _re.escape(t) + r"\b") for t in _NEGATIVE_TERMS]

_EVENT_RES = {
    "📊 Earnings / Results": _re.compile(
        r"\b(q[1-4]|quarterly results?|quarter results?|earnings|net profit|profit after tax|pat|ebitda|results)\b",
        _re.IGNORECASE),
    "💰 Dividend": _re.compile(r"\b(dividend|payout|record date)\b", _re.IGNORECASE),
    "🎁 Bonus / Split": _re.compile(r"\b(bonus issue|bonus shares?|stock split|share split)\b", _re.IGNORECASE),
    "🔄 Buyback": _re.compile(r"\b(buyback|buy-back|share repurchase)\b", _re.IGNORECASE),
    "🤝 M&A / Deals": _re.compile(
        r"\b(acquisition|acquires?|merger|demerger|stake sale|takeover|joint venture)\b", _re.IGNORECASE),
    "📈 Analyst Rating": _re.compile(
        r"\b(upgrades?|downgrades?|target price|price target|initiates coverage|buy rating|sell rating|overweight|underweight)\b",
        _re.IGNORECASE),
    "⚖️ Regulatory / Legal": _re.compile(
        r"\b(sebi|penalty|fined?|probe|investigation|lawsuit|tribunal|nclt|show[- ]cause)\b", _re.IGNORECASE),
    "👔 Management Change": _re.compile(
        r"\b(resigns?|resignation|steps? down|appoints?|appointed|new (ceo|cfo|md|chairman))\b", _re.IGNORECASE),
    "📦 Orders / Contracts": _re.compile(
        r"\b(order win|bags order|wins order|secures order|order book|bags contract|wins contract)\b",
        _re.IGNORECASE),
    "💵 Fundraise": _re.compile(
        r"\b(qip|rights issue|preferential (issue|allotment)|fund ?raise|ncd|ipo|fpo)\b", _re.IGNORECASE),
}

NEWS_POSITIVE_CUTOFF = 0.12
NEWS_NEGATIVE_CUTOFF = -0.12


def score_news_text(text):
    """TextBlob polarity + finance keyword boost. Returns score in [-1, 1]."""
    if not text:
        return 0.0
    try:
        tb_score = TextBlob(text).sentiment.polarity
    except Exception:
        tb_score = 0.0
    low = text.lower()
    pos_hits = sum(1 for p in _POS_RE if p.search(low))
    neg_hits = sum(1 for p in _NEG_RE if p.search(low))
    keyword_score = max(-1.0, min(1.0, (pos_hits - neg_hits) * 0.35))
    return 0.4 * tb_score + 0.6 * keyword_score


def analyze_news_items(items):
    analyzed = []
    for it in items:
        text = f"{it['title']}. {it.get('description', '')}"
        score = score_news_text(text)
        if score > NEWS_POSITIVE_CUTOFF:
            label = "Positive"
        elif score < NEWS_NEGATIVE_CUTOFF:
            label = "Negative"
        else:
            label = "Neutral"
        events = [name for name, pat in _EVENT_RES.items() if pat.search(text)]
        analyzed.append({**it, "score": round(score, 2), "label": label, "events": events})
    return analyzed


# Ticker -> company display-name variants, jo headlines me actually use hote hain.
# NewsAPI ka "reliance" jaisa common-English-word ticker ke saath galat match na kare,
# isliye company ka pura naam bhi include kiya hai jahan pata hai.
_TICKER_NAME_VARIANTS = {
    "RELIANCE": ["Reliance Industries", "RIL"],
    "TCS": ["Tata Consultancy"],
    "INFY": ["Infosys"],
    "HDFCBANK": ["HDFC Bank"],
    "ICICIBANK": ["ICICI Bank"],
    "SBIN": ["SBI", "State Bank of India"],
    "KOTAKBANK": ["Kotak Mahindra Bank"],
    "TATAMOTORS": ["Tata Motors"],
    "MARUTI": ["Maruti Suzuki"],
    "SUNPHARMA": ["Sun Pharma"],
    "ITC": ["ITC Limited"],
    "HINDUNILVR": ["Hindustan Unilever", "HUL"],
    "WIPRO": ["Wipro"],
    "HCLTECH": ["HCL Technologies", "HCLTech"],
    "ADANIENT": ["Adani Enterprises"],
}

_NEWS_FINANCE_TERMS = (
    "stock OR shares OR share OR NSE OR BSE OR results OR profit OR revenue "
    "OR earnings OR Q1 OR Q2 OR Q3 OR Q4"
)


def _relevance_filter(items, base_symbol):
    """Extra safety net: sirf wo articles rakho jinke title me genuinely company ka naam ho."""
    variants = [base_symbol] + _TICKER_NAME_VARIANTS.get(base_symbol, [])
    variants_low = [v.lower() for v in variants]
    return [
        a for a in items
        if any(v in a["title"].lower() for v in variants_low)
    ]


def _normalize_news_articles(resp):
    items = []
    seen = set()
    for a in (resp or {}).get("articles", []):
        title = (a.get("title") or "").strip()
        if not title or title == "[Removed]" or title.lower() in seen:
            continue
        seen.add(title.lower())
        items.append({
            "title": title,
            "description": (a.get("description") or "").strip(),
            "source": (a.get("source") or {}).get("name", ""),
            "url": a.get("url"),
            "published": (a.get("publishedAt") or "")[:10],
        })
    return items


@st.cache_data(ttl=1800, show_spinner=False)
def _fetch_news_cached(base_symbol):
    # Error pe exception raise hota hai, taaki failed result cache na ho
    client = NewsApiClient(api_key=os.getenv("NEWS_API_KEY"))

    name_variants = [base_symbol] + _TICKER_NAME_VARIANTS.get(base_symbol, [])
    name_query = " OR ".join(f'"{v}"' for v in name_variants)

    company_resp = client.get_everything(
        # qInTitle: company ka naam HEADLINE me hona chahiye (body/description me nahi) —
        # isse "reliance" jaisa common word body me use hone se false-match nahi hoga.
        qintitle=f"({name_query}) AND ({_NEWS_FINANCE_TERMS})",
        language="en", sort_by="publishedAt", page_size=20
    )
    if company_resp.get("status") != "ok":
        raise RuntimeError(company_resp.get("message", "NewsAPI error"))

    market_articles = []
    try:
        market_resp = client.get_everything(
            q="(Sensex OR Nifty) AND (market OR stocks)",
            language="en", sort_by="publishedAt", page_size=10
        )
        if market_resp.get("status") == "ok":
            market_articles = _normalize_news_articles(market_resp)
    except Exception:
        market_articles = []

    company_items = _relevance_filter(_normalize_news_articles(company_resp), base_symbol)

    return {"company": company_items, "market": market_articles}


def fetch_news_bundle(stock_symbol):
    base = stock_symbol.replace(".NS", "").replace(".BO", "").upper()
    if not os.getenv("NEWS_API_KEY"):
        return {"company": [], "market": [], "error": "NEWS_API_KEY nahi mili (.env check karo)"}
    try:
        data = _fetch_news_cached(base)
        return {"company": data["company"], "market": data["market"], "error": None}
    except Exception as e:
        return {"company": [], "market": [], "error": str(e)}


@st.cache_data(ttl=1800, show_spinner=False)
def generate_news_ai_summary(base_symbol, headlines_block, user_level):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY nahi mili")

    client = Groq(api_key=api_key)

    prompt = f"""
Tu Indian stock market ka news analyst hai. {user_level} level ke user ko simple Hinglish me samjhao.

Stock: {base_symbol}

Neeche recent headlines hain (sentiment aur detected events ke saath).
SIRF in headlines ke basis pe jawab do. Koi naya fact, number ya date invent mat karo.
Agar headlines kam ya unclear hain to seedha bolo.

{headlines_block}

Format:
1. Key Takeaway (2 lines)
2. Important Events (bullets, sirf jo headlines me hain)
3. Investor ke liye kya dhyaan rakhna hai (2-3 bullets)

Ye financial advice nahi hai. 200 words max.
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        max_tokens=800,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content
# ─────────────────────────────────────────
# PDF REPORT EXPORT (helpers)
# ─────────────────────────────────────────

def _pdf_safe(text):
    """PDF ke liye text safe banata hai — Latin-1 core font (Helvetica) ke saath
    emojis, em-dash, smart quotes, aur currency symbol crash karte hain, inhe replace karte hain."""
    if text is None:
        return ""
    text = str(text)
    replacements = {
        "₹": "Rs.", "—": "-", "–": "-", "\u2011": "-", "\u00ad": "",
        "\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'",
        "•": "-", "…": "...", "×": "x",
        "🟢": "[+]", "🔴": "[-]", "🟡": "[~]", "✅": "[OK]", "⚠️": "[!]", "⚠": "[!]",
        "❌": "[X]", "🔵": "[i]", "📊": "", "📈": "", "📉": "", "💹": "", "🏦": "",
        "🌍": "", "📰": "", "🔬": "", "🤖": "", "📋": "", "🧬": "", "⚖️": "", "🔁": "",
        "🔔": "", "📐": "", "🧨": "", "🧭": "", "📂": "", "🧪": "", "🎁": "", "🔄": "",
        "🤝": "", "👔": "", "📦": "", "💵": "", "💰": "", "🛡️": "", "🛡": "",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", errors="ignore").decode("latin-1")


import io

def _fig_to_png(fig):
    f = go.Figure(fig)
    f.update_layout(template="plotly_white", paper_bgcolor="white",
                    plot_bgcolor="white", font=dict(color="black"))
    return f.to_image(format="png", width=1100, height=550, scale=2)


def build_full_pdf(stock_symbol, period, sections, figures, tables, ai_texts, disclaimer=""):
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    nl = dict(new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    skipped = []

    def heading(text):
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_fill_color(230, 230, 250)
        pdf.cell(0, 8, _pdf_safe(text), fill=True, **nl)
        pdf.set_font("Helvetica", "", 10)

    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, _pdf_safe(f"BharatFinAI Complete Report - {stock_symbol}"), **nl)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 6, _pdf_safe(f"Analysis Period: {period}"), **nl)
    pdf.ln(4)
    pdf.set_text_color(0, 0, 0)

    for title, lines in sections.items():
        if not lines:
            continue
        heading(title)
        for line in lines:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(0, 6, _pdf_safe(line))
        pdf.ln(2)

    for title, df_t in tables:
        try:
            d = df_t.copy()
            if not isinstance(d.index, pd.RangeIndex):
                d = d.reset_index()
            d = d.fillna("")
            n = len(d.columns)
            if n == 0 or d.empty:
                continue
            col_w = (pdf.w - pdf.l_margin - pdf.r_margin) / n
            max_chars = max(4, int(col_w / (1.5 if n > 6 else 1.8)))
            heading(title)
            pdf.set_font("Helvetica", "B", 7 if n > 6 else 8)
            for c in d.columns:
                pdf.cell(col_w, 6, _pdf_safe(str(c))[:max_chars], border=1,
                         new_x=XPos.RIGHT, new_y=YPos.TOP)
            pdf.ln(6)
            pdf.set_font("Helvetica", "", 7 if n > 6 else 8)
            for _, r in d.iterrows():
                for v in r:
                    if isinstance(v, float):
                        v = round(v, 2)
                    pdf.cell(col_w, 6, _pdf_safe(str(v))[:max_chars], border=1,
                             new_x=XPos.RIGHT, new_y=YPos.TOP)
                pdf.ln(6)
            pdf.ln(3)
        except Exception:
            skipped.append(title)

    if figures:
        pdf.add_page()
        heading("Charts")
        pdf.ln(2)
        for title, fig in figures:
            try:
                png = _fig_to_png(fig)
                w = pdf.w - pdf.l_margin - pdf.r_margin
                h = w * 550 / 1100
                if pdf.get_y() + h + 12 > pdf.h - 15:
                    pdf.add_page()
                pdf.set_font("Helvetica", "B", 10)
                pdf.cell(0, 6, _pdf_safe(title), **nl)
                pdf.image(io.BytesIO(png), x=pdf.l_margin, w=w)
                pdf.ln(4)
            except Exception:
                skipped.append(title)

    for title, text in ai_texts:
        if text:
            pdf.add_page()
            heading(title)
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(0, 6, _pdf_safe(text))

    pdf.ln(6)
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(150, 150, 150)
    pdf.multi_cell(0, 5, _pdf_safe(disclaimer))

    return bytes(pdf.output()), skipped

# ─────────────────────────────────────────
# TAB 1: SINGLE STOCK
# ─────────────────────────────────────────
with tab1:
    st.markdown("""
<div class="bf-section">
    <div class="bf-section-line"></div>
    <div class="bf-section-title">Market Research</div>
</div>
""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns([3.2, 1.4, 1.4])

    with c1:
        symbol = st.text_input(
            "Stock",
            value=default_stock,
            placeholder="Search NSE stock...",
            label_visibility="collapsed",
            key="single"
        )

    with c2:
        user_type = st.selectbox(
            "Investor profile",
            ["College Student", "Beginner", "Experienced"],
            label_visibility="collapsed"
        )

    with c3:
        period = st.selectbox(
            "Period",
            ["3mo", "6mo", "1y"],
            index=1,
            label_visibility="collapsed"
        )

    st.markdown("")

    if st.button(
        "Analyze Stock",
        key="single_btn",
        type="primary",
        use_container_width="content"
    ):
        # Session me sticky flag rakhte hain, taaki neeche kisi bhi
        # dropdown/number_input ko chhedne se poora analysis gayab na ho
        # (Streamlit har widget-change pe poori script rerun karta hai,
        # aur bina session_state ke button phir se False ho jata, jisse
        # is poore "if" ke andar ka content hide ho jata).
        st.session_state["single_analysis_active"] = True

    if st.session_state.get("single_analysis_active"):

            if not symbol:
                st.warning("⚠️ Stock symbol daalo!")
            else:
                with st.spinner("📡 Data fetch ho raha hai..."):
                    try:
                        df, info, sym = get_data(symbol, period)
                        if df.empty:
                            st.error("❌ Data nahi mila! Try: RELIANCE, TCS, HDFCBANK")
                            st.stop()
                        st.success(f"✅ {sym} — {len(df)} days data!")
                    except Exception as e:
                        st.error(f"❌ Error: {e}")
                        st.stop()

                df = calc_indicators(df)
                latest = df.iloc[-1]
                prev = df.iloc[-2]
                prev = df.iloc[-2]
                pdf_figs = []
                # ─────────────────────────────────────────
# FUNDAMENTAL METRICS
# ─────────────────────────────────────────

                try:
                    ticker = yf.Ticker(sym)

                    eps = ticker.info.get("trailingEps")
                    pe_ratio = ticker.info.get("trailingPE")
                    pb_ratio = ticker.info.get("priceToBook")
                    roe = ticker.info.get("returnOnEquity")

                except Exception:
                    eps = None
                    pe_ratio = None
                    pb_ratio = None
                    roe = None

                # ─────────────────────────────────────────
# ROCE CALCULATION
# ─────────────────────────────────────────

                roce = None

                try:
                    financials = ticker.financials
                    bs = ticker.balance_sheet

                    if financials is not None and not financials.empty:
                        if bs is not None and not bs.empty:

                            # EBIT / Operating Income
                            ebit = None

                            for row in ["EBIT", "Operating Income"]:
                                if row in financials.index:
                                    ebit = financials.loc[row].iloc[0]
                                    break

                            # Capital Employed = Total Assets - Current Liabilities
                            total_assets = None
                            current_liabilities = None

                            if "Total Assets" in bs.index:
                                total_assets = bs.loc["Total Assets"].iloc[0]

                            if "Current Liabilities" in bs.index:
                                current_liabilities = bs.loc["Current Liabilities"].iloc[0]

                            if (
                                ebit is not None
                                and total_assets is not None
                                and current_liabilities is not None
                            ):
                                capital_employed = total_assets - current_liabilities

                                if capital_employed != 0:
                                    roce = (ebit / capital_employed) * 100

                except Exception:
                    roce = None

                # ─────────────────────────────────────────
# FUNDAMENTAL ANALYSIS
# ─────────────────────────────────────────

                st.markdown("---")

                st.markdown("""
                <div class="bf-section">
                    <div class="bf-section-line"></div>
                    <div class="bf-section-title">Fundamental Analysis</div>
                </div>
                """, unsafe_allow_html=True)

                st.subheader("📊 Balance Sheet")

                balance_sheet = get_balance_sheet(sym)

                total_assets_cr = None
                total_debt_cr = None
                cash_cr = None
                equity_cr = None 

                if balance_sheet is not None and not balance_sheet.empty:

                    # Latest 4 years
                    bs = balance_sheet.iloc[:, :4].copy()

                    # Important rows
                    row_aliases = {
                        "Total Assets": [
                            "Total Assets"
                        ],

                        "Current Assets": [
                            "Current Assets"
                        ],

                        "Cash": [
                            "Cash Cash Equivalents And Short Term Investments",
                            "Cash And Cash Equivalents",
                            "Cash Financial"
                        ],

                        "Inventory": [
                            "Inventory"
                        ],

                        "Current Liabilities": [
                            "Current Liabilities"
                        ],

                        "Total Liabilities": [
                            "Total Liabilities Net Minority Interest",
                            "Total Liabilities"
                        ],

                        "Total Debt": [
                            "Total Debt"
                        ],

                        "Shareholders Equity": [
                            "Stockholders Equity",
                            "Total Equity Gross Minority Interest",
                            "Common Stock Equity"
                        ]
                    }

                    selected_rows = {}

                    for display_name, aliases in row_aliases.items():

                        for alias in aliases:

                            if alias in bs.index:
                                selected_rows[display_name] = bs.loc[alias]
                                break

                    if selected_rows:

                        bs_display = pd.DataFrame(selected_rows).T

                        # Convert raw INR → ₹ Crore
                        bs_display = bs_display / 1e7

                        # Format column names
                        bs_display.columns = [
                            str(col.year) if hasattr(col, "year") else str(col)
                            for col in bs_display.columns
                        ]

                        st.dataframe(
                            bs_display.round(2),
                            use_container_width="stretch"
                        )

                    else:

                        st.warning(
                            "Balance Sheet ke required fields available nahi hain."
                        )

                        # ─────────────────────────────────────────
# FINANCIAL HEALTH METRICS
# ─────────────────────────────────────────

                if balance_sheet is not None and not balance_sheet.empty:

                    def get_bs_value(names):

                        for name in names:

                            if name in balance_sheet.index:

                                value = balance_sheet.loc[name].iloc[0]

                                if pd.notna(value):
                                    return float(value)

                        return None


                    total_assets = get_bs_value([
                        "Total Assets"
                    ])

                    total_debt = get_bs_value([
                        "Total Debt"
                    ])

                    cash = get_bs_value([
                        "Cash Cash Equivalents And Short Term Investments",
                        "Cash And Cash Equivalents",
                        "Cash Financial"
                    ])

                    equity = get_bs_value([
                        "Stockholders Equity",
                        "Total Equity Gross Minority Interest",
                        "Common Stock Equity"
                    ])


                    # Convert to Crores

                    if total_assets is not None:
                        total_assets_cr = total_assets / 1e7
                    else:
                        total_assets_cr = None

                    if total_debt is not None:
                        total_debt_cr = total_debt / 1e7
                    else:
                        total_debt_cr = None

                    if cash is not None:
                        cash_cr = cash / 1e7
                    else:
                        cash_cr = None

                    if equity is not None:
                        equity_cr = equity / 1e7
                    else:
                        equity_cr = None


                    # Cards

                    c1, c2, c3, c4 = st.columns(4)

                    with c1:

                        if total_assets_cr is not None:
                            st.metric(
                                "Total Assets",
                                f"₹{total_assets_cr:,.0f} Cr"
                            )
                        else:
                            st.metric("Total Assets", "N/A")


                    with c2:

                        if total_debt_cr is not None:
                            st.metric(
                                "Total Debt",
                                f"₹{total_debt_cr:,.0f} Cr"
                            )
                        else:
                            st.metric("Total Debt", "N/A")


                    with c3:

                        if cash_cr is not None:
                            st.metric(
                                "Cash",
                                f"₹{cash_cr:,.0f} Cr"
                            )
                        else:
                            st.metric("Cash", "N/A")


                    with c4:

                        if equity_cr is not None:
                            st.metric(
                                "Shareholders Equity",
                                f"₹{equity_cr:,.0f} Cr"
                            )
                        else:
                            st.metric("Shareholders Equity", "N/A")

                            # ─────────────────────────────────────────
# VALUATION & PROFITABILITY METRICS
# ─────────────────────────────────────────

                st.markdown("### 📊 Fundamental Metrics")

                m1, m2, m3, m4, m5 = st.columns(5)

                with m1:
                    if eps is not None:
                        st.metric("EPS", f"₹{eps:.2f}")
                    else:
                        st.metric("EPS", "N/A")

                with m2:
                    if pe_ratio is not None:
                        st.metric("P/E", f"{pe_ratio:.2f}x")
                    else:
                        st.metric("P/E", "N/A")

                with m3:
                    if pb_ratio is not None:
                        st.metric("P/B", f"{pb_ratio:.2f}x")
                    else:
                        st.metric("P/B", "N/A")

                with m4:
                    if roe is not None:
                        st.metric("ROE", f"{roe * 100:.2f}%")
                    else:
                        st.metric("ROE", "N/A")

                with m5:
                    if roce is not None:
                        st.metric("ROCE", f"{roce:.2f}%")
                    else:
                        st.metric("ROCE", "N/A")
                    

                            # ─────────────────────────────────────────
# DEBT ANALYSIS
# ─────────────────────────────────────────

                st.markdown("### 🏦 Debt Analysis")

                if total_debt is not None and equity is not None and equity != 0:

                    debt_equity = total_debt / equity

                    st.metric(
                        "Debt / Equity",
                        f"{debt_equity:.2f}"
                    )

                    if debt_equity < 0.5:

                        st.info(
                            "Debt relatively low hai compared with equity."
                        )

                    elif debt_equity < 1:

                        st.warning(
                            "Debt aur equity moderate range me hain."
                        )

                    else:

                        st.error(
                            "Debt equity ke comparison me high hai."
                        )

                else:

                    st.info(
                        "Debt/Equity calculate karne ke liye sufficient data available nahi hai."
                    )

                st.warning(
                    f"⚠️ {sym} ke liye Balance Sheet data available nahi hai."
                )

                # ─────────────────────────────────────────
# INCOME STATEMENT
# ─────────────────────────────────────────

                st.markdown("---")
                st.subheader("📈 Income Statement")

                income_stmt = None

                try:
                    income_stmt = ticker.financials
                except Exception:
                    income_stmt = None

                if income_stmt is not None and not income_stmt.empty:

                    is_df = income_stmt.iloc[:, :4].copy()

                    is_row_aliases = {
                        "Revenue": [
                            "Total Revenue"
                        ],
                        "EBITDA": [
                            "EBITDA"
                        ],
                        "EBIT": [
                            "EBIT"
                        ],
                        "Operating Income": [
                            "Operating Income"
                        ],
                        "Net Profit": [
                            "Net Income",
                            "Net Income Common Stockholders"
                        ]
                    }

                    is_selected_rows = {}

                    for display_name, aliases in is_row_aliases.items():
                        for alias in aliases:
                            if alias in is_df.index:
                                is_selected_rows[display_name] = is_df.loc[alias]
                                break

                    if is_selected_rows:

                        is_display = pd.DataFrame(is_selected_rows).T

                        # Raw INR → ₹ Crore
                        is_display = is_display / 1e7

                        is_display.columns = [
                            str(col.year) if hasattr(col, "year") else str(col)
                            for col in is_display.columns
                        ]

                        st.dataframe(
                            is_display.round(2),
                            use_container_width="stretch"
                        )

                    else:

                        st.warning(
                            "Income Statement ke required fields available nahi hain."
                        )

                    # ─────────────────────────────────────────
# INCOME STATEMENT METRICS (latest vs prior year)
# ─────────────────────────────────────────

                    def get_is_value(names, col_idx=0):

                        for name in names:

                            if name in income_stmt.index:

                                try:
                                    value = income_stmt.loc[name].iloc[col_idx]
                                except Exception:
                                    value = None

                                if value is not None and pd.notna(value):
                                    return float(value)

                        return None


                    revenue_latest = get_is_value(["Total Revenue"], 0)
                    revenue_prev = get_is_value(["Total Revenue"], 1)

                    ebitda_latest = get_is_value(["EBITDA"], 0)
                    ebit_latest = get_is_value(["EBIT"], 0)
                    op_income_latest = get_is_value(["Operating Income"], 0)

                    net_profit_latest = get_is_value(
                        ["Net Income", "Net Income Common Stockholders"], 0
                    )
                    net_profit_prev = get_is_value(
                        ["Net Income", "Net Income Common Stockholders"], 1
                    )

                    eps_latest = get_is_value(["Diluted EPS", "Basic EPS"], 0)
                    eps_prev = get_is_value(["Diluted EPS", "Basic EPS"], 1)


                    # Revenue Growth (YoY)
                    revenue_growth = None
                    if revenue_latest is not None and revenue_prev not in (None, 0):
                        revenue_growth = ((revenue_latest - revenue_prev) / abs(revenue_prev)) * 100

                    # Net Profit Growth (YoY)
                    net_profit_growth = None
                    if net_profit_latest is not None and net_profit_prev not in (None, 0):
                        net_profit_growth = ((net_profit_latest - net_profit_prev) / abs(net_profit_prev)) * 100

                    # EPS Growth (YoY)
                    eps_growth = None
                    if eps_latest is not None and eps_prev not in (None, 0):
                        eps_growth = ((eps_latest - eps_prev) / abs(eps_prev)) * 100

                    # Margins
                    ebitda_margin = None
                    if ebitda_latest is not None and revenue_latest not in (None, 0):
                        ebitda_margin = (ebitda_latest / revenue_latest) * 100

                    operating_margin = None
                    if op_income_latest is not None and revenue_latest not in (None, 0):
                        operating_margin = (op_income_latest / revenue_latest) * 100

                    net_profit_margin = None
                    if net_profit_latest is not None and revenue_latest not in (None, 0):
                        net_profit_margin = (net_profit_latest / revenue_latest) * 100


                    st.markdown("### 📊 Income Statement Metrics")

                    i1, i2, i3, i4 = st.columns(4)

                    with i1:
                        if revenue_latest is not None:
                            st.metric("Revenue", f"₹{revenue_latest/1e7:,.0f} Cr")
                        else:
                            st.metric("Revenue", "N/A")

                    with i2:
                        if revenue_growth is not None:
                            st.metric("Revenue Growth (YoY)", f"{revenue_growth:.2f}%")
                        else:
                            st.metric("Revenue Growth (YoY)", "N/A")

                    with i3:
                        if net_profit_latest is not None:
                            st.metric("Net Profit", f"₹{net_profit_latest/1e7:,.0f} Cr")
                        else:
                            st.metric("Net Profit", "N/A")

                    with i4:
                        if net_profit_growth is not None:
                            st.metric("Net Profit Growth (YoY)", f"{net_profit_growth:.2f}%")
                        else:
                            st.metric("Net Profit Growth (YoY)", "N/A")

                    i5, i6, i7, i8 = st.columns(4)

                    with i5:
                        if ebitda_margin is not None:
                            st.metric("EBITDA Margin", f"{ebitda_margin:.2f}%")
                        else:
                            st.metric("EBITDA Margin", "N/A")

                    with i6:
                        if operating_margin is not None:
                            st.metric("Operating Margin", f"{operating_margin:.2f}%")
                        else:
                            st.metric("Operating Margin", "N/A")

                    with i7:
                        if net_profit_margin is not None:
                            st.metric("Net Profit Margin", f"{net_profit_margin:.2f}%")
                        else:
                            st.metric("Net Profit Margin", "N/A")

                    with i8:
                        if eps_growth is not None:
                            st.metric("EPS Growth (YoY)", f"{eps_growth:.2f}%")
                        else:
                            st.metric("EPS Growth (YoY)", "N/A")

                    # ─────────────────────────────────────────
# AI INCOME STATEMENT COMMENTARY
# ─────────────────────────────────────────

                    is_notes = []

                    if revenue_growth is not None:
                        if revenue_growth > 15:
                            is_notes.append("✅ Revenue growth strong hai (>15% YoY).")
                        elif revenue_growth > 0:
                            is_notes.append("🟡 Revenue growth positive hai but moderate.")
                        else:
                            is_notes.append("🔴 Revenue de-grow ho raha hai YoY.")

                    if net_profit_margin is not None:
                        if net_profit_margin > 15:
                            is_notes.append("✅ Net Profit Margin healthy hai.")
                        elif net_profit_margin > 5:
                            is_notes.append("🟡 Net Profit Margin average range me hai.")
                        else:
                            is_notes.append("🔴 Net Profit Margin weak hai — cost structure check karo.")

                    if net_profit_growth is not None and revenue_growth is not None:
                        if net_profit_growth > revenue_growth:
                            is_notes.append("✅ Profit revenue se fast grow kar raha hai — operating leverage positive hai.")
                        elif net_profit_growth < 0 and revenue_growth > 0:
                            is_notes.append("⚠️ Revenue grow ho raha hai par profit gir raha hai — margins pressure me ho sakte hain.")

                    if is_notes:
                        for note in is_notes:
                            st.info(note)
                    else:
                        st.info("Income Statement analysis ke liye sufficient data available nahi hai.")

                else:
                    st.warning(
                        f"⚠️ {sym} ke liye Income Statement data available nahi hai."
                    )

                # ─────────────────────────────────────────
# CASH FLOW ANALYSIS
# ─────────────────────────────────────────

                st.markdown("---")
                st.subheader("💰 Cash Flow Analysis")

                cashflow_stmt = None

                try:
                    cashflow_stmt = ticker.cashflow
                except Exception:
                    cashflow_stmt = None

                if cashflow_stmt is not None and not cashflow_stmt.empty:

                    cf_df = cashflow_stmt.iloc[:, :4].copy()

                    cf_row_aliases = {
                        "Operating Cash Flow": [
                            "Operating Cash Flow",
                            "Cash Flow From Continuing Operating Activities"
                        ],
                        "Investing Cash Flow": [
                            "Investing Cash Flow",
                            "Cash Flow From Continuing Investing Activities"
                        ],
                        "Financing Cash Flow": [
                            "Financing Cash Flow",
                            "Cash Flow From Continuing Financing Activities"
                        ],
                        "Capital Expenditure": [
                            "Capital Expenditure"
                        ],
                        "Free Cash Flow": [
                            "Free Cash Flow"
                        ],
                        "Net Income": [
                            "Net Income",
                            "Net Income From Continuing Operations"
                        ]
                    }

                    cf_selected_rows = {}

                    for display_name, aliases in cf_row_aliases.items():
                        for alias in aliases:
                            if alias in cf_df.index:
                                cf_selected_rows[display_name] = cf_df.loc[alias]
                                break

                    if cf_selected_rows:

                        cf_display = pd.DataFrame(cf_selected_rows).T

                        # Raw INR → ₹ Crore
                        cf_display = cf_display / 1e7

                        cf_display.columns = [
                            str(col.year) if hasattr(col, "year") else str(col)
                            for col in cf_display.columns
                        ]

                        st.dataframe(
                            cf_display.round(2),
                            use_container_width="stretch"
                        )

                    else:

                        st.warning(
                            "Cash Flow ke required fields available nahi hain."
                        )

                    # ─────────────────────────────────────────
# CASH FLOW METRICS (latest + FCF trend)
# ─────────────────────────────────────────

                    def get_cf_value(names, col_idx=0):

                        for name in names:

                            if name in cashflow_stmt.index:

                                try:
                                    value = cashflow_stmt.loc[name].iloc[col_idx]
                                except Exception:
                                    value = None

                                if value is not None and pd.notna(value):
                                    return float(value)

                        return None


                    ocf_latest = get_cf_value(
                        ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"], 0
                    )
                    icf_latest = get_cf_value(
                        ["Investing Cash Flow", "Cash Flow From Continuing Investing Activities"], 0
                    )
                    fcf_activity_latest = get_cf_value(
                        ["Financing Cash Flow", "Cash Flow From Continuing Financing Activities"], 0
                    )
                    capex_latest = get_cf_value(["Capital Expenditure"], 0)

                    fcf_latest = get_cf_value(["Free Cash Flow"], 0)

                    # Agar Free Cash Flow row directly available nahi hai to manually calculate karo
                    if fcf_latest is None and ocf_latest is not None and capex_latest is not None:
                        fcf_latest = ocf_latest + capex_latest  # capex yfinance me negative hota hai

                    net_income_cf_latest = get_cf_value(
                        ["Net Income", "Net Income From Continuing Operations"], 0
                    )

                    st.markdown("### 📊 Cash Flow Metrics")

                    cf1, cf2, cf3, cf4 = st.columns(4)

                    with cf1:
                        if ocf_latest is not None:
                            st.metric("Operating Cash Flow", f"₹{ocf_latest/1e7:,.0f} Cr")
                        else:
                            st.metric("Operating Cash Flow", "N/A")

                    with cf2:
                        if icf_latest is not None:
                            st.metric("Investing Cash Flow", f"₹{icf_latest/1e7:,.0f} Cr")
                        else:
                            st.metric("Investing Cash Flow", "N/A")

                    with cf3:
                        if fcf_activity_latest is not None:
                            st.metric("Financing Cash Flow", f"₹{fcf_activity_latest/1e7:,.0f} Cr")
                        else:
                            st.metric("Financing Cash Flow", "N/A")

                    with cf4:
                        if fcf_latest is not None:
                            st.metric("Free Cash Flow", f"₹{fcf_latest/1e7:,.0f} Cr")
                        else:
                            st.metric("Free Cash Flow", "N/A")

                    # ─────────────────────────────────────────
# CFO vs NET PROFIT — EARNINGS QUALITY
# ─────────────────────────────────────────

                    st.markdown("### 🧪 Earnings Quality — CFO vs Net Profit")

                    if ocf_latest is not None and net_income_cf_latest not in (None, 0):

                        cfo_np_ratio = ocf_latest / net_income_cf_latest

                        eq1, eq2 = st.columns(2)

                        with eq1:
                            st.metric("Net Profit", f"₹{net_income_cf_latest/1e7:,.0f} Cr")

                        with eq2:
                            st.metric("CFO / Net Profit Ratio", f"{cfo_np_ratio:.2f}x")

                        if cfo_np_ratio >= 1:
                            st.success(
                                "✅ Earnings quality achhi hai — operating cash flow, net profit se zyada ya barabar hai."
                            )
                        elif cfo_np_ratio >= 0.7:
                            st.warning(
                                "🟡 Earnings quality moderate hai — CFO thoda net profit se kam hai, monitor karo."
                            )
                        else:
                            st.error(
                                "🔴 Earnings quality weak hai — net profit accounting-heavy ho sakta hai, actual cash generation kam hai."
                            )

                    else:
                        st.info(
                            "CFO vs Net Profit comparison ke liye sufficient data available nahi hai."
                        )

                    # ─────────────────────────────────────────
# FCF TREND (multi-year)
# ─────────────────────────────────────────

                    st.markdown("### 📈 FCF Trend")

                    fcf_row = None

                    for alias in ["Free Cash Flow"]:
                        if alias in cf_df.index:
                            fcf_row = cf_df.loc[alias]
                            break

                    if fcf_row is None:
                        ocf_row = None
                        capex_row = None

                        for alias in ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"]:
                            if alias in cf_df.index:
                                ocf_row = cf_df.loc[alias]
                                break

                        for alias in ["Capital Expenditure"]:
                            if alias in cf_df.index:
                                capex_row = cf_df.loc[alias]
                                break

                        if ocf_row is not None and capex_row is not None:
                            fcf_row = ocf_row + capex_row

                    if fcf_row is not None:

                        fcf_trend_df = (fcf_row / 1e7).round(2)

                        fcf_trend_df.index = [
                            str(col.year) if hasattr(col, "year") else str(col)
                            for col in fcf_trend_df.index
                        ]

                        fig_fcf = px.bar(
                            x=fcf_trend_df.index,
                            y=fcf_trend_df.values,
                            labels={"x": "Year", "y": "Free Cash Flow (₹ Cr)"},
                            title="Free Cash Flow Trend"
                        )

                        st.plotly_chart(
                            fig_fcf,
                            use_container_width="stretch",
                            key="fcf_trend_chart"
                        )
                        pdf_figs.append(("Free Cash Flow Trend", fig_fcf))

                        if len(fcf_trend_df.values) >= 2:
                            if fcf_trend_df.values[0] > fcf_trend_df.values[1]:
                                st.info("✅ FCF improve ho raha hai year-on-year.")
                            else:
                                st.warning("⚠️ FCF decline ho raha hai year-on-year — CapEx ya working capital check karo.")

                    else:
                        st.info(
                            "FCF Trend ke liye sufficient historical data available nahi hai."
                        )

                else:
                    st.warning(
                        f"⚠️ {sym} ke liye Cash Flow data available nahi hai."
                    )

                # ─────────────────────────────────────────
# DEBT TREND ANALYSIS
# ─────────────────────────────────────────

                st.markdown("---")
                st.subheader("📉 Debt Trend Analysis")

                if balance_sheet is not None and not balance_sheet.empty:

                    debt_row = None

                    for alias in ["Total Debt"]:
                        if alias in balance_sheet.index:
                            debt_row = balance_sheet.loc[alias]
                            break

                    if debt_row is not None:

                        debt_trend = (debt_row.iloc[:4] / 1e7).round(2)

                        debt_trend.index = [
                            str(col.year) if hasattr(col, "year") else str(col)
                            for col in debt_trend.index
                        ]

                        # Chronological order (oldest → newest) chart ke liye
                        debt_trend_sorted = debt_trend[::-1]

                        fig_debt = px.bar(
                            x=debt_trend_sorted.index,
                            y=debt_trend_sorted.values,
                            labels={"x": "Year", "y": "Total Debt (₹ Cr)"},
                            title="Total Debt Trend"
                        )

                        st.plotly_chart(
                            fig_debt,
                            use_container_width="stretch",
                            key="debt_trend_chart"
                        )
                        pdf_figs.append(("Total Debt Trend", fig_debt))

                        # ─────────────────────────────────────────
# DEBT GROWTH / REDUCTION (YoY)
# ─────────────────────────────────────────

                        debt_latest = debt_trend.iloc[0]
                        debt_prev = debt_trend.iloc[1] if len(debt_trend) > 1 else None

                        debt_growth = None

                        if debt_prev not in (None, 0):
                            debt_growth = ((debt_latest - debt_prev) / abs(debt_prev)) * 100

                        d1, d2, d3 = st.columns(3)

                        with d1:
                            st.metric("Total Debt (Latest)", f"₹{debt_latest:,.0f} Cr")

                        with d2:
                            if debt_growth is not None:
                                st.metric("Debt Growth (YoY)", f"{debt_growth:.2f}%")
                            else:
                                st.metric("Debt Growth (YoY)", "N/A")

                        with d3:
                            if debt_growth is not None:
                                if debt_growth < 0:
                                    st.metric("Debt Trend", "🟢 Reducing")
                                elif debt_growth < 10:
                                    st.metric("Debt Trend", "🟡 Stable")
                                else:
                                    st.metric("Debt Trend", "🔴 Rising")
                            else:
                                st.metric("Debt Trend", "N/A")

                        if debt_growth is not None:
                            if debt_growth < 0:
                                st.success(
                                    "✅ Company apna debt reduce kar rahi hai — deleveraging trend positive hai."
                                )
                            elif debt_growth < 10:
                                st.info(
                                    "🟡 Debt roughly stable hai, controlled range me."
                                )
                            else:
                                st.warning(
                                    "⚠️ Debt fast grow ho raha hai — leverage risk badh sakta hai, interest cost aur cash flow ke against check karo."
                                )

                    else:
                        st.info(
                            "Debt Trend ke liye Total Debt data available nahi hai."
                        )

                    # ─────────────────────────────────────────
# INTEREST COVERAGE RATIO
# ─────────────────────────────────────────

                    st.markdown("### 🛡️ Interest Coverage Ratio")

                    interest_expense = None
                    ebit_for_icr = None

                    if income_stmt is not None and not income_stmt.empty:

                        for alias in ["Interest Expense", "Interest Expense Non Operating"]:
                            if alias in income_stmt.index:
                                try:
                                    value = income_stmt.loc[alias].iloc[0]
                                    if pd.notna(value):
                                        interest_expense = float(value)
                                        break
                                except Exception:
                                    pass

                        for alias in ["EBIT"]:
                            if alias in income_stmt.index:
                                try:
                                    value = income_stmt.loc[alias].iloc[0]
                                    if pd.notna(value):
                                        ebit_for_icr = float(value)
                                        break
                                except Exception:
                                    pass

                    if ebit_for_icr is not None and interest_expense not in (None, 0):

                        interest_coverage = ebit_for_icr / abs(interest_expense)

                        st.metric("Interest Coverage Ratio", f"{interest_coverage:.2f}x")

                        if interest_coverage > 5:
                            st.success(
                                "✅ Interest obligations comfortably cover ho rahe hain — low default risk."
                            )
                        elif interest_coverage > 2:
                            st.warning(
                                "🟡 Interest coverage moderate hai — monitor karte raho."
                            )
                        else:
                            st.error(
                                "🔴 Interest coverage weak hai — debt servicing risk high ho sakta hai."
                            )

                    else:
                        st.info(
                            "Interest Coverage Ratio calculate karne ke liye sufficient data available nahi hai."
                        )

                else:
                    st.warning(
                        f"⚠️ {sym} ke liye Debt Trend data available nahi hai."
                    )

                # ─────────────────────────────────────────
# HISTORICAL FINANCIAL TRENDS
# ─────────────────────────────────────────

                st.markdown("---")
                st.subheader("📜 Historical Financial Trends")

                st.caption(
                    "Note: yfinance annual data typically 3-4 saal tak available hota hai (free tier). Jitna data mila hai, utna hi trend/CAGR yahan dikhaya ja raha hai."
                )

                def get_row_series(df, aliases):
                    if df is None or df.empty:
                        return None
                    for alias in aliases:
                        if alias in df.index:
                            return df.loc[alias]
                    return None

                revenue_series = get_row_series(income_stmt, ["Total Revenue"])
                net_profit_series = get_row_series(
                    income_stmt, ["Net Income", "Net Income Common Stockholders"]
                )
                eps_series = get_row_series(income_stmt, ["Diluted EPS", "Basic EPS"])
                ebit_series = get_row_series(income_stmt, ["EBIT"])

                total_debt_series = get_row_series(balance_sheet, ["Total Debt"])
                equity_series = get_row_series(
                    balance_sheet,
                    ["Stockholders Equity", "Total Equity Gross Minority Interest", "Common Stock Equity"]
                )
                total_assets_series = get_row_series(balance_sheet, ["Total Assets"])
                current_liab_series = get_row_series(balance_sheet, ["Current Liabilities"])

                fcf_series = get_row_series(cashflow_stmt, ["Free Cash Flow"])

                if fcf_series is None:
                    ocf_series = get_row_series(
                        cashflow_stmt,
                        ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"]
                    )
                    capex_series = get_row_series(cashflow_stmt, ["Capital Expenditure"])

                    if ocf_series is not None and capex_series is not None:
                        fcf_series = ocf_series + capex_series

                # ─────────────────────────────────────────
# ROE / ROCE PER YEAR (aligned by column date)
# ─────────────────────────────────────────

                roe_series = None

                if net_profit_series is not None and equity_series is not None:

                    aligned_years = [
                        c for c in net_profit_series.index if c in equity_series.index
                    ]

                    roe_values = {}

                    for c in aligned_years:
                        np_val = net_profit_series[c]
                        eq_val = equity_series[c]

                        if pd.notna(np_val) and pd.notna(eq_val) and eq_val != 0:
                            roe_values[c] = (np_val / eq_val) * 100

                    if roe_values:
                        roe_series = pd.Series(roe_values)

                roce_series = None

                if (
                    ebit_series is not None
                    and total_assets_series is not None
                    and current_liab_series is not None
                ):

                    aligned_years = [
                        c for c in ebit_series.index
                        if c in total_assets_series.index and c in current_liab_series.index
                    ]

                    roce_values = {}

                    for c in aligned_years:
                        ebit_val = ebit_series[c]
                        ta_val = total_assets_series[c]
                        cl_val = current_liab_series[c]

                        if pd.notna(ebit_val) and pd.notna(ta_val) and pd.notna(cl_val):
                            cap_employed = ta_val - cl_val

                            if cap_employed != 0:
                                roce_values[c] = (ebit_val / cap_employed) * 100

                    if roce_values:
                        roce_series = pd.Series(roce_values)

                # ─────────────────────────────────────────
# FORMAT SERIES FOR CHART/TABLE
# ─────────────────────────────────────────

                def format_year_series(series, divide_cr=False):

                    if series is None:
                        return None

                    s = series.copy().dropna()

                    if s.empty:
                        return None

                    if divide_cr:
                        s = s / 1e7

                    s = s.sort_index()

                    s.index = [
                        str(c.year) if hasattr(c, "year") else str(c)
                        for c in s.index
                    ]

                    return s

                trend_data = {
                    "Revenue (₹ Cr)": format_year_series(revenue_series, divide_cr=True),
                    "Net Profit (₹ Cr)": format_year_series(net_profit_series, divide_cr=True),
                    "EPS (₹)": format_year_series(eps_series, divide_cr=False),
                    "ROE (%)": format_year_series(roe_series, divide_cr=False),
                    "ROCE (%)": format_year_series(roce_series, divide_cr=False),
                    "Total Debt (₹ Cr)": format_year_series(total_debt_series, divide_cr=True),
                    "FCF (₹ Cr)": format_year_series(fcf_series, divide_cr=True),
                }

                available_metrics = {
                    k: v for k, v in trend_data.items()
                    if v is not None and len(v) >= 2
                }

                if available_metrics:

                    metric_choice = st.selectbox(
                        "Metric select karo",
                        list(available_metrics.keys()),
                        key="hist_trend_metric"
                    )

                    chosen_series = available_metrics[metric_choice]

                    fig_trend = px.line(
                        x=chosen_series.index,
                        y=chosen_series.values,
                        markers=True,
                        labels={"x": "Year", "y": metric_choice},
                        title=f"{metric_choice} — Historical Trend"
                    )

                    st.plotly_chart(
                        fig_trend,
                        use_container_width="stretch",
                        key="historical_trend_chart"
                    )
                    pdf_figs.append((f"{metric_choice} Trend", fig_trend))

                    # CAGR (oldest vs newest available data point)
                    start_value = chosen_series.iloc[0]
                    end_value = chosen_series.iloc[-1]
                    n_years = len(chosen_series) - 1

                    cagr = None

                    if n_years > 0 and start_value not in (None, 0) and start_value > 0 and end_value > 0:
                        cagr = ((end_value / start_value) ** (1 / n_years) - 1) * 100

                    latest_yoy = None

                    if len(chosen_series) >= 2:
                        prev_value = chosen_series.iloc[-2]

                        if prev_value not in (None, 0):
                            latest_yoy = ((end_value - prev_value) / abs(prev_value)) * 100

                    t1, t2, t3 = st.columns(3)

                    with t1:
                        st.metric(f"{metric_choice} — Latest", f"{end_value:,.2f}")

                    with t2:
                        if cagr is not None:
                            st.metric(f"CAGR ({n_years}Y)", f"{cagr:.2f}%")
                        else:
                            st.metric(f"CAGR ({n_years}Y)", "N/A")

                    with t3:
                        if latest_yoy is not None:
                            st.metric("Latest YoY Growth", f"{latest_yoy:.2f}%")
                        else:
                            st.metric("Latest YoY Growth", "N/A")

                    # ─────────────────────────────────────────
# ALL METRICS — CAGR SUMMARY TABLE
# ─────────────────────────────────────────

                    st.markdown("### 📋 All Metrics — CAGR Summary")

                    summary_rows = []

                    for name, series in available_metrics.items():

                        s_val = series.iloc[0]
                        e_val = series.iloc[-1]
                        yrs = len(series) - 1

                        row_cagr = None

                        if yrs > 0 and s_val not in (None, 0) and s_val > 0 and e_val > 0:
                            row_cagr = ((e_val / s_val) ** (1 / yrs) - 1) * 100

                        summary_rows.append({
                            "Metric": name,
                            "Oldest": round(s_val, 2),
                            "Latest": round(e_val, 2),
                            "CAGR": f"{row_cagr:.2f}%" if row_cagr is not None else "N/A"
                        })

                    summary_df = pd.DataFrame(summary_rows)

                    st.dataframe(
                        summary_df,
                        use_container_width="stretch"
                    )

                    positive_cagr_count = sum(
                        1 for row in summary_rows
                        if row["CAGR"] != "N/A" and float(row["CAGR"].replace("%", "")) > 0
                    )

                    if positive_cagr_count >= len(summary_rows) * 0.6:
                        st.success(
                            "✅ Zyadatar fundamentals me positive long-term growth trend hai."
                        )
                    else:
                        st.warning(
                            "⚠️ Fundamentals ka growth trend mixed/weak hai — detailed analysis karo."
                        )

                else:
                    st.info(
                        "Historical Financial Trends ke liye sufficient multi-year data available nahi hai."
                    )

                # ─────────────────────────────────────────
# VALUATION ENGINE
# ─────────────────────────────────────────

                st.markdown("---")
                st.subheader("💹 Valuation Engine")

                enterprise_value = None
                ev_ebitda = None
                peg_ratio = None
                dividend_yield = None
                forward_pe = None

                try:
                    enterprise_value = ticker.info.get("enterpriseValue")
                    ev_ebitda = ticker.info.get("enterpriseToEbitda")
                    peg_ratio = ticker.info.get("pegRatio")
                    dividend_yield = ticker.info.get("dividendYield")
                    forward_pe = ticker.info.get("forwardPE")
                except Exception:
                    pass

                # Manual PEG fallback: P/E ÷ Net Profit Growth rate
                if peg_ratio is None and pe_ratio is not None:
                    try:
                        if net_profit_growth not in (None, 0) and net_profit_growth > 0:
                            peg_ratio = pe_ratio / net_profit_growth
                    except NameError:
                        peg_ratio = None

                v1, v2, v3, v4, v5 = st.columns(5)

                with v1:
                    if pe_ratio is not None:
                        st.metric("P/E (Trailing)", f"{pe_ratio:.2f}x")
                    else:
                        st.metric("P/E (Trailing)", "N/A")

                with v2:
                    if pb_ratio is not None:
                        st.metric("P/B", f"{pb_ratio:.2f}x")
                    else:
                        st.metric("P/B", "N/A")

                with v3:
                    if ev_ebitda is not None:
                        st.metric("EV/EBITDA", f"{ev_ebitda:.2f}x")
                    else:
                        st.metric("EV/EBITDA", "N/A")

                with v4:
                    if peg_ratio is not None:
                        st.metric("PEG Ratio", f"{peg_ratio:.2f}")
                    else:
                        st.metric("PEG Ratio", "N/A")

                with v5:
                    if dividend_yield is not None:

                        # yfinance kabhi fraction (0.0049) deta hai, kabhi already-percent (0.49) —
                        # dono interpretation try karke jo plausible range (0-20%) me aaye wahi use karo
                        dy_as_fraction = dividend_yield * 100
                        dy_as_percent = dividend_yield

                        if 0 <= dy_as_fraction <= 20:
                            dy_display = dy_as_fraction
                        elif 0 <= dy_as_percent <= 20:
                            dy_display = dy_as_percent
                        else:
                            dy_display = None

                        if dy_display is not None:
                            st.metric("Dividend Yield", f"{dy_display:.2f}%")
                        else:
                            st.metric("Dividend Yield", "N/A")
                    else:
                        st.metric("Dividend Yield", "N/A")
                # ─────────────────────────────────────────
# AI VALUATION VERDICT (absolute thresholds)
# ─────────────────────────────────────────

                val_notes = []

                if pe_ratio is not None:
                    if pe_ratio < 15:
                        val_notes.append("✅ P/E relatively low hai — value zone ho sakta hai (ya market ko growth ka doubt hai, dono check karo).")
                    elif pe_ratio > 40:
                        val_notes.append("⚠️ P/E high hai — market future growth expectations already price-in kar chuka hai, risk zyada hai.")

                if peg_ratio is not None:
                    if peg_ratio < 1:
                        val_notes.append("✅ PEG < 1 — growth ke hisab se stock undervalued lag raha hai.")
                    elif peg_ratio > 2:
                        val_notes.append("⚠️ PEG > 2 — growth ke comparison me valuation stretched hai.")

                if val_notes:
                    for note in val_notes:
                        st.info(note)
                else:
                    st.info("Valuation verdict ke liye sufficient data available nahi hai.")

                # ─────────────────────────────────────────
# HISTORICAL VALUATION RANGE (approx, within selected period)
# ─────────────────────────────────────────

                st.markdown("### 📊 Historical Valuation Range")

                if eps is not None and eps != 0:

                    hist_pe_series = (df["Close"] / eps).dropna()

                    if not hist_pe_series.empty:

                        pe_min = hist_pe_series.min()
                        pe_max = hist_pe_series.max()
                        pe_current = hist_pe_series.iloc[-1]
                        pe_avg = hist_pe_series.mean()

                        hp1, hp2, hp3, hp4 = st.columns(4)

                        with hp1:
                            st.metric("Period Low P/E", f"{pe_min:.2f}x")

                        with hp2:
                            st.metric("Period Avg P/E", f"{pe_avg:.2f}x")

                        with hp3:
                            st.metric("Period High P/E", f"{pe_max:.2f}x")

                        with hp4:
                            st.metric("Current P/E", f"{pe_current:.2f}x")

                        fig_pe_range = go.Figure()

                        fig_pe_range.add_trace(go.Scatter(
                            x=hist_pe_series.index,
                            y=hist_pe_series.values,
                            mode="lines",
                            name="Approx P/E"
                        ))

                        fig_pe_range.add_hline(
                            y=pe_avg,
                            line_dash="dash",
                            annotation_text="Average P/E"
                        )

                        fig_pe_range.update_layout(
                            title="P/E Trend — Selected Period (approx.)",
                            xaxis_title="Date",
                            yaxis_title="P/E"
                        )

                        st.plotly_chart(
                            fig_pe_range,
                            use_container_width="stretch",
                            key="pe_range_chart"
                        )
                        pdf_figs.append(("P/E Trend", fig_pe_range))

                        st.caption(
                            "Note: Ye approximate P/E hai — trailing EPS ko constant maan ke calculate kiya gaya hai "
                            "(quarterly EPS updates account nahi kiye gaye). Directional trend ke liye useful hai, exact historical P/E ke liye nahi."
                        )

                        if pe_max != pe_min:
                            pe_position_pct = ((pe_current - pe_min) / (pe_max - pe_min)) * 100
                        else:
                            pe_position_pct = 50

                        if pe_position_pct < 30:
                            st.success(
                                f"✅ Stock apni {period} range ke lower zone me trade kar raha hai (range ke {pe_position_pct:.0f}% pe)."
                            )
                        elif pe_position_pct < 70:
                            st.info(
                                f"🟡 Stock apni {period} range ke beech me trade kar raha hai (range ke {pe_position_pct:.0f}% pe)."
                            )
                        else:
                            st.warning(
                                f"⚠️ Stock apni {period} range ke top ke paas trade kar raha hai (range ke {pe_position_pct:.0f}% pe) — valuation stretched ho sakta hai."
                            )

                    else:
                        st.info("Historical P/E range calculate nahi ho paya.")

                else:
                    st.info("EPS available nahi hai, historical valuation range calculate nahi ho sakta.")

                # ─────────────────────────────────────────
# SECTOR PEER COMPARISON
# ─────────────────────────────────────────

                st.markdown("### 🏢 Sector Peer Comparison")

                sector_peer_map = {
                    "RELIANCE": ["ONGC", "IOC", "BPCL"],
                    "TCS": ["INFY", "WIPRO", "HCLTECH"],
                    "INFY": ["TCS", "WIPRO", "HCLTECH"],
                    "WIPRO": ["TCS", "INFY", "HCLTECH"],
                    "HCLTECH": ["TCS", "INFY", "WIPRO"],
                    "HDFCBANK": ["ICICIBANK", "KOTAKBANK", "SBIN"],
                    "ICICIBANK": ["HDFCBANK", "KOTAKBANK", "SBIN"],
                    "SBIN": ["HDFCBANK", "ICICIBANK", "KOTAKBANK"],
                    "KOTAKBANK": ["HDFCBANK", "ICICIBANK", "SBIN"],
                    "TATAMOTORS": ["MARUTI", "M&M", "EICHERMOT"],
                    "MARUTI": ["TATAMOTORS", "M&M", "EICHERMOT"],
                    "SUNPHARMA": ["DRREDDY", "CIPLA", "DIVISLAB"],
                    "DRREDDY": ["SUNPHARMA", "CIPLA", "DIVISLAB"],
                    "ITC": ["HINDUNILVR", "NESTLEIND", "BRITANNIA"],
                    "HINDUNILVR": ["ITC", "NESTLEIND", "BRITANNIA"],
                }

                base_symbol = sym.replace(".NS", "").upper()

                peer_list = sector_peer_map.get(base_symbol)

                

                def get_full_fundamentals(ticker_symbol):

                    result = {
                        "P/E": None,
                        "P/B": None,
                        "ROE (%)": None,
                        "ROCE (%)": None,
                        "Debt/Equity": None,
                        "Net Profit Margin (%)": None,
                        "Revenue Growth (%)": None,
                        "EPS Growth (%)": None,
                        "FCF (₹ Cr)": None,
                    }

                    try:
                        t = yf.Ticker(ticker_symbol)
                        info = t.info

                        result["P/E"] = info.get("trailingPE")
                        result["P/B"] = info.get("priceToBook")

                        roe_raw = info.get("returnOnEquity")
                        if roe_raw is not None:
                            result["ROE (%)"] = roe_raw * 100

                        de_raw = info.get("debtToEquity")
                        if de_raw is not None:
                            result["Debt/Equity"] = de_raw / 100

                        fin = t.financials
                        bs = t.balance_sheet
                        cf = t.cashflow

                        net_income = None
                        revenue_latest_p = None
                        revenue_prev_p = None
                        ebit_p = None
                        eps_latest_p = None
                        eps_prev_p = None

                        if fin is not None and not fin.empty:

                            for alias in ["Net Income", "Net Income Common Stockholders"]:
                                if alias in fin.index:
                                    net_income = fin.loc[alias].iloc[0]
                                    break

                            if "Total Revenue" in fin.index:
                                rev_row = fin.loc["Total Revenue"]
                                if len(rev_row) >= 1:
                                    revenue_latest_p = rev_row.iloc[0]
                                if len(rev_row) >= 2:
                                    revenue_prev_p = rev_row.iloc[1]

                            if "EBIT" in fin.index:
                                ebit_p = fin.loc["EBIT"].iloc[0]

                            for alias in ["Diluted EPS", "Basic EPS"]:
                                if alias in fin.index:
                                    eps_row = fin.loc[alias]
                                    if len(eps_row) >= 1:
                                        eps_latest_p = eps_row.iloc[0]
                                    if len(eps_row) >= 2:
                                        eps_prev_p = eps_row.iloc[1]
                                    break

                        if (
                            revenue_latest_p is not None and pd.notna(revenue_latest_p)
                            and revenue_prev_p not in (None, 0) and pd.notna(revenue_prev_p)
                        ):
                            result["Revenue Growth (%)"] = (
                                (revenue_latest_p - revenue_prev_p) / abs(revenue_prev_p)
                            ) * 100

                        if (
                            eps_latest_p is not None and pd.notna(eps_latest_p)
                            and eps_prev_p not in (None, 0) and pd.notna(eps_prev_p)
                        ):
                            result["EPS Growth (%)"] = (
                                (eps_latest_p - eps_prev_p) / abs(eps_prev_p)
                            ) * 100

                        if (
                            net_income is not None and pd.notna(net_income)
                            and revenue_latest_p not in (None, 0) and pd.notna(revenue_latest_p)
                        ):
                            result["Net Profit Margin (%)"] = (net_income / revenue_latest_p) * 100

                        if bs is not None and not bs.empty and ebit_p is not None and pd.notna(ebit_p):

                            total_assets_p = None
                            current_liab_p = None

                            if "Total Assets" in bs.index:
                                total_assets_p = bs.loc["Total Assets"].iloc[0]

                            if "Current Liabilities" in bs.index:
                                current_liab_p = bs.loc["Current Liabilities"].iloc[0]

                            if (
                                total_assets_p is not None and pd.notna(total_assets_p)
                                and current_liab_p is not None and pd.notna(current_liab_p)
                            ):
                                cap_employed_p = total_assets_p - current_liab_p

                                if cap_employed_p != 0:
                                    result["ROCE (%)"] = (ebit_p / cap_employed_p) * 100

                        if result["ROE (%)"] is None and net_income is not None and bs is not None and not bs.empty:

                            equity_p = None

                            for alias in ["Stockholders Equity", "Total Equity Gross Minority Interest", "Common Stock Equity"]:
                                if alias in bs.index:
                                    equity_p = bs.loc[alias].iloc[0]
                                    break

                            if equity_p not in (None, 0) and pd.notna(net_income) and pd.notna(equity_p):
                                result["ROE (%)"] = (net_income / equity_p) * 100

                        if cf is not None and not cf.empty:

                            fcf_val = None

                            if "Free Cash Flow" in cf.index:
                                fcf_val = cf.loc["Free Cash Flow"].iloc[0]
                            else:
                                ocf_val = None
                                capex_val = None

                                for alias in ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"]:
                                    if alias in cf.index:
                                        ocf_val = cf.loc[alias].iloc[0]
                                        break

                                if "Capital Expenditure" in cf.index:
                                    capex_val = cf.loc["Capital Expenditure"].iloc[0]

                                if ocf_val is not None and capex_val is not None and pd.notna(ocf_val) and pd.notna(capex_val):
                                    fcf_val = ocf_val + capex_val

                            if fcf_val is not None and pd.notna(fcf_val):
                                result["FCF (₹ Cr)"] = fcf_val / 1e7

                    except Exception:
                        pass

                    return result


                if peer_list:

                    peer_symbols = [f"{base_symbol}.NS"] + [f"{p}.NS" for p in peer_list]
                    peer_names = [base_symbol] + peer_list

                    peer_comparison_rows = []

                    with st.spinner("Peers ka fundamental data fetch ho raha hai..."):

                        for p_name, p_ticker_sym in zip(peer_names, peer_symbols):

                            fundamentals = get_full_fundamentals(p_ticker_sym)

                            row = {"Stock": p_name}

                            for key, value in fundamentals.items():
                                row[key] = round(value, 2) if value is not None else "N/A"

                            peer_comparison_rows.append(row)

                    peer_comparison_df = pd.DataFrame(peer_comparison_rows)

                    st.dataframe(
                        peer_comparison_df,
                        use_container_width="stretch",
                        hide_index=True
                    )

                    csv_peer = peer_comparison_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "📥 Peer Comparison CSV Download",
                        csv_peer,
                        "peer_comparison.csv",
                        "text/csv",
                        key="peer_comparison_csv"
                    )

                    peer_pe_numeric = pd.to_numeric(peer_comparison_df.iloc[1:]["P/E"], errors="coerce").dropna()
                    peer_roe_numeric = pd.to_numeric(peer_comparison_df.iloc[1:]["ROE (%)"], errors="coerce").dropna()

                    base_pe_val = peer_comparison_df.iloc[0]["P/E"]
                    base_roe_val = peer_comparison_df.iloc[0]["ROE (%)"]

                    peer_verdict_notes = []

                    if not peer_pe_numeric.empty and base_pe_val != "N/A":

                        sector_avg_pe_full = peer_pe_numeric.mean()

                        if base_pe_val < sector_avg_pe_full * 0.85:
                            peer_verdict_notes.append(f"✅ {base_symbol} apne peers ke comparison me P/E discount pe trade kar raha hai.")
                        elif base_pe_val > sector_avg_pe_full * 1.15:
                            peer_verdict_notes.append(f"⚠️ {base_symbol} apne peers ke comparison me P/E premium pe trade kar raha hai.")
                        else:
                            peer_verdict_notes.append(f"🟡 {base_symbol} apne peers ke roughly in-line P/E pe trade kar raha hai.")

                    if not peer_roe_numeric.empty and base_roe_val != "N/A":

                        sector_avg_roe_full = peer_roe_numeric.mean()

                        if base_roe_val > sector_avg_roe_full * 1.1:
                            peer_verdict_notes.append(f"✅ {base_symbol} ka ROE peers ke average se better hai — capital efficiency strong.")
                        elif base_roe_val < sector_avg_roe_full * 0.9:
                            peer_verdict_notes.append(f"⚠️ {base_symbol} ka ROE peers ke average se weak hai.")
                        else:
                            peer_verdict_notes.append(f"🟡 {base_symbol} ka ROE peers ke roughly in-line hai.")

                    for note in peer_verdict_notes:
                        if note.startswith("✅"):
                            st.success(note)
                        elif note.startswith("🟡"):
                            st.info(note)
                        else:
                            st.warning(note)

                else:
                    st.info(
                        f"{base_symbol} ke liye abhi peer mapping available nahi hai — sector comparison skip ho raha hai."
                    )

                # ─────────────────────────────────────────
# RISK ENGINE (STOCK-LEVEL)
# ─────────────────────────────────────────

                st.markdown("---")
                st.subheader("⚠️ Risk Engine")

                RISK_FREE_RATE = 0.065  # India ~10Y G-Sec assumption, annualized

                st.caption(
                    f"Risk-free rate assumption: {RISK_FREE_RATE*100:.1f}% (India 10Y G-Sec approx.) — "
                    "Sharpe/Sortino calculations is par based hain."
                )

                @st.cache_data(ttl=3600)
                def get_nifty_data(period):
                    try:
                        nifty = yf.Ticker("^NSEI").history(period=period)
                        return nifty
                    except Exception:
                        return None

                stock_returns = df["Close"].pct_change().dropna()

                if len(stock_returns) < 20:

                    st.info(
                        "Risk metrics calculate karne ke liye sufficient data available nahi hai. Longer period try karo."
                    )

                else:

                    # ─────────────────────────────────────────
# VOLATILITY (annualized)
# ─────────────────────────────────────────

                    daily_std = stock_returns.std()
                    annualized_volatility = daily_std * np.sqrt(252) * 100

                    # ─────────────────────────────────────────
# MAX DRAWDOWN
# ─────────────────────────────────────────

                    cum_returns = (1 + stock_returns).cumprod()
                    running_max = cum_returns.cummax()
                    drawdown_series = (cum_returns / running_max) - 1
                    stock_max_drawdown = drawdown_series.min() * 100

                    # ─────────────────────────────────────────
# SHARPE RATIO (annualized)
# ─────────────────────────────────────────

                    daily_rf = RISK_FREE_RATE / 252
                    excess_returns = stock_returns - daily_rf

                    if daily_std != 0:
                        sharpe_ratio = (excess_returns.mean() / daily_std) * np.sqrt(252)
                    else:
                        sharpe_ratio = None

                    # ─────────────────────────────────────────
# SORTINO RATIO (downside deviation based)
# ─────────────────────────────────────────

                    downside_returns = excess_returns[excess_returns < 0]

                    if len(downside_returns) > 0 and downside_returns.std() != 0:
                        downside_deviation = downside_returns.std()
                        sortino_ratio = (excess_returns.mean() / downside_deviation) * np.sqrt(252)
                        annualized_downside_risk = downside_deviation * np.sqrt(252) * 100
                    else:
                        sortino_ratio = None
                        annualized_downside_risk = None

                    # ─────────────────────────────────────────
# ATR-BASED VOLATILITY
# ─────────────────────────────────────────

                    high_low = df["High"] - df["Low"]
                    high_close = (df["High"] - df["Close"].shift()).abs()
                    low_close = (df["Low"] - df["Close"].shift()).abs()

                    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
                    atr_14 = true_range.rolling(14).mean()

                    latest_atr = atr_14.iloc[-1] if pd.notna(atr_14.iloc[-1]) else None
                    latest_close_price = df["Close"].iloc[-1]

                    if latest_atr is not None and latest_close_price != 0:
                        atr_pct = (latest_atr / latest_close_price) * 100
                    else:
                        atr_pct = None

                    # ─────────────────────────────────────────
# BETA + CORRELATION (vs NIFTY)
# ─────────────────────────────────────────

                    nifty_data = get_nifty_data(period)

                    stock_beta = None
                    stock_correlation = None

                    if nifty_data is not None and not nifty_data.empty:

                        nifty_returns = nifty_data["Close"].pct_change().dropna()

                        aligned = pd.concat(
                            [stock_returns, nifty_returns],
                            axis=1,
                            join="inner"
                        )
                        aligned.columns = ["stock", "nifty"]
                        aligned = aligned.dropna()

                        if len(aligned) > 20:

                            covariance = aligned["stock"].cov(aligned["nifty"])
                            nifty_variance = aligned["nifty"].var()

                            if nifty_variance != 0:
                                stock_beta = covariance / nifty_variance

                            stock_correlation = aligned["stock"].corr(aligned["nifty"])

                    # ─────────────────────────────────────────
# DISPLAY — RISK METRICS
# ─────────────────────────────────────────

                    r1, r2, r3, r4 = st.columns(4)

                    with r1:
                        st.metric("Volatility (Annualized)", f"{annualized_volatility:.2f}%")

                    with r2:
                        st.metric("Max Drawdown", f"{stock_max_drawdown:.2f}%")

                    with r3:
                        if sharpe_ratio is not None:
                            st.metric("Sharpe Ratio", f"{sharpe_ratio:.2f}")
                        else:
                            st.metric("Sharpe Ratio", "N/A")

                    with r4:
                        if sortino_ratio is not None:
                            st.metric("Sortino Ratio", f"{sortino_ratio:.2f}")
                        else:
                            st.metric("Sortino Ratio", "N/A")

                    r5, r6, r7, r8 = st.columns(4)

                    with r5:
                        if atr_pct is not None:
                            st.metric("ATR (14) % of Price", f"{atr_pct:.2f}%")
                        else:
                            st.metric("ATR (14) % of Price", "N/A")

                    with r6:
                        if stock_beta is not None:
                            st.metric("Beta (vs NIFTY)", f"{stock_beta:.2f}")
                        else:
                            st.metric("Beta (vs NIFTY)", "N/A")

                    with r7:
                        if stock_correlation is not None:
                            st.metric("Correlation (vs NIFTY)", f"{stock_correlation:.2f}")
                        else:
                            st.metric("Correlation (vs NIFTY)", "N/A")

                    with r8:
                        if annualized_downside_risk is not None:
                            st.metric("Downside Risk (Annualized)", f"{annualized_downside_risk:.2f}%")
                        else:
                            st.metric("Downside Risk (Annualized)", "N/A")

                    # ─────────────────────────────────────────
# DRAWDOWN CHART
# ─────────────────────────────────────────

                    st.markdown("### 📉 Drawdown Chart")

                    fig_dd = go.Figure()

                    fig_dd.add_trace(go.Scatter(
                        x=drawdown_series.index,
                        y=drawdown_series.values * 100,
                        mode="lines",
                        fill="tozeroy",
                        name="Drawdown %"
                    ))

                    fig_dd.update_layout(
                        title=f"Drawdown — {period} Period",
                        xaxis_title="Date",
                        yaxis_title="Drawdown (%)"
                    )

                    st.plotly_chart(
                        fig_dd,
                        use_container_width="stretch",
                        key="stock_drawdown_chart"
                    )
                    pdf_figs.append(("Drawdown", fig_dd))

                    # ─────────────────────────────────────────
# AI RISK VERDICT
# ─────────────────────────────────────────

                    risk_notes = []

                    if annualized_volatility > 40:
                        risk_notes.append("🔴 Volatility high hai (>40% annualized) — price swings zyada hain.")
                    elif annualized_volatility > 25:
                        risk_notes.append("🟡 Volatility moderate hai.")
                    else:
                        risk_notes.append("✅ Volatility relatively low hai — stable price movement.")

                    if stock_beta is not None:
                        if stock_beta > 1.2:
                            risk_notes.append(f"🔴 Beta {stock_beta:.2f} — market se zyada volatile hai (high-beta stock).")
                        elif stock_beta < 0.8:
                            risk_notes.append(f"✅ Beta {stock_beta:.2f} — market se kam volatile hai (defensive stock).")
                        else:
                            risk_notes.append(f"🟡 Beta {stock_beta:.2f} — roughly market ke saath move karta hai.")

                    if stock_max_drawdown < -30:
                        risk_notes.append("🔴 Max Drawdown severe hai (>30% fall dekha gaya hai is period me).")
                    elif stock_max_drawdown < -15:
                        risk_notes.append("🟡 Max Drawdown moderate hai.")

                    if sharpe_ratio is not None:
                        if sharpe_ratio > 1:
                            risk_notes.append(f"✅ Sharpe Ratio {sharpe_ratio:.2f} — risk ke against achha risk-adjusted return.")
                        elif sharpe_ratio < 0:
                            risk_notes.append(f"🔴 Sharpe Ratio negative ({sharpe_ratio:.2f}) — risk-free rate se bhi kam return mila is period me.")

                    for note in risk_notes:
                        if note.startswith("✅"):
                            st.success(note)
                        elif note.startswith("🟡"):
                            st.info(note)
                        else:
                            st.warning(note)

                # ─────────────────────────────────────────
# MULTI-FACTOR ENGINE
# ─────────────────────────────────────────

                st.markdown("---")
                st.subheader("🧬 Multi-Factor Engine")

                st.caption(
                    "Roadmap weights: Quality 25% • Growth 20% • Valuation 20% • Momentum 15% • Risk 10% • Cash Flow 10%. "
                    "Ye weights abhi historical validation se prove nahi hue — starting framework hai."
                )

                def score_from_thresholds(value, thresholds, reverse=False):
                    """
                    thresholds: list of (cutoff, score) pairs, sorted best-to-worst by cutoff logic.
                    reverse=True → lower value = better (jaise P/E, Volatility).
                    """
                    if value is None:
                        return None

                    if reverse:
                        for cutoff, score in thresholds:
                            if value <= cutoff:
                                return score
                        return thresholds[-1][1]
                    else:
                        for cutoff, score in thresholds:
                            if value >= cutoff:
                                return score
                        return thresholds[-1][1]


                # ─────────────────────────────────────────
# QUALITY SCORE (25%) — ROE, ROCE, Net Profit Margin
# ─────────────────────────────────────────

                quality_components = []

                if roe is not None:
                    quality_components.append(
                        score_from_thresholds(roe * 100, [(20, 100), (15, 80), (10, 60), (5, 40), (0, 20)])
                    )

                if roce is not None:
                    quality_components.append(
                        score_from_thresholds(roce, [(20, 100), (15, 80), (10, 60), (5, 40), (0, 20)])
                    )

                try:
                    if net_profit_margin is not None:
                        quality_components.append(
                            score_from_thresholds(net_profit_margin, [(15, 100), (10, 80), (5, 60), (2, 40), (0, 20)])
                        )
                except NameError:
                    pass

                quality_score = (
                    sum(quality_components) / len(quality_components)
                    if quality_components else None
                )

                # ─────────────────────────────────────────
# GROWTH SCORE (20%) — Revenue Growth, Net Profit Growth (YoY)
# ─────────────────────────────────────────

                growth_components = []

                try:
                    if revenue_growth is not None:
                        growth_components.append(
                            score_from_thresholds(revenue_growth, [(20, 100), (12, 80), (5, 60), (0, 40), (-100, 20)])
                        )
                    if net_profit_growth is not None:
                        growth_components.append(
                            score_from_thresholds(net_profit_growth, [(20, 100), (12, 80), (5, 60), (0, 40), (-100, 20)])
                        )
                except NameError:
                    pass

                growth_score = (
                    sum(growth_components) / len(growth_components)
                    if growth_components else None
                )

                # ─────────────────────────────────────────
# VALUATION SCORE (20%) — P/E (lower better), PEG (lower better)
# ─────────────────────────────────────────

                valuation_components = []

                if pe_ratio is not None and pe_ratio > 0:
                    valuation_components.append(
                        score_from_thresholds(pe_ratio, [(15, 100), (25, 80), (35, 60), (50, 40), (9999, 20)], reverse=True)
                    )

                try:
                    if peg_ratio is not None and peg_ratio > 0:
                        valuation_components.append(
                            score_from_thresholds(peg_ratio, [(1, 100), (1.5, 80), (2, 60), (3, 40), (9999, 20)], reverse=True)
                        )
                except NameError:
                    pass

                valuation_score = (
                    sum(valuation_components) / len(valuation_components)
                    if valuation_components else None
                )

                # ─────────────────────────────────────────
# MOMENTUM SCORE (15%) — RSI, MACD, Price vs SMA_50
# ─────────────────────────────────────────

                momentum_components = []

                try:
                    if pd.notna(latest["RSI"]):
                        rsi_val_mf = latest["RSI"]
                        if 40 <= rsi_val_mf <= 60:
                            momentum_components.append(70)
                        elif 30 <= rsi_val_mf < 40 or 60 < rsi_val_mf <= 70:
                            momentum_components.append(55)
                        elif rsi_val_mf < 30:
                            momentum_components.append(85)  # oversold, potential bounce
                        else:
                            momentum_components.append(30)  # overbought
                except Exception:
                    pass

                try:
                    if pd.notna(latest["MACD"]) and pd.notna(latest["MACD_Signal"]):
                        if latest["MACD"] > latest["MACD_Signal"]:
                            momentum_components.append(75)
                        else:
                            momentum_components.append(35)
                except Exception:
                    pass

                try:
                    if pd.notna(latest["SMA_50"]) and latest["SMA_50"] != 0:
                        if latest["Close"] > latest["SMA_50"]:
                            momentum_components.append(70)
                        else:
                            momentum_components.append(30)
                except Exception:
                    pass

                momentum_score = (
                    sum(momentum_components) / len(momentum_components)
                    if momentum_components else None
                )

                # ─────────────────────────────────────────
# RISK SCORE (10%) — Sharpe Ratio, Volatility (lower vol better)
# ─────────────────────────────────────────

                risk_components = []

                try:
                    if sharpe_ratio is not None:
                        risk_components.append(
                            score_from_thresholds(sharpe_ratio, [(1.5, 100), (1, 80), (0.5, 60), (0, 40), (-100, 20)])
                        )
                    if annualized_volatility is not None:
                        risk_components.append(
                            score_from_thresholds(annualized_volatility, [(20, 100), (30, 80), (40, 60), (55, 40), (9999, 20)], reverse=True)
                        )
                except NameError:
                    pass

                risk_score = (
                    sum(risk_components) / len(risk_components)
                    if risk_components else None
                )

                # ─────────────────────────────────────────
# CASH FLOW SCORE (10%) — CFO / Net Profit Ratio (Earnings Quality)
# ─────────────────────────────────────────

                cashflow_components = []

                try:
                    if cfo_np_ratio is not None:
                        cashflow_components.append(
                            score_from_thresholds(cfo_np_ratio, [(1.2, 100), (1, 80), (0.8, 60), (0.5, 40), (0, 20)])
                        )
                except NameError:
                    pass

                cashflow_score = (
                    sum(cashflow_components) / len(cashflow_components)
                    if cashflow_components else None
                )

                # ─────────────────────────────────────────
# COMPOSITE WEIGHTED SCORE (missing factors ka weight redistribute hota hai)
# ─────────────────────────────────────────

                factor_weights = {
                    "Quality": (quality_score, 0.25),
                    "Growth": (growth_score, 0.20),
                    "Valuation": (valuation_score, 0.20),
                    "Momentum": (momentum_score, 0.15),
                    "Risk": (risk_score, 0.10),
                    "Cash Flow": (cashflow_score, 0.10),
                }

                available_factor_weight = sum(
                    weight for score, weight in factor_weights.values() if score is not None
                )

                if available_factor_weight > 0:

                    composite_score = sum(
                        score * weight for score, weight in factor_weights.values() if score is not None
                    ) / available_factor_weight

                else:
                    composite_score = None

                # ─────────────────────────────────────────
# DISPLAY
# ─────────────────────────────────────────

                if composite_score is not None:

                    mf1, mf2 = st.columns([1, 2])

                    with mf1:
                        st.metric("Composite Score", f"{composite_score:.1f} / 100")

                        if composite_score >= 80:
                            grade = "A — Excellent"
                        elif composite_score >= 65:
                            grade = "B — Good"
                        elif composite_score >= 50:
                            grade = "C — Average"
                        elif composite_score >= 35:
                            grade = "D — Weak"
                        else:
                            grade = "F — Poor"

                        st.metric("Grade", grade)

                    with mf2:

                        radar_categories = []
                        radar_values = []

                        for factor_name, (score, weight) in factor_weights.items():
                            radar_categories.append(factor_name)
                            radar_values.append(score if score is not None else 0)

                        radar_categories.append(radar_categories[0])
                        radar_values.append(radar_values[0])

                        fig_radar = go.Figure()

                        fig_radar.add_trace(go.Scatterpolar(
                            r=radar_values,
                            theta=radar_categories,
                            fill="toself",
                            name=base_symbol if "base_symbol" in dir() else sym
                        ))

                        fig_radar.update_layout(
                            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                            showlegend=False,
                            title="Multi-Factor Breakdown"
                        )

                        st.plotly_chart(
                            fig_radar,
                            use_container_width="stretch",
                            key="multi_factor_radar"
                        )
                        pdf_figs.append(("Multi-Factor Breakdown", fig_radar))

                    st.markdown("### 📋 Factor Score Breakdown")

                    factor_table_rows = []

                    for factor_name, (score, weight) in factor_weights.items():
                        factor_table_rows.append({
                            "Factor": factor_name,
                            "Weight": f"{weight*100:.0f}%",
                            "Score": f"{score:.1f}" if score is not None else "N/A"
                        })

                    st.dataframe(
                        pd.DataFrame(factor_table_rows),
                        use_container_width="stretch"
                    )

                    if available_factor_weight < 0.7:
                        st.warning(
                            f"⚠️ Sirf {available_factor_weight*100:.0f}% factor-weight ka data available tha — "
                            "score partial data pe based hai, poora confidence mat rakho."
                        )

                    # AI verdict
                    if composite_score >= 65:
                        st.success(
                            "✅ Overall multi-factor profile strong hai — fundamentals, valuation, aur momentum ka combination positive hai."
                        )
                    elif composite_score >= 50:
                        st.info(
                            "🟡 Overall profile average hai — kuch factors strong hain, kuch weak. Individual sections detail me dekho."
                        )
                    else:
                        st.warning(
                            "🔴 Overall multi-factor score weak hai — is stock ko carefully evaluate karo before deciding."
                        )

                else:
                    st.info(
                        "Multi-Factor Score calculate karne ke liye sufficient data available nahi hai."
                    )

                # ─────────────────────────────────────────
# MACRO-ECONOMIC ENGINE
# ─────────────────────────────────────────

                st.markdown("---")
                st.subheader("🌍 Macro-Economic Engine")

                st.caption(
                    "NIFTY, VIX, USD/INR, Gold, Crude — live data (yfinance). "
                    "CPI, Repo Rate, GDP — free market API se available nahi, neeche manually update karo."
                )

                @st.cache_data(ttl=3600)
                def get_macro_market_data():

                    macro_tickers = {
                        "NIFTY 50": "^NSEI",
                        "India VIX": "^INDIAVIX",
                        "USD/INR": "INR=X",
                        "Gold (USD/oz)": "GC=F",
                        "Crude Oil (USD/bbl)": "CL=F",
                    }

                    macro_results = {}

                    for label, tkr in macro_tickers.items():
                        try:
                            hist = yf.Ticker(tkr).history(period="5d")
                            if not hist.empty and len(hist) >= 2:
                                latest_val = hist["Close"].iloc[-1]
                                prev_val = hist["Close"].iloc[-2]
                                change_pct = ((latest_val - prev_val) / prev_val) * 100
                                macro_results[label] = (latest_val, change_pct)
                            else:
                                macro_results[label] = (None, None)
                        except Exception:
                            macro_results[label] = (None, None)

                    return macro_results


                macro_data = get_macro_market_data()

                mc1, mc2, mc3, mc4, mc5 = st.columns(5)

                macro_cols = [mc1, mc2, mc3, mc4, mc5]

                for col, (label, (value, change)) in zip(macro_cols, macro_data.items()):

                    with col:
                        if value is not None:
                            st.metric(
                                label,
                                f"{value:,.2f}",
                                f"{change:+.2f}%" if change is not None else None
                            )
                        else:
                            st.metric(label, "N/A")

                # ─────────────────────────────────────────
# INDIA VIX INTERPRETATION
# ─────────────────────────────────────────

                vix_value = macro_data.get("India VIX", (None, None))[0]

                if vix_value is not None:

                    st.markdown("### 😰 Market Fear Gauge (India VIX)")

                    if vix_value > 20:
                        st.warning(
                            f"🔴 India VIX {vix_value:.2f} — high fear/uncertainty market me hai. Volatility zyada expected hai."
                        )
                    elif vix_value > 14:
                        st.info(
                            f"🟡 India VIX {vix_value:.2f} — moderate uncertainty, normal range me hai."
                        )
                    else:
                        st.success(
                            f"✅ India VIX {vix_value:.2f} — low fear, market relatively calm/complacent hai."
                        )

                # ─────────────────────────────────────────
# MANUAL MACRO INDICATORS (CPI, Repo Rate, GDP)
# ─────────────────────────────────────────

                st.markdown("### 📝 Manual Macro Indicators (RBI/MOSPI)")

                st.caption(
                    "Ye values yahan store nahi hoti (session-only) — latest figures RBI website ya MOSPI se check karke daalo."
                )

                mm1, mm2, mm3 = st.columns(3)

                with mm1:
                    manual_repo_rate = st.number_input(
                        "Repo Rate (%)", min_value=0.0, max_value=15.0, value=6.5, step=0.25, key="macro_repo"
                    )

                with mm2:
                    manual_cpi = st.number_input(
                        "CPI Inflation (%)", min_value=-5.0, max_value=20.0, value=5.0, step=0.1, key="macro_cpi"
                    )

                with mm3:
                    manual_gdp_growth = st.number_input(
                        "GDP Growth (%)", min_value=-10.0, max_value=15.0, value=6.5, step=0.1, key="macro_gdp"
                    )

                macro_notes = []

                if manual_repo_rate > 7:
                    macro_notes.append("⚠️ Repo Rate high hai — borrowing cost badha hua hai, high-debt companies pe negative impact ho sakta hai.")
                elif manual_repo_rate < 5:
                    macro_notes.append("✅ Repo Rate low hai — cheap borrowing environment, growth-stocks ke liye favorable.")

                if manual_cpi > 6:
                    macro_notes.append("⚠️ CPI inflation RBI ke comfort zone (~4-6%) se upar hai — rate hikes ka risk badh sakta hai.")
                elif manual_cpi < 2:
                    macro_notes.append("🟡 CPI bahut low hai — demand weakness ka signal ho sakta hai.")

                if manual_gdp_growth > 7:
                    macro_notes.append("✅ GDP growth strong hai — overall economic environment supportive hai.")
                elif manual_gdp_growth < 4:
                    macro_notes.append("⚠️ GDP growth weak hai — corporate earnings pe broad pressure ho sakta hai.")

                for note in macro_notes:
                    if note.startswith("✅"):
                        st.success(note)
                    elif note.startswith("🟡"):
                        st.info(note)
                    else:
                        st.warning(note)

                if not macro_notes:
                    st.info("Macro indicators neutral/comfortable range me hain.")

                st.markdown("---")
                st.subheader("🏦 Institutional Smart Money Tracker")

                smart_money_score = 50

                avg_volume = df["Volume"].tail(30).mean()
                latest_volume = latest["Volume"]

                if latest_volume > avg_volume * 1.5:
                    smart_money_score += 25
                    smart_signal = "Strong Institutional Buying"
                elif latest_volume > avg_volume:
                    smart_money_score += 10
                    smart_signal = "Moderate Institutional Activity"
                else:
                    smart_money_score -= 10
                    smart_signal = "Weak Institutional Interest"

                st.metric("Smart Money Score", f"{smart_money_score}/100")
                st.progress(smart_money_score / 100)
                st.info(f"Signal: {smart_signal}")

                change = ((latest['Close'] - prev['Close']) / prev['Close']) * 100
                avg_vol = df["Volume"].tail(20).mean()

                if avg_vol > 0:
                    vol_ratio = latest["Volume"] / avg_vol
                else:
                    vol_ratio = 1
                week52_pos = ((latest['Close'] - df['Close'].min()) /
                            (df['Close'].max() - df['Close'].min()) * 100)
                rsi_val = latest['RSI']
                company = info.get('longName', sym) if info else sym

                # AI Buy / Hold / Sell Signal
                signal_score = 0

                if rsi_val < 35:
                    signal_score += 2
                elif rsi_val < 60:
                    signal_score += 1

                if latest["MACD"] > latest["MACD_Signal"]:
                    signal_score += 2

                if vol_ratio > 1.2:
                    signal_score += 1

                if week52_pos < 40:
                    signal_score += 1

                if signal_score >= 5:
                    ai_signal = "BUY 🟢"
                    signal_confidence = 85
                elif signal_score >= 3:
                    ai_signal = "HOLD 🟡"
                    signal_confidence = 65
                else:
                    ai_signal = "AVOID / SELL 🔴"
                    signal_confidence = 45

                st.markdown("### 🤖 AI Buy / Hold / Sell Signal")
                st.metric("AI Signal", ai_signal)
                st.progress(signal_confidence / 100)
                st.caption(f"Confidence: {signal_confidence}% | Score: {signal_score}/6")

                st.markdown(f"### {company}")

                st.markdown("### Research Notes")

                reasons = []

                if rsi_val < 35:
                    reasons.append("RSI low hai, stock oversold zone me hai.")

                if latest["MACD"] > latest["MACD_Signal"]:
                    reasons.append("MACD bullish crossover dikh raha hai.")

                if vol_ratio > 1.2:
                    reasons.append("Volume strong hai.")

                if week52_pos < 40:
                    reasons.append("52 week range ke lower zone me trade kar raha hai.")

                if not reasons:
                    reasons.append("Technical indicators mixed signals de rahe hain.")

                for r in reasons:
                    st.info(r)

                # Metrics
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("💰 Price", f"₹{latest['Close']:.2f}", f"{change:+.2f}%")
                m2.metric("📊 RSI", f"{rsi_val:.1f}",
                        "🔴 Overbought" if rsi_val > 70 else "🟢 Oversold" if rsi_val < 30 else "🟡 Neutral")
                m3.metric("🔊 Volume", f"{vol_ratio:.1f}x",
                        "🔥 High" if vol_ratio > 1.5 else "📉 Low" if vol_ratio < 0.7 else "Normal")
                m4.metric("📍 52W Pos", f"{week52_pos:.0f}%",
                        f"H:₹{df['Close'].max():.0f}")
                m5.metric("📈 MACD",
                        "Bullish ✅" if latest['MACD'] > latest['MACD_Signal'] else "Bearish ⚠️",
                        f"{latest['MACD']:.2f}")
                
                current_price = latest["Close"]
                
                target_price = round(current_price * 1.10, 2)
                upside = round(((target_price-current_price)/current_price)*100,2)

                st.metric(
                    "🎯 AI Target Price",
                    f"₹{target_price}",
                    f"{upside}% Upside"
                )

                # Chart
                fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                                    row_heights=[0.55, 0.22, 0.23],
                                    vertical_spacing=0.03,
                                    subplot_titles=[f'{sym} Price', 'RSI', 'MACD'])

                fig.add_trace(go.Candlestick(
                    x=df.index, open=df['Open'], high=df['High'],
                    low=df['Low'], close=df['Close'],
                    increasing_line_color='#00d68f',
                    decreasing_line_color='#ff4d6d', name='Price'), row=1, col=1)

                fig.add_trace(go.Scatter(x=df.index, y=df['SMA_50'],
                    line=dict(color='#f0a500', width=1.5), name='50 SMA'), row=1, col=1)

                if df['SMA_200'].notna().any():
                    fig.add_trace(go.Scatter(x=df.index, y=df['SMA_200'],
                        line=dict(color='#8b5cf6', width=1.5), name='200 SMA'), row=1, col=1)

                fig.add_trace(go.Scatter(x=df.index, y=df['BB_Upper'],
                    line=dict(color='rgba(67,97,238,0.4)', width=1),
                    name='BB', showlegend=False), row=1, col=1)
                fig.add_trace(go.Scatter(x=df.index, y=df['BB_Lower'],
                    line=dict(color='rgba(67,97,238,0.4)', width=1),
                    fill='tonexty', fillcolor='rgba(67,97,238,0.05)',
                    showlegend=False), row=1, col=1)

                fig.add_trace(go.Scatter(x=df.index, y=df['RSI'],
                    line=dict(color='#4361ee', width=2),
                    name='RSI', showlegend=False), row=2, col=1)
                fig.add_hline(y=70, line_dash="dash", line_color="rgba(255,77,109,0.5)", row=2, col=1)
                fig.add_hline(y=30, line_dash="dash", line_color="rgba(0,214,143,0.5)", row=2, col=1)

                colors = ['#00d68f' if v >= 0 else '#ff4d6d' for v in df['MACD_Hist'].fillna(0)]
                fig.add_trace(go.Bar(x=df.index, y=df['MACD_Hist'],
                    marker_color=colors, showlegend=False), row=3, col=1)
                fig.add_trace(go.Scatter(x=df.index, y=df['MACD'],
                    line=dict(color='#4361ee', width=1.5),
                    name='MACD', showlegend=False), row=3, col=1)
                fig.add_trace(go.Scatter(x=df.index, y=df['MACD_Signal'],
                    line=dict(color='#f0a500', width=1.5),
                    name='Signal', showlegend=False), row=3, col=1)

                fig.update_layout(
                    template='plotly_dark', paper_bgcolor='#0c0c14',
                    plot_bgcolor='#0c0c14', height=580,
                    margin=dict(t=30, b=10, l=10, r=10),
                    xaxis_rangeslider_visible=False,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02,
                            xanchor="right", x=1, font=dict(size=10)))
                st.plotly_chart(fig, use_container_width="stretch", key="nain_stock_chart")
                pdf_figs.append((f"{sym} Price / RSI / MACD", fig))

                st.markdown("---")
                st.subheader("🏛 FII / DII Flow")

                fii_score = 60 if vol_ratio > 1 else 40

                st.metric(
                    "Institutional Flow Score",
                    fii_score
                )

                if fii_score > 55:
                    st.success("🟢 FII Buying Interest")
                else:
                    st.warning("🟡 Weak Institutional Flow")

    # PASTE HERE 👇

                    st.markdown("---")
                    st.divider()
                    st.markdown("### 🏦 FII / DII Smart Money Analysis")

                    fii_score = 40

                    if latest["MACD"] > latest["MACD_Signal"]:
                        fii_score += 20

                    if rsi_val > 50:
                        fii_score += 20

                    if vol_ratio > 1:
                        fii_score += 20

                    if fii_score >= 80:
                        flow_status = "🟢 Strong Institutional Buying"
                    elif fii_score >= 60:
                        flow_status = "🟡 Moderate Institutional Interest"
                    else:
                        flow_status = "🔴 Weak Institutional Flow"

                    st.metric("Institutional Flow Score", f"{fii_score}/100")
                    st.info(flow_status)

                    if fii_score >= 80:
                        st.success(
                            "Smart Money View: Institutions accumulation phase me dikh rahe hain."
                        )
                    elif fii_score >= 60:
                        st.warning(
                            "Smart Money View: Mixed institutional activity dikh rahi hai."
                        )
                    else:
                        st.error(
                            "Smart Money View: Institutions aggressively buy karte nahi dikh rahe."
                        )

                        st.markdown("---")
                    st.subheader("📊 Multi-Timeframe Analysis")

                    daily_trend = "🟢 Bullish" if latest["MACD"] > latest["MACD_Signal"] else "🔴 Bearish"

                    weekly_trend = "🟢 Bullish" if rsi_val > 50 else "🟡 Neutral"

                    sma50_value = df["Close"].rolling(50).mean().iloc[-1]
                    monthly_trend = "🟢 Bullish" if latest["Close"] > sma50_value else "🔴 Bearish"
                    
                    trend_score = 0

                    if "Bullish" in daily_trend:
                        trend_score += 35

                    if "Bullish" in weekly_trend:
                        trend_score += 35

                    if "Bullish" in monthly_trend:
                        trend_score += 30

                    st.metric("Overall Trend Strength", f"{trend_score}/100")

                    st.info(f"Daily Trend: {daily_trend}")
                    st.info(f"Weekly Trend: {weekly_trend}")
                    st.info(f"Monthly Trend: {monthly_trend}")

                    st.subheader("📊 Signal-Based Sentiment")

                    sentiment_score = signal_score * 15

                    if sentiment_score >= 70:
                        sentiment = "🟢 Positive"
                    elif sentiment_score >= 40:
                        sentiment = "🟡 Neutral"
                    else:
                        sentiment = "🔴 Negative"

                    st.metric("Signal Sentiment Score", f"{sentiment_score}/100")
                    st.info(f"Market Sentiment: {sentiment}")
                    st.caption("Ye technical signal score se nikla hai, news se nahi. Real news sentiment neeche 'News + Sentiment Engine' me hai.")

                    st.markdown("---")
                    st.subheader("⚡ Stock Strength Meter")

                    strength = int((rsi_val))if pd.notna(rsi_val) else 50

                    st.progress(strength / 100)

                    st.metric(
                        "Stock Strength",
                        f"{strength}/100"
                    )

                    if strength >= 75:
                        st.success("🟢 Strong Stock")
                    elif strength >= 50:
                        st.warning("🟡 Average Strength")
                    else:
                        st.error("🔴 Weak Stock")

                        st.markdown("---")
                        st.subheader("🩺 Portfolio Doctor")

                    if 'risk_score' not in locals():
                        risk_score = 100 - strength 
                        st.write("Risk Score:", risk_score)
                        st.write("Health Score:", health_score)

                        portfolio_score = max(0, min(100, int((100 - risk_score) + health_score/2)))
                        st.metric("Portfolio Health Score", f"{portfolio_score}/100")

                        if portfolio_score >= 80:
                            st.success("✅ Healthy Portfolio")
                        elif portfolio_score >= 60:
                            st.warning("🟡 Portfolio Needs Improvement")
                        else:
                            st.error("🔴 Portfolio Risky")

                            if portfolio_score < 60:

                                st.warning("""
                                Portfolio Problems:
                                
                                • Risk jyada hai
                                
                                • Diversification kam hai
                                
                                • Rebalancing ki zarurat hai
                                """)
                            else:
                                st.info("""
                                Portfolio Stable Hai
                                
                                • Risk manageable hai
                                
                                • Long term holding possible hai
                                """)
                            st.markdown("---")
                            st.subheader("📈 AI Investment Thesis Generator")

                        with st.expander("Generate Investment Thesis"):

                    # 52 Week Position
                            try:
                                week52_high = df['High'].tail(252).max()
                                week52_low = df['Low'].tail(252).min()
                                current_price = df['Close'].iloc[-1]
                                if week52_high != week52_low:
                                    weeks52_pos = ((current_price - week52_low) / 
                                                (week52_high - week52_low)) * 100
                                else:
                                    weeks52_pos = 50.0
                            except:
                                weeks52_pos = 50.0

                            thesis = f"""
                            STOCK: {company}

                            Current Price: ₹{current_price:.2f}

                            RSI: {rsi_val:.1f}

                            AI VIEW:

                            Strengths:
                            - Strong market presence
                            - Established business model
                            - Technical indicators monitored

                            Risks:
                            - Market volatility
                            - Sector specific risks
                            - Economic slowdown impact

                            Investment Thesis:
                            This stock should be evaluated based on long-term fundamentals,
                            technical momentum and risk profile.
                        """

                        if strength >= 80:
                            verdict = "🟢 STRONG BUY"
                        elif strength >= 65:
                            verdict = "🟢 BUY"
                        elif strength >= 45:
                            verdict = "🟡 HOLD"
                        else:
                            verdict = "🔴 AVOID"

                        thesis += f"""

                            Verdict:
                            {verdict}
                            """

                        st.write(thesis)

                        st.markdown("---")
                        st.subheader("🎯 AI Recommendation")
                        

                        st.success(f"""
                        Final Verdict: {verdict}

                        Confidence Score: {strength}/100

                        AI Reason:
                        • RSI: {rsi_val:.1f}
                        • MACD: {'Bullish' if latest['MACD'] > latest['MACD_Signal'] else 'Bearish'}
                        • 52W Position: {weeks52_pos:.0f}%
                        • Signal Sentiment: {sentiment}
                        """) 

                    # AI Analysis
                st.divider()
                st.markdown("""
                <div class="bf-section">
                    <div class="bf-section-line"></div>
                    <div class="bf-section-title">AI Research</div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("### Analysis in Hindi")

                api_key = os.getenv('GROQ_API_KEY')
                if not api_key:
                    st.error("❌ GROQ_API_KEY nahi mili! .env file check karo")
                    st.stop()

                with st.spinner("🧠 AI analysis kar raha hai..."):
                    try:
                        #st.write("API Loaded:", bool(api_key))
                        #st.write("Key Start:", api_key[:10])

                        client = Groq(api_key=api_key)
                        sma50 = latest['SMA_50'] if pd.notna(latest['SMA_50']) else 0
                        p_vs_50 = ((latest['Close'] - sma50) / sma50 * 100) if sma50 else 0

                        fund_total_assets = (
                            f"₹{total_assets_cr:.2f} Cr"
                            if total_assets_cr is not None
                            else "N/A"
                        )

                        fund_total_debt = (
                            f"₹{total_debt_cr:.2f} Cr"
                            if total_debt_cr is not None
                            else "N/A"
                        )

                        fund_cash = (
                            f"₹{cash_cr:.2f} Cr"
                            if cash_cr is not None
                            else "N/A"
                        )

                        fund_equity = (
                            f"₹{equity_cr:.2f} Cr"
                            if equity_cr is not None
                            else "N/A"
                        )

                        prompt = f"""
    Tu expert Indian stock market analyst hai.
    {user_type} ko simple Hindi mein samjhao.

    Stock: {sym}
    Price: Rs{latest['Close']:.2f} ({change:+.2f}% aaj)
    RSI: {rsi_val:.1f}
    MACD: {latest['MACD']:.3f} (Signal: {latest['MACD_Signal']:.3f})
    Price vs 50 SMA: {p_vs_50:.1f}%
    Volume: {vol_ratio:.1f}x average
    52W Position: {week52_pos:.0f}%
    52W High: Rs{df['Close'].max():.2f}
    52W Low: Rs{df['Close'].min():.2f}

    FUNDAMENTAL ANALYSIS

    Balance Sheet ko analyze karo:

    - Total Assets: {fund_total_assets}
    - Total Debt: {fund_total_debt}
    - Cash: {fund_cash}
    - Shareholders Equity: {fund_equity}

    Debt level aur equity ke comparison ko explain karo.
    Cash position ko explain karo.
    Overall balance sheet strength ko simple Hindi mein explain karo.
    Agar data incomplete ho to clearly "Data unavailable" bolo.

    Book Knowledge: {BOOK_KNOWLEDGE}

    FUNDAMENTAL DATA

    Total Assets:
    {fund_total_assets}
    Total Debt:
    {fund_total_debt}
    Cash: {fund_cash}
    Shareholders Equity:
    {fund_equity}

    Is format mein SIRF HINDI mein likho:

    TECHNICAL PICTURE
    [2-3 lines current situation]

    FUNDAMENTAL PICTURE
    [Balance Sheet ke basis par 2-3 lines analysis]

    DEBT & FINANCIAL HEALTH
    [Debt, Equity aur Cash position explain karo]

    OVERALL VIEW
    [Technical + Fundamental picture ko combine karke 2-3 lines]

    PSYCHOLOGY CHECK
    [FOMO, greed, fear warning]

    BOOK INSIGHT
    [Relevant lesson]

    RECOMMENDATION
    Signal: Buy/Hold/Avoid
    Entry: Rs[price]
    Stop Loss: Rs[price]
    Target: Rs[price]
    Risk: LOW/MEDIUM/HIGH
    Confidence: [%]

    SUMMARY
    [1 line seedhi baat]

    300 words max.
    """
                        response = client.chat.completions.create(
                            model="openai/gpt-oss-120b",
                            max_tokens=1000,
                            messages=[{"role": "user", "content": prompt}]
                        )
                        analysis = response.choices[0].message.content
                        st.markdown(analysis)

                        report_text = f"""
                        BHARATFINAI STOCK REPORT

                        Stock: {sym}
                        Price: ₹{latest['Close']:.2f}
                        RSI: {rsi_val:.1f}

                        AI Analysis:
                        {analysis}
                        """

                        # YAHAN PASTE KARO 👇

                        st.markdown("### 🎯 AI Investment Thesis")

                        confidence = int((93 + 70 + 77) / 3)

                        high_52 = df["High"].rolling(252).max().iloc[-1]
                        low_52 = df["Low"].rolling(252).min().iloc[-1]

                        weeks52_pos = ((latest["Close"] - low_52) /
                                    (high_52 - low_52)) * 100
                        
                        if pd.isna(weeks52_pos): weeks52_pos = 50

                        bull_case = [
                            "MACD Bullish" if latest['MACD'] > latest['MACD_Signal'] else "MACD Weak",
                            f"52W Position {weeks52_pos:.0f}%",
                            f"RSI {rsi_val:.1f}"
                        ]

                        bear_case = [
                            "Low Volume" if vol_ratio < 1 else "Healthy Volume",
                            "Weak Institutional Flow"
                        ]

                        signal = "Hold" if signal_score >= 3 else "Avoid"
                        if signal_score >= 5:
                            signal = "Buy"
                        elif signal_score >= 3:
                            signal = "Hold"
                        else:
                            signal = "Avoid"

                        st.info(f"""
                        📈 Bull Case:
                        • {bull_case[0]}
                        • {bull_case[1]}
                        • {bull_case[2]}

                        📉 Bear Case:
                        • {bear_case[0]}
                        • {bear_case[1]}

                        🎯 Verdict: {signal}

                        🔥 Confidence: {confidence}%
                        """)

                        # FIR DOWNLOAD BUTTON
                        

                        st.download_button(
                            "📄 Download Analysis Report",
                            data=report_text,
                            file_name=f"{sym}_report.txt",
                            mime="text/plain"
                        )

                        # ─────────────────────────────────────────
# NEWS + SENTIMENT ENGINE
# ─────────────────────────────────────────

                        st.divider()
                        st.markdown("### 📰 News + Sentiment Engine")

                        st.caption(
                            "Company + market news (NewsAPI). Sentiment: TextBlob + finance keywords, "
                            "events: keyword detection. Headline/description level analysis hai — approximate hai, financial advice nahi."
                        )

                        nws_base = sym.replace(".NS", "").replace(".BO", "").upper()
                        nws_bundle = fetch_news_bundle(sym)

                        # Backward-compat variables (purane code ke liye)
                        news_sentiment, news_score = "Neutral", 0

                        if nws_bundle["error"]:

                            st.warning(f"⚠️ News fetch nahi ho paya: {nws_bundle['error']}")

                        elif not nws_bundle["company"]:

                            st.info("Is stock ke liye recent news nahi mili.")

                        else:

                            nws_company = analyze_news_items(nws_bundle["company"])
                            nws_market = analyze_news_items(nws_bundle["market"])

                            nws_avg = sum(a["score"] for a in nws_company) / len(nws_company)

                            nws_pos = sum(1 for a in nws_company if a["label"] == "Positive")
                            nws_neu = sum(1 for a in nws_company if a["label"] == "Neutral")
                            nws_neg = sum(1 for a in nws_company if a["label"] == "Negative")

                            if nws_avg > 0.10:
                                nws_overall = "🟢 Positive"
                                news_sentiment, news_score = "Positive", 10
                            elif nws_avg < -0.10:
                                nws_overall = "🔴 Negative"
                                news_sentiment, news_score = "Negative", -10
                            else:
                                nws_overall = "🟡 Neutral"

                            if nws_market:
                                nws_market_avg = sum(a["score"] for a in nws_market) / len(nws_market)
                                if nws_market_avg > 0.10:
                                    nws_market_mood = "🟢 Positive"
                                elif nws_market_avg < -0.10:
                                    nws_market_mood = "🔴 Negative"
                                else:
                                    nws_market_mood = "🟡 Neutral"
                            else:
                                nws_market_mood = "N/A"

                            nm1, nm2, nm3, nm4 = st.columns(4)

                            with nm1:
                                st.metric("Company News Sentiment", nws_overall)

                            with nm2:
                                st.metric("Avg Score (-1 to +1)", f"{nws_avg:+.2f}")

                            with nm3:
                                st.metric("Pos / Neu / Neg", f"{nws_pos} / {nws_neu} / {nws_neg}")

                            with nm4:
                                st.metric("Market News Mood", nws_market_mood)

                            if len(nws_company) < 5:
                                st.caption(
                                    f"⚠️ Sirf {len(nws_company)} articles mile — sample chhota hai, sentiment reliable nahi ho sakta."
                                )

                            nws_dist_df = pd.DataFrame({
                                "Sentiment": ["Positive", "Neutral", "Negative"],
                                "Articles": [nws_pos, nws_neu, nws_neg]
                            })

                            fig_nws = px.bar(
                                nws_dist_df,
                                x="Sentiment",
                                y="Articles",
                                color="Sentiment",
                                color_discrete_map={
                                    "Positive": "#00d68f",
                                    "Neutral": "#f0a500",
                                    "Negative": "#ff4d6d"
                                },
                                title="Company News — Sentiment Distribution"
                            )

                            st.plotly_chart(
                                fig_nws,
                                use_container_width="stretch",
                                key="news_sentiment_dist"
                            )
                            pdf_figs.append(("News Sentiment", fig_nws))

                            # ─────────────────────────────────────────
                            # EVENT DETECTION
                            # ─────────────────────────────────────────

                            st.markdown("### 🔔 Detected Events")

                            nws_event_rows = []

                            for a in nws_company:
                                for ev in a["events"]:
                                    nws_event_rows.append({
                                        "Event": ev,
                                        "Sentiment": a["label"],
                                        "Headline": a["title"],
                                        "Source": a["source"],
                                        "Date": a["published"],
                                    })

                            if nws_event_rows:

                                nws_event_counts = {}

                                for row in nws_event_rows:
                                    nws_event_counts[row["Event"]] = nws_event_counts.get(row["Event"], 0) + 1

                                st.info(
                                    "Events mile: " + " • ".join(
                                        f"{name} ×{count}" for name, count in nws_event_counts.items()
                                    )
                                )

                                st.dataframe(
                                    pd.DataFrame(nws_event_rows),
                                    use_container_width="stretch",
                                    hide_index=True
                                )

                                nws_legal_neg = [
                                    a for a in nws_company
                                    if "⚖️ Regulatory / Legal" in a["events"] and a["label"] == "Negative"
                                ]

                                if nws_legal_neg:
                                    st.warning(
                                        f"⚠️ {len(nws_legal_neg)} negative regulatory/legal headline(s) mili — "
                                        "upar events table me details dekho."
                                    )

                            else:
                                st.info("Recent headlines me koi major corporate event detect nahi hua.")

                            # ─────────────────────────────────────────
                            # ALL HEADLINES
                            # ─────────────────────────────────────────

                            with st.expander(f"📄 Saari headlines ({len(nws_company)})"):

                                for a in nws_company:

                                    nws_emoji = {"Positive": "🟢", "Negative": "🔴", "Neutral": "🟡"}[a["label"]]

                                    nws_title = (
                                        a["title"]
                                        .replace("[", "(")
                                        .replace("]", ")")
                                        .replace("$", "\\$")
                                    )

                                    nws_link = f"[{nws_title}]({a['url']})" if a.get("url") else nws_title

                                    st.markdown(
                                        f"{nws_emoji} {nws_link}  \n"
                                        f"{a['source']} · {a['published']} · score {a['score']:+.2f}"
                                    )

                            # ─────────────────────────────────────────
                            # AI NEWS EXPLANATION (Groq, 30 min cached)
                            # ─────────────────────────────────────────

                            nws_ai_lines = []

                            for a in nws_company[:12]:
                                nws_ev_text = (
                                    ", ".join(e.split(" ", 1)[1] for e in a["events"])
                                    if a["events"] else "-"
                                )
                                nws_ai_lines.append(
                                    f"- [{a['label']} | {nws_ev_text}] {a['title']} ({a['source']}, {a['published']})"
                                )

                            st.markdown("### 🧠 AI News Explanation")

                            with st.spinner("News ka AI explanation ban raha hai..."):
                                try:
                                    nws_ai_text = generate_news_ai_summary(
                                        nws_base,
                                        "\n".join(nws_ai_lines),
                                        user_type
                                    )
                                    st.markdown(nws_ai_text)
                                except Exception as e:
                                    st.info(f"AI explanation abhi available nahi hai ({e})")

                        # AI Risk Meter
                        st.divider()
                        st.subheader("🛡️ AI Risk Meter")

                        volatility = abs(latest["Close"] - latest["Open"]) / latest["Close"] * 100

                        if volatility < 2:
                            risk_level = "🟢 Low Risk"
                            risk_score = 85
                        elif volatility < 5:
                            risk_level = "🟡 Medium Risk"
                            risk_score = 65
                        else:
                            risk_level = "🔴 High Risk"
                            risk_score = 35

                        max_downside = round(latest["Close"] * 0.90, 2)

                        st.metric("Risk Score", f"{risk_score}/100")
                        st.info(f"Risk Level: {risk_level}")
                        st.warning(f"Maximum Downside Estimate: ₹{max_downside}")

                        if risk_score >= 80:
                            st.success("Capital Protection Strong Hai.")
                        elif risk_score >= 60:
                            st.warning("Moderate Risk Present Hai.")
                        else:
                            st.error("Risk High Hai, Position Size Kam Rakho.")

                            # Hedge Fund Conviction Dashboard
                        st.divider()
                        st.subheader("🏦 Hedge Fund Conviction Dashboard")

                        conviction_score = int((80 + fii_score + 70 + risk_score) / 4)

                        if conviction_score >= 80:
                            conviction = "🟢 HIGH CONVICTION"
                            action = "Accumulation candidate"
                        elif conviction_score >= 60:
                            conviction = "🟡 MEDIUM CONVICTION"
                            action = "Watchlist / partial position"
                        else:
                            conviction = "🔴 LOW CONVICTION"
                            action = "Avoid / wait for confirmation"

                        c1, c2 = st.columns(2)

                        with c1:
                            st.metric("Conviction Score", f"{conviction_score}/100")
                            st.info(conviction)

                        with c2:
                            st.metric("Suggested Action", action)
                            st.warning("Use position sizing. Not financial advice.")

                        st.caption(
                            "Based on AI Thesis, Institutional Flow, Multi-Timeframe Trend and Risk Meter."
                        )

                        # Trust Engine
                        st.divider()
                        st.markdown("""
                            <div class="bf-section">
                                <div class="bf-section-line"></div>
                                <div class="bf-section-title">Trust Engine</div>
                            </div>
                            """, unsafe_allow_html=True)

                        rsi_sc, macd_sc, risk_sc, trust = get_trust_scores(
                            rsi_val, latest['MACD'], latest['MACD_Signal'], week52_pos)

                        tc1, tc2, tc3 = st.columns(3)
                        #with tc1:
                        #   st.metric("📊 Technical", f"{rsi_sc:.0f}/100",
                        #            "Strong ✅" if rsi_sc > 60 else "Weak ⚠️")
                        #with tc2:
                        #   st.metric("⚡ Momentum", f"{macd_sc:.0f}/100",
                                    #  "Bullish ✅" if macd_sc > 50 else "Bearish ⚠️")
                        #with tc3:
                        #   st.metric("🛡️ Risk", f"{risk_sc:.0f}/100",
                        #            "Safe ✅" if risk_sc > 50 else "Risky ⚠️")

                        st.metric("Technical", f"{rsi_sc:.0f}/100")
                        st.metric("Momentum", f"{macd_sc:.0f}/100")
                        st.metric("Risk", f"{risk_sc:.0f}/100")

                        st.progress(int(trust) / 100)
                        if trust > 65:
                            st.success(f"✅ {trust:.0f}/100 — High Confidence")
                        elif trust > 40:
                            st.warning(f"⚠️ {trust:.0f}/100 — Medium Confidence")
                        else:
                            st.error(f"🚨 {trust:.0f}/100 — Low Confidence — Avoid!")

                        st.markdown("### 💡 WHY Ye Signal Diya?")
                        st.markdown(f"""
    **RSI {rsi_val:.1f}** → {"🔴 Overbought — Caution!" if rsi_val > 70 else "🟢 Oversold — Opportunity!" if rsi_val < 30 else "🟡 Neutral — Wait for confirmation"}

    **52W Position: {week52_pos:.0f}%** → {"🚨 FOMO Zone — Near 52W High!" if week52_pos > 80 else "✅ Safe Zone" if week52_pos < 40 else "⚠️ Middle Zone — Caution"}

    **MACD** → {"✅ Bullish Momentum" if latest['MACD'] > latest['MACD_Signal'] else "⚠️ Bearish Momentum"}

    **Max Downside Risk:** ₹{latest['Close'] * 0.05:.0f} — ₹{latest['Close'] * 0.10:.0f}

    **Suggested Stop Loss:** ₹{latest['Close'] * 0.95:.0f}
                        """)

                    except Exception as e:
                        st.error(f"❌ AI Error: {e}")

                        st.divider()
                    st.subheader("🎯 AI Entry / Exit Zone")

                    entry_zone_low = latest["Close"] * 0.98
                    entry_zone_high = latest["Close"] * 1.00

                    breakout_level = latest["Close"] * 1.02

                    target1 = latest["Close"] * 1.10
                    target2 = latest["Close"] * 1.20

                    stop_loss = latest["Close"] * 0.95

                    st.success(
                        f"""
                    🎯 Ideal Buy Zone: ₹{entry_zone_low:.2f} - ₹{entry_zone_high:.2f}

                    🚀 Breakout Level: ₹{breakout_level:.2f}

                    💰 Target 1: ₹{target1:.2f}

                    💰 Target 2: ₹{target2:.2f}

                    🛑 Stop Loss: ₹{stop_loss:.2f}
                    """
                    )

                    risk_reward = (target1 - latest["Close"]) / (latest["Close"] - stop_loss)

                    st.info(f"Risk Reward Ratio: 1 : {risk_reward:.1f}")

                    st.divider()
                    st.subheader("📊 Portfolio Health Score")

                    portfolio_score = int(
                        (trust * 0.4) +
                        (70 * 0.3) +
                        (fii_score * 0.3)
                    )

                    st.metric("Portfolio Health", f"{portfolio_score}/100")

                    if portfolio_score >= 80:
                        st.success("🟢 Institutional Grade Portfolio")
                    elif portfolio_score >= 60:
                        st.warning("🟡 Moderate Quality Portfolio")
                    else:
                        st.error("🔴 Weak Portfolio Structure")

                        st.markdown("---")
                        st.subheader(" Final AI Grade")

                        if portfolio_score >= 90:
                            st.success("🏆 Grade A+ | Elite Portfolio")
                        elif portfolio_score >= 80:
                            st.success("🥇 Grade A | Strong Portfolio")
                        elif portfolio_score >= 70:
                            st.info("🥈 Grade B | Good Portfolio")
                        elif portfolio_score >= 60:
                            st.warning("🥉 Grade C | Average Portfolio")
                        else:
                            st.error("⚠️ Grade D | High Risk Portfolio")

            st.markdown("---")
            st.subheader("🩺 AI Portfolio Doctor")

            strengths = []
            weaknesses = []

            if rsi_val > 50:
                strengths.append("Momentum Strong")

            if latest["MACD"] > latest["MACD_Signal"]:
                strengths.append("Bullish MACD")

            if week52_pos < 80:
                strengths.append("Safe Distance From 52W High")

            if rsi_val < 40:
                weaknesses.append("Weak Momentum")

            if week52_pos > 90:
                weaknesses.append("Near 52W High Risk")

            st.success("💪 Strengths: " + ", ".join(strengths))

            if weaknesses:
                st.warning("⚠ Weaknesses: " + ", ".join(weaknesses))
            else:
                st.success("✅ No Major Weakness Found")

            if portfolio_score >= 80:
                st.success("🚀 Action: Strong Hold")
            elif portfolio_score >= 60:
                st.info("👀 Action: Watchlist / Partial Position")
            else:
                st.error("🛑 Action: Avoid")

            st.markdown("---")
            st.subheader(" Warren Buffett Quality Score")

            buffett_score = 0

            if week52_pos < 80:
                buffett_score += 25

            if rsi_val > 50:
                buffett_score += 25

            if latest["MACD"] > latest["MACD_Signal"]:
                buffett_score += 25

            if health_score >= 70:
                buffett_score += 25

            st.metric("Buffett Score", f"{buffett_score}/100")

            if buffett_score >= 80:
                st.success("🟢 Grade A | Buffett Style Compounder")
            elif buffett_score >= 60:
                st.info("🔵 Grade B | Good Long Term Candidate")
            elif buffett_score >= 40:
                st.warning("🟡 Grade C | Average Business Quality")
            else:
                st.error("🔴 Grade D | Not Buffett Style")

                # CSV Export
                with st.expander("📊 Raw Data + Export"):
                    cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'RSI', 'MACD', 'SMA_50']
                    display_df = df.tail(30)[cols].round(2)
                    st.dataframe(display_df, use_container_width="stretch")
                    csv = display_df.to_csv().encode('utf-8')
                    st.download_button(
                        "📥 CSV Download Karo",
                        csv,
                        f"{sym}_data.csv",
                        "text/csv"
                    )

                                    # ─────────────────────────────────────────
# AI RESEARCH ENGINE
# ─────────────────────────────────────────

                st.divider()
                st.subheader("🔬 AI Research Engine")

                st.caption(
                    "Upar bane saare modules (Technical, Fundamental, Valuation, Risk, News, Macro) ka data combine "
                    "karke ek structured research summary banata hai. Sirf available data use hota hai, kuch invent nahi karta."
                )

                def _safe_fact(label, fn):
                    """fn ek lambda hai jo value return karta hai; variable missing ho (NameError) ya error aaye to fact skip ho jata hai."""
                    try:
                        val = fn()
                        if val is None:
                            return None
                        return f"- {label}: {val}"
                    except Exception:
                        return None


                research_facts = {"Company Overview": [], "Financial Health": [], "Technical Structure": [],
                                   "Valuation": [], "Risk Factors": [], "Recent News": [], "Macro Context": []}

                # Company Overview
                research_facts["Company Overview"].append(f"- Stock: {sym}")
                research_facts["Company Overview"].append(f"- Analysis Period: {period}")
                f = _safe_fact("Latest Close Price", lambda: f"₹{latest['Close']:.2f}")
                if f: research_facts["Company Overview"].append(f)

                # Financial Health
                for label, getter in [
                    ("ROE", lambda: f"{roe*100:.2f}%" if roe is not None else None),
                    ("ROCE", lambda: f"{roce:.2f}%" if roce is not None else None),
                    ("Net Profit Margin", lambda: f"{net_profit_margin:.2f}%"),
                    ("Revenue Growth (YoY)", lambda: f"{revenue_growth:.2f}%" if revenue_growth is not None else None),
                    ("Net Profit Growth (YoY)", lambda: f"{net_profit_growth:.2f}%" if net_profit_growth is not None else None),
                    ("Debt Growth (YoY)", lambda: f"{debt_growth:.2f}%" if debt_growth is not None else None),
                    ("Interest Coverage Ratio", lambda: f"{interest_coverage:.2f}x" if interest_coverage is not None else None),
                    ("CFO / Net Profit Ratio", lambda: f"{cfo_np_ratio:.2f}x" if cfo_np_ratio is not None else None),
                ]:
                    f = _safe_fact(label, getter)
                    if f: research_facts["Financial Health"].append(f)

                # Technical Structure
                for label, getter in [
                    ("RSI (14)", lambda: f"{rsi_val:.1f}"),
                    ("MACD vs Signal", lambda: "Bullish (MACD > Signal)" if latest["MACD"] > latest["MACD_Signal"] else "Bearish (MACD < Signal)"),
                    ("Price vs SMA-50", lambda: "Above SMA-50" if latest["Close"] > latest["SMA_50"] else "Below SMA-50"),
                    ("52-Week Range Position", lambda: f"{week52_pos:.0f}%"),
                ]:
                    f = _safe_fact(label, getter)
                    if f: research_facts["Technical Structure"].append(f)

                # Valuation
                for label, getter in [
                    ("P/E (Trailing)", lambda: f"{pe_ratio:.2f}x" if pe_ratio is not None else None),
                    ("P/B", lambda: f"{pb_ratio:.2f}x" if pb_ratio is not None else None),
                    ("PEG Ratio", lambda: f"{peg_ratio:.2f}" if peg_ratio is not None else None),
                    ("EV/EBITDA", lambda: f"{ev_ebitda:.2f}x" if ev_ebitda is not None else None),
                ]:
                    f = _safe_fact(label, getter)
                    if f: research_facts["Valuation"].append(f)

                # Risk Factors
                for label, getter in [
                    ("Volatility (Annualized)", lambda: f"{annualized_volatility:.2f}%"),
                    ("Sharpe Ratio", lambda: f"{sharpe_ratio:.2f}" if sharpe_ratio is not None else None),
                    ("Sortino Ratio", lambda: f"{sortino_ratio:.2f}" if sortino_ratio is not None else None),
                    ("Beta (vs NIFTY)", lambda: f"{stock_beta:.2f}" if stock_beta is not None else None),
                    ("Max Drawdown", lambda: f"{stock_max_drawdown:.2f}%"),
                ]:
                    f = _safe_fact(label, getter)
                    if f: research_facts["Risk Factors"].append(f)

                # Recent News
                f = _safe_fact("Company News Sentiment", lambda: nws_overall)
                if f: research_facts["Recent News"].append(f)
                f = _safe_fact("Avg News Score", lambda: f"{nws_avg:+.2f}")
                if f: research_facts["Recent News"].append(f)

                # Macro Context
                for label, getter in [
                    ("NIFTY 50", lambda: f"{macro_data['NIFTY 50'][0]:,.2f}" if macro_data.get("NIFTY 50", (None,))[0] else None),
                    ("India VIX", lambda: f"{vix_value:.2f}" if vix_value is not None else None),
                    ("Repo Rate (manual)", lambda: f"{manual_repo_rate:.2f}%"),
                    ("CPI Inflation (manual)", lambda: f"{manual_cpi:.2f}%"),
                ]:
                    f = _safe_fact(label, getter)
                    if f: research_facts["Macro Context"].append(f)

                # Multi-Factor composite (agar available ho)
                try:
                    if composite_score is not None:
                        research_facts["Financial Health"].append(f"- Multi-Factor Composite Score: {composite_score:.1f}/100")
                except NameError:
                    pass

                total_facts = sum(len(v) for v in research_facts.values())

                if total_facts < 5:
                    st.info(
                        "Research report banane ke liye kaafi data abhi collect nahi hua — upar wale sections pehle load hone do."
                    )
                else:

                    facts_block = ""
                    for section, lines in research_facts.items():
                        if lines:
                            facts_block += f"\n{section}:\n" + "\n".join(lines) + "\n"

                    @st.cache_data(ttl=1800, show_spinner=False)
                    def generate_research_report(stock_sym, facts_text, lvl):
                        api_key = os.getenv("GROQ_API_KEY")
                        if not api_key:
                            raise RuntimeError("GROQ_API_KEY nahi mili")

                        client = Groq(api_key=api_key)

                        prompt = f"""
Tu ek Indian equity research analyst hai. {lvl} level ke user ko Hinglish me samjhao.

Stock: {stock_sym}

Neeche diye gaye facts ke alawa KUCH bhi invent mat karna — koi naya number, target price, ya recommendation mat do
jo in facts se directly na nikalta ho. Agar kisi section ka data available nahi hai to seedha likh do
"available nahi hai" — chup mat raho, aur na hi guess karo.

{facts_text}

Is structure me likho:
1. **Company Overview** (2-3 lines)
2. **Financial Health** (fundamentals ka summary)
3. **Technical Structure** (price/momentum ka summary)
4. **Valuation** (mehenga/sasta — kis basis pe)
5. **Risk Factors** (sabse bada risk kya hai)
6. **Recent News** (agar data hai)
7. **What to Monitor** (aage kya dekhna chahiye — 2-3 bullets)

Max 350 words. End me likho: "Ye sirf research summary hai, investment advice nahi."
"""

                        response = client.chat.completions.create(
                            model="openai/gpt-oss-120b",
                            max_tokens=1200,
                            messages=[{"role": "user", "content": prompt}]
                        )
                        return response.choices[0].message.content


                    research_cache_key = f"research_report_{sym}_{period}"

                    if st.button("📋 Generate Full Research Report", key="gen_research_btn"):
                        with st.spinner("Research report ban raha hai — sab modules ka data combine ho raha hai..."):
                            try:
                                report_text = generate_research_report(sym, facts_block, user_type)
                                st.session_state[research_cache_key] = report_text
                            except Exception as e:
                                st.error(f"❌ Report generate nahi ho paya: {e}")

                    if research_cache_key in st.session_state:

                        st.markdown("---")
                        st.markdown(st.session_state[research_cache_key])

                        st.download_button(
                            "📥 Report Download Karo (.txt)",
                            st.session_state[research_cache_key].encode("utf-8"),
                            f"{sym}_research_report.txt",
                            "text/plain",
                            key="download_research_report"
                        )

                    with st.expander("📂 Is report me kya data use hua (raw facts)"):
                        st.text(facts_block)

                        # FULL PDF REPORT DOWNLOAD
# ─────────────────────────────────────────

                st.markdown("### 📄 Full PDF Report")

                st.caption(
                        "Upar ke saare facts + AI summary (agar generate kiya ho) ek PDF me. "
                        "Portfolio/Backtest details is PDF me include nahi hain — wo alag tabs me hain."
                    )

                pdf_ai_text = st.session_state.get(research_cache_key)

                pdf_disclaimer = (
                        "Yeh report sirf educational/research purpose ke liye hai. Yeh financial advice nahi hai. "
                        "Investment decisions lene se pehle SEBI-registered financial advisor se consult karein. "
                        "BharatFinAI kisi bhi financial loss ke liye responsible nahi hai."
                    )

                try:
                        pdf_bytes = build_research_pdf(sym, period, research_facts, pdf_ai_text, pdf_disclaimer)

                        st.download_button(
                            "📥 Full Report PDF Download Karo",
                            pdf_bytes,
                            f"{sym}_bharatfinai_report.pdf",
                            "application/pdf",
                            key="full_pdf_report_download"
                        )

                        if not pdf_ai_text:
                            st.caption(
                                "ℹ️ AI Research Summary abhi generate nahi hui — upar 'Generate Full Research Report' "
                                "button dabao, phir dubara PDF download karo taaki AI summary bhi include ho."
                            )
                except Exception as e:
                        st.warning(f"⚠️ PDF generate nahi ho paya: {e}")

                                        # ─────────────────────────────────────────
# BACKTESTING ENGINE
# ─────────────────────────────────────────

                st.divider()
                st.subheader("🔁 Backtesting Engine")

                st.caption(
                    "User-defined rule-based strategies ka historical simulation. Transaction cost included hai, "
                    "par slippage/liquidity constraints nahi — real trading se result alag ho sakta hai."
                )

                bt_c1, bt_c2, bt_c3 = st.columns(3)

                with bt_c1:
                    bt_strategy = st.selectbox(
                        "Strategy",
                        ["SMA Crossover (20/50)", "RSI Mean-Reversion (30/70)", "MACD Crossover"],
                        key="bt_strategy_select"
                    )

                with bt_c2:
                    bt_txn_cost_pct = st.number_input(
                        "Transaction Cost (% per trade)", min_value=0.0, max_value=2.0,
                        value=0.1, step=0.05, key="bt_txn_cost"
                    )

                with bt_c3:
                    bt_capital = st.number_input(
                        "Starting Capital (₹)", min_value=1000, value=100000, step=10000, key="bt_capital"
                    )

                bt_df = df.copy()

                if bt_strategy == "SMA Crossover (20/50)":
                    bt_df["sma_fast"] = bt_df["Close"].rolling(20).mean()
                    bt_df["sma_slow"] = bt_df["Close"].rolling(50).mean()
                    bt_df["signal"] = 0
                    bt_df.loc[bt_df["sma_fast"] > bt_df["sma_slow"], "signal"] = 1

                elif bt_strategy == "RSI Mean-Reversion (30/70)":
                    bt_df["signal"] = 0
                    bt_position = 0
                    bt_signals = []
                    for rsi_v in bt_df["RSI"]:
                        if pd.notna(rsi_v):
                            if bt_position == 0 and rsi_v < 30:
                                bt_position = 1
                            elif bt_position == 1 and rsi_v > 70:
                                bt_position = 0
                        bt_signals.append(bt_position)
                    bt_df["signal"] = bt_signals

                else:  # MACD Crossover
                    bt_df["signal"] = 0
                    bt_df.loc[bt_df["MACD"] > bt_df["MACD_Signal"], "signal"] = 1

                bt_df["signal"] = bt_df["signal"].fillna(0)
                bt_df["position_change"] = bt_df["signal"].diff().fillna(0)

                bt_trades = []
                bt_entry_price = None
                bt_entry_date = None

                for idx, row in bt_df.iterrows():
                    if row["position_change"] == 1:  # entry
                        bt_entry_price = row["Close"]
                        bt_entry_date = idx
                    elif row["position_change"] == -1 and bt_entry_price is not None:  # exit
                        exit_price = row["Close"]
                        gross_return = (exit_price - bt_entry_price) / bt_entry_price
                        net_return = gross_return - (2 * bt_txn_cost_pct / 100)  # entry + exit cost
                        bt_trades.append({
                            "Entry Date": bt_entry_date.strftime("%Y-%m-%d") if hasattr(bt_entry_date, "strftime") else str(bt_entry_date),
                            "Exit Date": idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx),
                            "Entry Price": round(bt_entry_price, 2),
                            "Exit Price": round(exit_price, 2),
                            "Return (%)": round(net_return * 100, 2),
                            "Result": "Win" if net_return > 0 else "Loss",
                        })
                        bt_entry_price = None

                # Open position ko bhi account karo (agar abhi tak close nahi hua)
                if bt_entry_price is not None:
                    last_price = bt_df["Close"].iloc[-1]
                    gross_return = (last_price - bt_entry_price) / bt_entry_price
                    net_return = gross_return - (bt_txn_cost_pct / 100)  # sirf entry cost, abhi exit nahi hua
                    bt_trades.append({
                        "Entry Date": bt_entry_date.strftime("%Y-%m-%d") if hasattr(bt_entry_date, "strftime") else str(bt_entry_date),
                        "Exit Date": "Open (abhi bhi position me hai)",
                        "Entry Price": round(bt_entry_price, 2),
                        "Exit Price": round(last_price, 2),
                        "Return (%)": round(net_return * 100, 2),
                        "Result": "Open",
                    })

                if len(bt_trades) == 0:

                    st.info(
                        "Is strategy ne is period me koi trade generate nahi kiya. Longer period ya alag strategy try karo."
                    )

                else:

                    # ─────────────────────────────────────────
# EQUITY CURVE
# ─────────────────────────────────────────

                    bt_df["strategy_return"] = bt_df["Close"].pct_change() * bt_df["signal"].shift(1).fillna(0)

                    bt_cost_drag = bt_df["position_change"].abs() * (bt_txn_cost_pct / 100)
                    bt_df["strategy_return_net"] = bt_df["strategy_return"] - bt_cost_drag

                    bt_df["equity"] = bt_capital * (1 + bt_df["strategy_return_net"].fillna(0)).cumprod()
                    bt_df["buy_hold_equity"] = bt_capital * (bt_df["Close"] / bt_df["Close"].iloc[0])

                    fig_bt = go.Figure()

                    fig_bt.add_trace(go.Scatter(
                        x=bt_df.index, y=bt_df["equity"],
                        mode="lines", name=f"{bt_strategy} Strategy"
                    ))

                    fig_bt.add_trace(go.Scatter(
                        x=bt_df.index, y=bt_df["buy_hold_equity"],
                        mode="lines", name="Buy & Hold"
                    ))

                    fig_bt.update_layout(
                        title=f"Equity Curve — {bt_strategy} vs Buy & Hold",
                        xaxis_title="Date",
                        yaxis_title="Portfolio Value (₹)"
                    )

                    st.plotly_chart(
                        fig_bt,
                        use_container_width="stretch",
                        key="backtest_equity_chart"
                    )
                    pdf_figs.append(("Backtest Equity Curve", fig_bt))

                    # ─────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────

                    bt_final_equity = bt_df["equity"].iloc[-1]
                    bt_total_return = ((bt_final_equity - bt_capital) / bt_capital) * 100

                    bt_buy_hold_final = bt_df["buy_hold_equity"].iloc[-1]
                    bt_buy_hold_return = ((bt_buy_hold_final - bt_capital) / bt_capital) * 100

                    bt_days = (bt_df.index[-1] - bt_df.index[0]).days
                    bt_years = max(bt_days / 365.25, 0.01)

                    bt_cagr = (
                        ((bt_final_equity / bt_capital) ** (1 / bt_years) - 1) * 100
                        if bt_final_equity > 0 else None
                    )

                    bt_closed_trades = [t for t in bt_trades if t["Result"] != "Open"]
                    bt_wins = sum(1 for t in bt_closed_trades if t["Result"] == "Win")
                    bt_win_rate = (bt_wins / len(bt_closed_trades) * 100) if bt_closed_trades else None

                    bt_equity_returns = bt_df["strategy_return_net"].dropna()
                    bt_sharpe = (
                        (bt_equity_returns.mean() / bt_equity_returns.std()) * np.sqrt(252)
                        if bt_equity_returns.std() != 0 else None
                    )

                    bt_running_max = bt_df["equity"].cummax()
                    bt_drawdown = ((bt_df["equity"] - bt_running_max) / bt_running_max) * 100
                    bt_max_dd = bt_drawdown.min()

                    bm1, bm2, bm3, bm4 = st.columns(4)

                    with bm1:
                        st.metric("Strategy Return", f"{bt_total_return:+.2f}%", f"vs Buy&Hold {bt_buy_hold_return:+.2f}%")

                    with bm2:
                        st.metric("CAGR", f"{bt_cagr:.2f}%" if bt_cagr is not None else "N/A")

                    with bm3:
                        st.metric("Win Rate", f"{bt_win_rate:.1f}%" if bt_win_rate is not None else "N/A")

                    with bm4:
                        st.metric("Max Drawdown", f"{bt_max_dd:.2f}%")

                    bm5, bm6, bm7 = st.columns(3)

                    with bm5:
                        st.metric("Sharpe Ratio", f"{bt_sharpe:.2f}" if bt_sharpe is not None else "N/A")

                    with bm6:
                        st.metric("Number of Trades", len(bt_trades))

                    with bm7:
                        st.metric("P&L (₹)", f"₹{bt_final_equity - bt_capital:+,.0f}")

                    # ─────────────────────────────────────────
# TRADE LOG
# ─────────────────────────────────────────

                    st.markdown("### 📋 Trade Log")

                    st.dataframe(
                        pd.DataFrame(bt_trades),
                        use_container_width="stretch",
                        hide_index=True
                    )

                    csv_bt = pd.DataFrame(bt_trades).to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "📥 Trade Log CSV Download",
                        csv_bt,
                        f"{sym}_backtest_trades.csv",
                        "text/csv",
                        key="backtest_csv_download"
                    )

                    if bt_total_return > bt_buy_hold_return:
                        st.success(
                            f"✅ {bt_strategy} ne is period me Buy & Hold ({bt_buy_hold_return:+.2f}%) ko outperform kiya."
                        )
                    else:
                        st.warning(
                            f"⚠️ Buy & Hold ({bt_buy_hold_return:+.2f}%) ne {bt_strategy} se better perform kiya is period me."
                        )

                    st.info(
                        "📌 Reality check: sirf ek stock, ek fixed period, single strategy parameters (20/50, 30/70 jaise "
                        "fixed thresholds — optimize nahi kiye). Ye ek simulation hai, kisi trading decision ka basis nahi."
                    )

                                    # ─────────────────────────────────────────
# FINANCIAL INTELLIGENCE DASHBOARD
# ─────────────────────────────────────────

                st.divider()
                st.subheader("🧭 Financial Intelligence Dashboard")

                st.caption(
                    "Upar bane saare modules ka ek-line verdict, ek jagah. Detail ke liye respective section "
                    "upar dekho — ye sirf quick-scan summary hai."
                )

                def _fid_badge(label, value_str, verdict):
                    """verdict: 'good' | 'warn' | 'bad' | 'neutral'"""
                    colors = {"good": "🟢", "warn": "🟡", "bad": "🔴", "neutral": "⚪"}
                    return {"Category": label, "Reading": value_str, "Signal": colors.get(verdict, "⚪")}


                fid_rows = []

                # Technical
                try:
                    fid_tech_verdict = "good" if rsi_val > 50 and latest["MACD"] > latest["MACD_Signal"] else (
                        "bad" if rsi_val < 40 and latest["MACD"] < latest["MACD_Signal"] else "neutral"
                    )
                    fid_rows.append(_fid_badge(
                        "📊 Technical", f"RSI {rsi_val:.0f}, {'Bullish' if latest['MACD'] > latest['MACD_Signal'] else 'Bearish'} MACD",
                        fid_tech_verdict
                    ))
                except NameError:
                    pass

                # Fundamental
                try:
                    if roe is not None:
                        fid_fund_verdict = "good" if roe * 100 > 15 else ("bad" if roe * 100 < 8 else "neutral")
                        fid_rows.append(_fid_badge("📘 Fundamental", f"ROE {roe*100:.1f}%", fid_fund_verdict))
                except NameError:
                    pass

                # Valuation
                try:
                    if pe_ratio is not None:
                        try:
                            fid_val_verdict = "good" if pe_ratio < sector_avg_pe_full * 0.9 else (
                                "bad" if pe_ratio > sector_avg_pe_full * 1.1 else "neutral"
                            )
                            fid_val_text = f"P/E {pe_ratio:.1f}x (sector avg {sector_avg_pe_full:.1f}x)"
                        except NameError:
                            fid_val_verdict = "good" if pe_ratio < 15 else ("bad" if pe_ratio > 40 else "neutral")
                            fid_val_text = f"P/E {pe_ratio:.1f}x"
                        fid_rows.append(_fid_badge("💹 Valuation", fid_val_text, fid_val_verdict))
                except NameError:
                    pass

                # Risk
                try:
                    fid_risk_verdict = "bad" if annualized_volatility > 40 else ("good" if annualized_volatility < 25 else "neutral")
                    fid_rows.append(_fid_badge("⚠️ Risk", f"Volatility {annualized_volatility:.1f}% (annualized)", fid_risk_verdict))
                except NameError:
                    pass

                # News
                try:
                    fid_news_verdict = "good" if nws_avg > 0.10 else ("bad" if nws_avg < -0.10 else "neutral")
                    fid_rows.append(_fid_badge("📰 News Sentiment", nws_overall, fid_news_verdict))
                except NameError:
                    pass

                # Macro
                try:
                    if vix_value is not None:
                        fid_macro_verdict = "good" if vix_value < 14 else ("bad" if vix_value > 20 else "neutral")
                        fid_rows.append(_fid_badge("🌍 Macro (VIX)", f"India VIX {vix_value:.1f}", fid_macro_verdict))
                except NameError:
                    pass

                # Smart Money
                try:
                    fid_sm_verdict = "good" if smart_money_score >= 65 else ("bad" if smart_money_score < 40 else "neutral")
                    fid_rows.append(_fid_badge("🏦 Smart Money", f"{smart_signal} ({smart_money_score}/100)", fid_sm_verdict))
                except NameError:
                    pass

                # Multi-Factor (overall)
                try:
                    if composite_score is not None:
                        fid_mf_verdict = "good" if composite_score >= 65 else ("bad" if composite_score < 50 else "neutral")
                        fid_rows.append(_fid_badge("🧬 Multi-Factor", f"{composite_score:.0f}/100 ({grade})", fid_mf_verdict))
                except NameError:
                    pass

                if fid_rows:

                    fid_df = pd.DataFrame(fid_rows)[["Signal", "Category", "Reading"]]

                    st.dataframe(
                        fid_df,
                        use_container_width="stretch",
                        hide_index=True
                    )

                    fid_good = sum(1 for r in fid_rows if r["Signal"] == "🟢")
                    fid_bad = sum(1 for r in fid_rows if r["Signal"] == "🔴")
                    fid_total = len(fid_rows)

                    fd1, fd2, fd3 = st.columns(3)
                    with fd1:
                        st.metric("Positive Signals", f"{fid_good}/{fid_total}")
                    with fd2:
                        st.metric("Negative Signals", f"{fid_bad}/{fid_total}")
                    with fd3:
                        fid_overall = "🟢 Favorable" if fid_good > fid_bad else ("🔴 Caution" if fid_bad > fid_good else "🟡 Mixed")
                        st.metric("Overall Lean", fid_overall)

                    st.caption(
                        "⚠️ Ye ek mechanical count hai (kitne categories positive vs negative), weighted decision nahi. "
                        "Poora context upar ke modules me hai — koi bhi ek signal akele decision ka basis nahi banana chahiye."
                    )

                else:
                    st.info(
                        "Dashboard banane ke liye upar wale modules abhi load nahi hue — pehle 'Analyze Stock' chalao."
                    )

# ─────────────────────────────────────────
# TAB 2: MULTI SCANNER
# ─────────────────────────────────────────
with tab2:
    render_advanced_market_scanner(get_stock_data)
    st.divider()
    
    st.markdown("### 🔭 Multi-Stock Scanner")
    st.caption("Ek saath multiple stocks analyze karo — Heap-based ranking")

    scanner_input = st.text_input(
        "Stocks daalo (comma separated)",
        value="RELIANCE,TCS,INFY,SBIN,MARUTI,ADANIENT,HDFCBANK,WIPRO",
        key="multi"
    )

    sc1, sc2 = st.columns(2)
    with sc1:
        scan_period = st.selectbox("Period", ["3mo", "6mo", "1y"], index=1, key="sp")
    with sc2:
        top_n = st.selectbox("Top N stocks", [3, 5, 10], index=1, key="tn")

    with st.expander("🔍 Fundamental Filters (optional)"):

        st.caption(
            "Defaults wide-open hain — koi filter apply nahi hoga jab tak tum values change na karo."
        )

        f1, f2, f3 = st.columns(3)

        with f1:
            max_pe_filter = st.number_input(
                "Max P/E", min_value=0.0, value=100.0, step=1.0, key="filter_max_pe"
            )
            min_roe_filter = st.number_input(
                "Min ROE (%)", min_value=-50.0, value=-50.0, step=1.0, key="filter_min_roe"
            )

        with f2:
            max_debt_equity_filter = st.number_input(
                "Max Debt/Equity", min_value=0.0, value=999.0, step=0.1, key="filter_max_de"
            )
            min_revenue_growth_filter = st.number_input(
                "Min Revenue Growth (%)", min_value=-100.0, value=-100.0, step=1.0, key="filter_min_rg"
            )

        with f3:
            min_market_cap_filter = st.number_input(
                "Min Market Cap (₹ Cr)", min_value=0.0, value=0.0, step=100.0, key="filter_min_mcap"
            )

        st.caption(
            "⚠️ Fundamental data fetch karne se scan thoda slow hoga (extra API calls per stock)."
        )

    if st.button("🚀 Scanner Chalao", key="scan_btn"):

        if not scanner_input:
            st.warning("Stocks daalo!")
        else:
            stocks_list = [s.strip().upper() for s in scanner_input.split(",") if s.strip()]
            st.markdown(f"**Scanning {len(stocks_list)} stocks...**")

            results = []
            heap_opportunities = []  # Min heap for top opportunities
            heap_risky = []          # Max heap for risky stocks

            progress_bar = st.progress(0)
            status = st.empty()

            for idx, stk in enumerate(stocks_list):
                try:
                    status.text(f"⏳ Analyzing {stk}... ({idx+1}/{len(stocks_list)})")
                    sym_s = stk if stk.endswith('.NS') else stk + '.NS'
                    df_s = get_stock_data(sym_s, scan_period)

                    if df_s.empty:
                        continue

                    delta = df_s['Close'].diff()
                    gain = delta.where(delta > 0, 0).rolling(14).mean()
                    loss = -delta.where(delta < 0, 0).rolling(14).mean()
                    rs = gain / loss
                    df_s['RSI'] = 100 - (100 / (1 + rs))

                    ema12 = df_s['Close'].ewm(span=12, adjust=False).mean()
                    ema26 = df_s['Close'].ewm(span=26, adjust=False).mean()
                    macd_line = ema12 - ema26
                    signal_line = macd_line.ewm(span=9, adjust=False).mean()
                    macd_s = pd.DataFrame({"MACD_12_26_9": macd_line, "MACDs_12_26_9": signal_line})
                    df_s['MACD'] = macd_s['MACD_12_26_9']
                    df_s['MACD_Signal'] = macd_s['MACDs_12_26_9']

                    lat = df_s.iloc[-1]
                    prev_s = df_s.iloc[-2]
                    chg = ((lat['Close'] - prev_s['Close']) / prev_s['Close']) * 100
                    rsi = lat['RSI']
                    w52 = ((lat['Close'] - df_s['Close'].min()) /
                           (df_s['Close'].max() - df_s['Close'].min()) * 100)

                    rsi_sc, macd_sc, risk_sc, trust = get_trust_scores(
                        rsi, lat['MACD'], lat['MACD_Signal'], w52)

                    signal = get_signal(rsi, w52, trust)

                                        # ─────────────────────────────────────────
                    # FUNDAMENTAL DATA (P/E, ROE, Debt/Equity, Revenue Growth, Market Cap)
                    # ─────────────────────────────────────────

                    fund_pe = None
                    fund_roe = None
                    fund_debt_equity = None
                    fund_revenue_growth = None
                    fund_market_cap_cr = None

                    try:
                        fund_ticker = yf.Ticker(sym_s)
                        finfo = fund_ticker.info

                        fund_pe = finfo.get("trailingPE")

                        raw_roe = finfo.get("returnOnEquity")
                        if raw_roe is not None:
                            fund_roe = raw_roe * 100

                        raw_de = finfo.get("debtToEquity")
                        if raw_de is not None:
                            # yfinance ka debtToEquity already percentage-scale hota hai (jaise 45.2 = 0.452 ratio)
                            fund_debt_equity = raw_de / 100

                        raw_mcap = finfo.get("marketCap")
                        if raw_mcap is not None:
                            fund_market_cap_cr = raw_mcap / 1e7

                        fund_financials = fund_ticker.financials

                        if fund_financials is not None and not fund_financials.empty:
                            if "Total Revenue" in fund_financials.index:
                                rev_row = fund_financials.loc["Total Revenue"]
                                if len(rev_row) >= 2:
                                    rev_latest_s = rev_row.iloc[0]
                                    rev_prev_s = rev_row.iloc[1]
                                    if pd.notna(rev_latest_s) and pd.notna(rev_prev_s) and rev_prev_s != 0:
                                        fund_revenue_growth = ((rev_latest_s - rev_prev_s) / abs(rev_prev_s)) * 100

                    except Exception:
                        pass

                    result = {
                        "Stock": stk,
                        "Price": f"₹{lat['Close']:.2f}",
                        "Change": f"{chg:+.2f}%",
                        "RSI": round(rsi, 1),
                        "52W%": f"{w52:.0f}%",
                        "Trust": round(trust, 0),
                        "Signal": signal,
                        "Stop Loss": f"₹{lat['Close'] * 0.95:.2f}",
                        "P/E": round(fund_pe, 2) if fund_pe is not None else None,
                        "ROE (%)": round(fund_roe, 2) if fund_roe is not None else None,
                        "Debt/Equity": round(fund_debt_equity, 2) if fund_debt_equity is not None else None,
                        "Revenue Growth (%)": round(fund_revenue_growth, 2) if fund_revenue_growth is not None else None,
                        "Market Cap (₹ Cr)": round(fund_market_cap_cr, 0) if fund_market_cap_cr is not None else None,
                    }
                    results.append(result)

                    # Heap operations — DSA!
                    # Max heap for opportunities (negate for max)
                    heapq.heappush(heap_opportunities, (-trust, stk, signal))
                    # Min heap for risky (low trust = risky)
                    heapq.heappush(heap_risky, (trust, stk, signal))

                except Exception:
                    pass

                progress_bar.progress((idx + 1) / len(stocks_list))

            status.empty()
            progress_bar.empty()

            if results:
                # Top opportunities from heap
                st.divider()
                st.markdown("###  Top Picks & Risk Alerts")

                top_opp = []
                temp_heap = heap_opportunities.copy()
                for _ in range(min(top_n, len(temp_heap))):
                    if temp_heap:
                        neg_trust, stk, sig = heapq.heappop(temp_heap)
                        top_opp.append((stk, -neg_trust, sig))

                top_risk = []
                temp_heap2 = heap_risky.copy()
                for _ in range(min(3, len(temp_heap2))):
                    if temp_heap2:
                        trust_val, stk, sig = heapq.heappop(temp_heap2)
                        top_risk.append((stk, trust_val, sig))

                col_opp, col_risk = st.columns(2)

                with col_opp:
                    st.markdown("#### 🟢 Top Opportunities")
                    for i, (stk, trust, sig) in enumerate(top_opp, 1):
                        st.success(f"#{i} **{stk}** — Trust: {trust:.0f}/100 | {sig}")

                with col_risk:
                    st.markdown("#### 🔴 Avoid These")
                    for i, (stk, trust, sig) in enumerate(top_risk, 1):
                        st.error(f"#{i} **{stk}** — Trust: {trust:.0f}/100 | {sig}")

                # Full results table
                st.divider()
                st.markdown("### 📊 Complete Scan Results")

                df_results = pd.DataFrame(results)

                # Color the trust column
                def color_trust(val):
                    if val >= 65:
                        return 'background-color: #1a3a1a; color: #00d68f'
                    elif val >= 40:
                        return 'background-color: #3a3a1a; color: #f0a500'
                    else:
                        return 'background-color: #3a1a1a; color: #ff4d6d'

                styled = df_results.style.map(color_trust, subset=['Trust'])
                st.dataframe(styled, use_container_width="stretch", hide_index=True)

                                # Export
                csv_scan = df_results.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "📥 Scan Results CSV Download",
                    csv_scan,
                    "scanner_results.csv",
                    "text/csv"
                )

                st.caption(f"✅ {len(results)}/{len(stocks_list)} stocks successfully scanned")

                # ─────────────────────────────────────────
                # FUNDAMENTAL SCREENER — FILTERED RESULTS
                # ─────────────────────────────────────────

                st.divider()
                st.markdown("### 🧮 Fundamental Screener — Filtered Results")

                filter_mask = pd.Series(True, index=df_results.index)

                if "P/E" in df_results.columns:
                    filter_mask &= df_results["P/E"].apply(
                        lambda x: x is not None and x <= max_pe_filter
                    )

                if "ROE (%)" in df_results.columns:
                    filter_mask &= df_results["ROE (%)"].apply(
                        lambda x: x is not None and x >= min_roe_filter
                    )

                if "Debt/Equity" in df_results.columns:
                    filter_mask &= df_results["Debt/Equity"].apply(
                        lambda x: x is not None and x <= max_debt_equity_filter
                    )

                if "Revenue Growth (%)" in df_results.columns:
                    filter_mask &= df_results["Revenue Growth (%)"].apply(
                        lambda x: x is not None and x >= min_revenue_growth_filter
                    )

                if "Market Cap (₹ Cr)" in df_results.columns:
                    filter_mask &= df_results["Market Cap (₹ Cr)"].apply(
                        lambda x: x is not None and x >= min_market_cap_filter
                    )

                filtered_df = df_results[filter_mask]

                if filtered_df.empty:
                    st.warning(
                        "⚠️ Koi stock in filters ko match nahi kar raha (ya fundamental data available nahi tha kuch stocks ke liye). "
                        "Filters relax karo ya expander me check karo."
                    )
                else:
                    st.success(f"✅ {len(filtered_df)}/{len(df_results)} stocks in filters pe match kar rahe hain.")

                    st.dataframe(
                        filtered_df,
                        use_container_width="stretch",
                        hide_index=True
                    )

                    csv_filtered = filtered_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        "📥 Filtered Results CSV Download",
                        csv_filtered,
                        "filtered_screener_results.csv",
                        "text/csv",
                        key="filtered_csv_download"
                    )

        # ====================================
# TAB 4 : AI COMPARISON
# ====================================

# ============================================================
# AI COMPARISON — EVIDENCE-BASED RESEARCH DASHBOARD
# ============================================================

with tab3:

    st.markdown("## AI Comparison & Research Intelligence")

    st.caption(
        "Evidence-based analysis of historical prices, "
        "technical indicators, available fundamentals and risk."
    )

    st.info(
        "Research and education only. Scores are heuristic assessments, "
        "not probabilities of profit or guaranteed investment outcomes."
    )

    # --------------------------------------------------------
    # 1. INPUTS — independent exchange selection and historical basis
    # --------------------------------------------------------

    period_options = {
        "1 month": "1mo",
        "3 months": "3mo",
        "6 months": "6mo",
        "1 year": "1y",
        "3 years": "3y",
        "5 years": "5y",
    }

    input_columns = st.columns([1.55, 0.8, 1.55, 0.8, 1.25])

    with input_columns[0]:
        stock1 = st.text_input(
            "First stock symbol",
            value="RELIANCE",
            placeholder="e.g. RELIANCE",
            key="cmp1"
        )

    with input_columns[1]:
        exchange1 = st.selectbox(
            "Exchange",
            ["NSE", "BSE"],
            key="cmp_exchange1"
        )

    with input_columns[2]:
        stock2 = st.text_input(
            "Second stock symbol",
            value="TCS",
            placeholder="e.g. TCS",
            key="cmp2"
        )

    with input_columns[3]:
        exchange2 = st.selectbox(
            "Exchange",
            ["NSE", "BSE"],
            key="cmp_exchange2"
        )

    with input_columns[4]:
        comparison_period_label = st.selectbox(
            "Historical period",
            list(period_options.keys()),
            index=3,
            key="cmp_period"
        )

    comparison_period = period_options[comparison_period_label]

    comparison_price_basis = st.radio(
        "Historical price basis",
        [
            "Adjusted Close (corporate actions adjusted)",
            "Unadjusted Close (raw closing price)",
        ],
        horizontal=True,
        key="cmp_price_basis",
        help=(
            "Adjusted uses Yahoo Finance auto-adjusted OHLC prices. "
            "Unadjusted uses raw Close prices. Both stocks use the same selected basis."
        )
    )
    comparison_auto_adjust = comparison_price_basis.startswith("Adjusted")

    # --------------------------------------------------------
    # 2. CONFIGURABLE FACTOR WEIGHTS
    # --------------------------------------------------------

    with st.expander(
        "Scoring methodology & configurable weights",
        expanded=False
    ):

        st.caption(
            "Weights affect the research score only. "
            "Missing factor scores are excluded and the remaining "
            "weights are normalized."
        )

        scoring_weights = {}

        weight_columns = st.columns(2)

        for index, (factor, default_weight) in enumerate(
            FACTOR_WEIGHTS.items()
        ):

            with weight_columns[index % 2]:

                scoring_weights[factor] = st.number_input(
                    factor + " weight",
                    min_value=0.0,
                    max_value=100.0,
                    value=float(default_weight),
                    step=1.0,
                    key="cmp_weight_" + factor
                )

        st.markdown("**Scoring interpretation**")

        st.write(
            "Trend & Momentum: moving averages, RSI, MACD and returns."
        )

        st.write(
            "Business Quality: available profitability metrics."
        )

        st.write(
            "Growth: available revenue and earnings growth."
        )

        st.write(
            "Valuation: broad P/E and P/B thresholds."
        )

        st.write(
            "Financial Strength: available debt, liquidity and cash-flow metrics."
        )

        st.write(
            "Risk Control: historical volatility, drawdown and ATR."
        )

        st.write(
            "Data Confidence: observation count and factor-data coverage."
        )

        st.warning(
            "These are transparent research heuristics. "
            "They are not statistically calibrated predictions."
        )

    # --------------------------------------------------------
    # 3. FETCH DATA AND RUN THE RESEARCH ENGINE
    # --------------------------------------------------------

    run_analysis = st.button(
    "Run / Refresh Evidence Analysis",
    type="primary",
    use_container_width="stretch",
    key="cmp_run_evidence"
)

    if run_analysis:

        # A new run invalidates the previous comparison so old charts/memos
        # cannot be mistaken for the newly selected tickers or price basis.
        st.session_state.pop("ai_comparison_results", None)
        st.session_state.pop("ai_comparison_memo", None)

        symbol1 = stock1.strip().upper()
        symbol2 = stock2.strip().upper()

        if not symbol1 or not symbol2:

            st.error("Enter both stock symbols.")

        else:

            try:

                yf_symbol1 = normalize_comparison_symbol(symbol1, exchange1)
                yf_symbol2 = normalize_comparison_symbol(symbol2, exchange2)

                if yf_symbol1 == yf_symbol2:

                    st.error(
                        "Choose two different stocks for comparison."
                    )

                else:

                    results = []

                    with st.spinner(
                        "Fetching market data and calculating research metrics..."
                    ):

                        # Benchmark data is optional.
                        try:

                            benchmark = get_stock_data(
                                "^NSEI",
                                comparison_period,
                                auto_adjust=comparison_auto_adjust
                            )

                        except Exception:

                            benchmark = pd.DataFrame()

                                                    # Normalize benchmark dates to match cleaned stock histories.
                        if isinstance(benchmark, pd.DataFrame) and not benchmark.empty:
                            benchmark, _ = clean_history(benchmark)

                        timeline_items = []
                        all_history_warnings = []

                        for display_symbol, exchange_label, yf_symbol in [
                            (symbol1, exchange1, yf_symbol1),
                            (symbol2, exchange2, yf_symbol2)
                        ]:

                            ticker = yf.Ticker(yf_symbol)

                            # Historical OHLCV — cached and on the same selected price basis.
                            try:
                                raw_history = get_stock_data(
                                    yf_symbol,
                                    comparison_period,
                                    auto_adjust=comparison_auto_adjust
                                )
                            except Exception:
                                raw_history = pd.DataFrame()

                            history, history_warnings = clean_history(raw_history)
                            timeline_label = f"{display_symbol} ({exchange_label})"
                            timeline_items.append({
                                "symbol": display_symbol,
                                "label": timeline_label,
                                "exchange": exchange_label,
                                "ticker_symbol": yf_symbol,
                                "history": history,
                                "warnings": history_warnings,
                            })
                            all_history_warnings.extend(
                                [f"{timeline_label}: {warning}" for warning in history_warnings]
                            )

                            # Fundamental profile.
                            try:

                                info = ticker.info or {}

                            except Exception:

                                info = {}

                            # Income statement.
                            try:

                                financials = ticker.financials

                            except Exception:

                                financials = pd.DataFrame()

                            research = analyze_stock(
                                symbol=display_symbol,
                                history=history,
                                info=info,
                                financials=financials,
                                benchmark=(
                                    benchmark
                                    if not benchmark.empty
                                    else None
                                )
                            )

                            research["symbol"] = display_symbol
                            research["ticker_symbol"] = yf_symbol

                            research["weighted_score"] = (
                                weighted_research_score(
                                    research.get("factors", {}),
                                    scoring_weights
                                )
                            )

                            results.append(research)

                    history1 = timeline_items[0]["history"] if timeline_items else pd.DataFrame()
                    history2 = timeline_items[1]["history"] if len(timeline_items) > 1 else pd.DataFrame()
                    label1 = timeline_items[0]["label"] if timeline_items else symbol1
                    label2 = timeline_items[1]["label"] if len(timeline_items) > 1 else symbol2

                    chart_metrics1 = calculate_price_metrics(history1)
                    chart_metrics2 = calculate_price_metrics(history2)
                    chart_divergence = divergence_evidence(history1, history2)
                    chart_ai_evidence = ai_evidence_payload(
                        label1=label1,
                        metrics1=chart_metrics1,
                        label2=label2,
                        metrics2=chart_metrics2,
                        divergence=chart_divergence,
                        price_basis=comparison_price_basis,
                        requested_period=comparison_period_label,
                        data_warnings=all_history_warnings,
                    )

                    st.session_state[
                        "ai_comparison_results"
                    ] = {
                        "stocks": results,
                        "period": comparison_period,
                        "period_label": comparison_period_label,
                        "weights": scoring_weights,
                        "price_basis": comparison_price_basis,
                        "auto_adjust": comparison_auto_adjust,
                        "timeline": timeline_items,
                        "chart_metrics": {
                            label1: chart_metrics1,
                            label2: chart_metrics2,
                        },
                        "divergence": chart_divergence,
                        "ai_evidence": chart_ai_evidence,
                        "history_warnings": all_history_warnings,
                        "fetched_at": pd.Timestamp.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )
                    }

                    # New data means any old AI memo is stale.
                    st.session_state.pop(
                        "ai_comparison_memo",
                        None
                    )

            except Exception as exc:

                st.error(
                    "Research analysis could not be completed. "
                    "Check the market-data connection and stock symbols."
                )

                st.caption(str(exc))

    # --------------------------------------------------------
    # 4. DISPLAY RESULTS
    # --------------------------------------------------------

        # ============================================================
    # 4. DISPLAY RESULTS — SAFE RENDERING
    # ============================================================

    saved_results = st.session_state.get(
        "ai_comparison_results"
    )

    stocks = []
    period_used = None
    fetched_at = None

    if isinstance(saved_results, dict):

        raw_stocks = saved_results.get("stocks", [])

        if isinstance(raw_stocks, list):
            stocks = [
                item
                for item in raw_stocks
                if isinstance(item, dict)
                and item.get("symbol")
            ]

        period_used = saved_results.get("period")
        fetched_at = saved_results.get("fetched_at")

    if not stocks:

        st.info(
            "Enter two stock symbols and click "
            "'Run Evidence Analysis' to calculate the comparison."
        )

    else:

        # --------------------------------------------------------
        # Analysis timestamp
        # --------------------------------------------------------

        if fetched_at:
            st.caption(
                f"Analysis data fetched at: {fetched_at} "
                "(local machine time)"
            )

        # --------------------------------------------------------
        # Interactive dual-stock timeline and computed statistics
        # --------------------------------------------------------

        timeline_items = saved_results.get("timeline", []) if isinstance(saved_results, dict) else []
        chart_metrics = saved_results.get("chart_metrics", {}) if isinstance(saved_results, dict) else {}
        history_warnings = saved_results.get("history_warnings", []) if isinstance(saved_results, dict) else []
        saved_price_basis = saved_results.get("price_basis", "Adjusted Close (corporate actions adjusted)")
        saved_period_label = saved_results.get("period_label", period_used or "Selected period")

        st.markdown("---")
        st.markdown("### Interactive Dual-Stock Timeline")
        st.caption(
            f"Period: {saved_period_label} · Price basis: {saved_price_basis}. "
            "Total return uses each stock's own first and last valid observations; "
            "normalized comparison uses common valid dates only."
        )

        valid_timeline_items = [
            item for item in timeline_items
            if isinstance(item, dict)
            and isinstance(item.get("history"), pd.DataFrame)
            and not item["history"].empty
        ]

        if len(valid_timeline_items) < 2:
            st.warning(
                "Timeline data is unavailable for one or both stocks. Check the ticker, exchange, "
                "history availability and data-quality warnings, then run the comparison again."
            )
            if history_warnings:
                with st.expander("Timeline data-quality warnings", expanded=True):
                    for warning in dict.fromkeys(history_warnings):
                        st.warning(warning)
        else:
            timeline1, timeline2 = valid_timeline_items[:2]
            chart_mode = st.radio(
                "Chart mode",
                ["Actual closing prices", "Normalized performance (start = 100)"],
                horizontal=True,
                key="cmp_timeline_mode",
                help=(
                    "Actual prices show rupee closing prices. Normalized performance rebases both stocks "
                    "to 100 on the first shared valid date; share prices themselves do not measure which stock performed better."
                )
            )

            try:
                timeline_figure, chart_warnings = build_timeline_figure(
                    timeline1["history"],
                    timeline2["history"],
                    timeline1["label"],
                    timeline2["label"],
                    mode=chart_mode,
                )
                st.plotly_chart(
                    timeline_figure,
                    use_container_width="stretch",
                    key="cmp_dual_stock_timeline"
                )
                st.caption(
                    "Hover for trading date, Close price and daily change. Plotly's toolbar supports zoom, pan and reset; "
                    "the bottom range slider supports range selection. Long data gaps are shown as broken lines, not filled prices."
                )
            except ValueError as chart_error:
                chart_warnings = [str(chart_error)]
                st.warning(
                    f"Chart could not be drawn in the selected mode: {chart_error} "
                    "Try Actual closing prices if the stocks do not have enough common trading dates."
                )

            # The current original Close is shown separately for each ticker.
            price_columns = st.columns(2)
            for price_column, item in zip(price_columns, [timeline1, timeline2]):
                item_metrics = calculate_price_metrics(item["history"])
                with price_column:
                    st.metric(
                        f"Latest Close — {item['label']}",
                        (
                            f"₹{item_metrics['last_close']:,.2f}"
                            if item_metrics.get("valid") else "N/A"
                        ),
                        (
                            f"{item_metrics['total_return']:+.2%} total return"
                            if item_metrics.get("valid") else None
                        ),
                    )
                    if item_metrics.get("valid"):
                        st.caption(
                            f"First valid observation: {item_metrics['first_date']} · "
                            f"Last valid observation: {item_metrics['last_date']} · "
                            f"{item_metrics['observations']} observations"
                        )

            st.markdown("#### Historical Performance & Risk Statistics")
            stat_columns = st.columns(2)
            for stat_column, item in zip(stat_columns, [timeline1, timeline2]):
                item_metrics = calculate_price_metrics(item["history"])
                with stat_column:
                    st.markdown(f"**{item['label']}**")
                    if not item_metrics.get("valid"):
                        st.info(item_metrics.get("reason", "Insufficient valid history."))
                        continue
                    m1, m2 = st.columns(2)
                    m3, m4 = st.columns(2)
                    m1.metric("Total return", f"{item_metrics['total_return']:+.2%}")
                    annualized = item_metrics.get("annualized_return")
                    m2.metric("Annualized return", f"{annualized:+.2%}" if annualized is not None else "N/A")
                    m3.metric("Maximum drawdown", f"{item_metrics['max_drawdown']:.2%}")
                    volatility = item_metrics.get("annualized_volatility")
                    m4.metric("Annualized volatility", f"{volatility:.2%}" if volatility is not None else "N/A")
                    st.caption(
                        f"Maximum drawdown peak: {item_metrics['drawdown_peak_date']} · "
                        f"Trough: {item_metrics['drawdown_trough_date']}"
                    )
                    if annualized is None:
                        st.caption("Annualized return is not shown because the observed date span is under one year.")

            combined_warnings = list(dict.fromkeys(list(history_warnings) + list(chart_warnings)))
            if combined_warnings:
                with st.expander("Timeline data-quality warnings", expanded=True):
                    for warning in combined_warnings:
                        st.warning(warning)

        st.markdown("---")
        st.markdown("### Research Score Comparison")

        score_columns = st.columns(len(stocks))

        for index, research in enumerate(stocks):

            with score_columns[index]:

                symbol = research["symbol"]

                score_info = research.get(
                    "weighted_score",
                    {}
                )

                if not isinstance(score_info, dict):
                    score_info = {}

                score = pd.to_numeric(
                    score_info.get("score"),
                    errors="coerce"
                )

                st.markdown(f"#### {symbol}")

                st.metric(
                    "Research score",
                    (
                        f"{score:.1f}/100"
                        if pd.notna(score)
                        else "N/A"
                    )
                )

                st.caption(
                    "Available configured weight: "
                    f"{score_info.get('available_weight_pct', 0):.1f}%"
                )

                st.caption(
                    "Source: Yahoo Finance, when data is available."
                )

        # --------------------------------------------------------
        # Factor comparison
        # --------------------------------------------------------

        st.markdown("### Factor Breakdown")

        factor_names = list(FACTOR_WEIGHTS.keys())
        factor_rows = []

        for factor in factor_names:

            row = {"Factor": factor}

            for research in stocks:

                value = research.get(
                    "factors",
                    {}
                ).get(factor)

                row[research["symbol"]] = (
                    round(float(value), 2)
                    if value is not None
                    and pd.notna(value)
                    else None
                )

            factor_rows.append(row)

        factor_df = pd.DataFrame(factor_rows)

        st.dataframe(
            factor_df,
            use_container_width="stretch",
            hide_index=True
        )

        # --------------------------------------------------------
        # Per-stock research details
        # --------------------------------------------------------

        st.markdown("### Technical & Fundamental Evidence")

        stock_tabs = st.tabs(
            [research["symbol"] for research in stocks]
        )

        for stock_tab, research in zip(stock_tabs, stocks):

            with stock_tab:

                metrics = research.get("metrics", {})

                if metrics:

                    metrics_df = pd.DataFrame(
                        [
                            {
                                "Metric": metric,
                                "Value": value
                            }
                            for metric, value in metrics.items()
                        ]
                    )

                    st.dataframe(
                        metrics_df,
                        use_container_width="stretch",
                        hide_index=True
                    )

                else:

                    st.warning(
                        "Historical metrics are unavailable."
                    )

                # Latest observation and freshness
                latest_date = research.get("latest_date")

                if latest_date:

                    latest_dt = pd.to_datetime(
                        latest_date,
                        errors="coerce"
                    )

                    if pd.notna(latest_dt):

                        observation_day = latest_dt.date()

                        age_days = (
                            pd.Timestamp.now().date()
                            - observation_day
                        ).days

                        st.caption(
                            f"Latest historical observation: "
                            f"{observation_day}"
                        )

                        if age_days < 0:

                            st.warning(
                                "Observation date is in the future. "
                                "Verify the source data."
                            )

                        elif age_days > 7:

                            st.warning(
                                f"Data may be stale: "
                                f"{age_days} calendar days old."
                            )

                        else:

                            st.caption(
                                f"Observation is {age_days} "
                                "calendar day(s) old."
                            )

                    else:

                        st.warning(
                            "Observation date could not be validated."
                        )

                else:

                    st.warning(
                        "Observation date is unavailable."
                    )

                # Factor score contributions
                score_info = research.get(
                    "weighted_score",
                    {}
                )

                contributions = score_info.get(
                    "contributions",
                    {}
                )

                st.markdown("#### Score Contributions")

                if contributions:

                    contribution_rows = []

                    for factor, details in contributions.items():

                        contribution_rows.append(
                            {
                                "Factor": factor,
                                "Score": details["score"],
                                "Effective Weight (%)": round(
                                    details["effective_weight_pct"],
                                    2
                                ),
                                "Points Contributed": round(
                                    details["points_contributed"],
                                    2
                                )
                            }
                        )

                    st.dataframe(
                        pd.DataFrame(contribution_rows),
                        use_container_width="stretch",
                        hide_index=True
                    )

                else:

                    st.info(
                        "Insufficient data to calculate factor contributions."
                    )

                # Bull / Base / Bear scenarios
                st.markdown("#### Bull, Base & Bear Scenarios")

                scenarios = research.get("scenarios", {})

                scenario_columns = st.columns(3)

                for column, scenario_name in zip(
                    scenario_columns,
                    ["Bull", "Base", "Bear"]
                ):

                    with column:

                        scenario = scenarios.get(
                            scenario_name,
                            {}
                        )

                        st.markdown(f"##### {scenario_name}")

                        st.write("**Assumptions**")
                        st.write(
                            scenario.get(
                                "Assumptions",
                                "Unavailable"
                            )
                        )

                        st.write("**Evidence**")
                        st.write(
                            scenario.get(
                                "Evidence",
                                "Unavailable"
                            )
                        )

                        st.write("**Invalidation**")
                        st.write(
                            scenario.get(
                                "Invalidation",
                                "Unavailable"
                            )
                        )

                # Reliability and missing-data warnings
                warnings = research.get("warnings", [])

                if warnings:

                    with st.expander(
                        "Data limitations and warnings",
                        expanded=True
                    ):

                        for warning in warnings:
                            st.warning(warning)

        # --------------------------------------------------------
        # Position sizing
        # --------------------------------------------------------

        st.markdown("---")
        st.markdown("### Illustrative Position-Sizing Assistant")

        st.caption(
            "Research scenario only. Stop execution is not guaranteed; "
            "gaps, slippage and costs can increase losses."
        )

        selected_stock = st.selectbox(
            "Stock for position-sizing scenario",
            [research["symbol"] for research in stocks],
            key="cmp_position_stock"
        )

        selected_research = next(
            research
            for research in stocks
            if research["symbol"] == selected_stock
        )

        selected_metrics = selected_research.get(
            "metrics",
            {}
        )

        p1, p2, p3 = st.columns(3)

        with p1:

            capital = st.number_input(
                "Portfolio capital (₹)",
                min_value=1000.0,
                value=100000.0,
                step=5000.0,
                key="cmp_position_capital"
            )

        with p2:

            risk_budget_pct = st.number_input(
                "Risk budget (%)",
                min_value=0.1,
                max_value=5.0,
                value=1.0,
                step=0.1,
                key="cmp_risk_budget"
            )

        with p3:

            max_exposure_pct = st.number_input(
                "Maximum exposure (%)",
                min_value=1.0,
                max_value=100.0,
                value=20.0,
                step=1.0,
                key="cmp_max_exposure"
            )

        position_result = calculate_position_size(
            price=selected_metrics.get("Price"),
            atr=selected_metrics.get("ATR14"),
            capital=capital,
            risk_budget_pct=risk_budget_pct,
            max_exposure_pct=max_exposure_pct,
            atr_multiple=2.0
        )

        if position_result.get("available"):

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Illustrative quantity",
                position_result["illustrative_quantity"]
            )

            c2.metric(
                "Estimated exposure",
                f"₹{position_result['estimated_exposure']:,.2f}"
            )

            c3.metric(
                "Scenario loss",
                f"₹{position_result['estimated_stop_scenario_loss']:,.2f}"
            )

            st.caption(
                "Hypothetical stop reference: "
                f"₹{position_result['illustrative_stop_reference']:,.2f}"
            )

            st.warning(position_result["warning"])

        else:

            st.info(
                position_result.get(
                    "reason",
                    "Position-sizing inputs are unavailable."
                )
            )

        # --------------------------------------------------------
        # CSV export
        # --------------------------------------------------------

        st.markdown("---")

        export_rows = []

        for research in stocks:

            symbol = research["symbol"]

            for metric, value in research.get(
                "metrics",
                {}
            ).items():

                export_rows.append(
                    {
                        "Stock": symbol,
                        "Category": "Metric",
                        "Name": metric,
                        "Value": value
                    }
                )

            for factor, value in research.get(
                "factors",
                {}
            ).items():

                export_rows.append(
                    {
                        "Stock": symbol,
                        "Category": "Factor",
                        "Name": factor,
                        "Value": value
                    }
                )

            score = research.get(
                "weighted_score",
                {}
            ).get("score")

            export_rows.append(
                {
                    "Stock": symbol,
                    "Category": "Research",
                    "Name": "Research Score",
                    "Value": score
                }
            )

        export_df = pd.DataFrame(export_rows)

        st.download_button(
            "Download Research Results (CSV)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="bharatfinai_ai_comparison.csv",
            mime="text/csv",
            key="cmp_export_csv"
        )

        # --------------------------------------------------------
        # Single-provider AI research memo
        # --------------------------------------------------------

        st.markdown("---")
        st.markdown("### AI Research Memo")

        st.caption(
            "Uses the configured Groq model. This is not independent "
            "multi-model consensus."
        )

        if st.button(
            "Generate AI Research Memo",
            key="cmp_generate_ai_memo"
        ):

            try:

                try:
                    memo_api_key = st.secrets.get("GROQ_API_KEY")
                except Exception:
                    memo_api_key = None

                memo_api_key = (
                    memo_api_key
                    or os.getenv("GROQ_API_KEY")
                )

                if not memo_api_key:

                    st.error("GROQ_API_KEY is not configured.")

                else:

                    memo_facts = []

                    for research in stocks:

                        memo_facts.append(
                            {
                                "symbol": research["symbol"],
                                "metrics": research.get("metrics", {}),
                                "factors": research.get("factors", {}),
                                "scenarios": research.get("scenarios", {}),
                                "warnings": research.get("warnings", [])
                            }
                        )

                    timeline_evidence = (
                        st.session_state.get("ai_comparison_results", {}).get("ai_evidence", {})
                    )

                    prompt = f"""
You are a cautious Indian equity research analyst.

Use only the supplied research data:
{memo_facts}

Computed historical timeline statistics and divergence evidence:
{timeline_evidence}

Explain relative historical performance, the supplied maximum drawdowns and their peak/trough dates,
volatility differences, and periods of relative-performance divergence. Use only dates and statistics
present in the supplied evidence. The chart alone does not establish why a price moved; do not invent
causes, market events, price history, exact turning points, targets, catalysts or future prices. Only
mention a cause if it is explicitly supported by supplied research/news data; otherwise state that the
cause cannot be established from these chart statistics alone.

Do not invent fundamentals, news, targets or catalysts. Explain Bull, Base and Bear cases, material risks,
missing evidence, and what could change each assessment. Distinguish historical observations from future
scenarios. Do not promise returns or label a research score as probability of profit. Do not declare a
future winner or guaranteed outcome.

Write in clear Hinglish with these headings:
1. Executive Summary
2. Historical Performance & Divergence
3. Drawdowns and Volatility
4. Bull, Base and Bear Scenarios
5. Major Risks and Missing Evidence
6. Limitations

This is educational research, not personalized financial advice.
"""

                    with st.spinner(
                        "Generating AI research memo..."
                    ):

                        client = Groq(
                            api_key=memo_api_key,
                            timeout=30.0,
                            max_retries=1
                        )

                        response = client.chat.completions.create(
                            model="openai/gpt-oss-120b",
                            messages=[
                                {
                                    "role": "user",
                                    "content": prompt
                                }
                            ],
                            max_tokens=1400,
                            temperature=0.2
                        )

                        memo = (
                            response.choices[0]
                            .message.content
                        )

                        if not memo:
                            raise ValueError(
                                "The AI provider returned an empty response."
                            )

                        st.session_state[
                            "ai_comparison_memo"
                        ] = memo

            except Exception as exc:

                st.error(
                    "The research memo could not be generated."
                )

                st.caption(str(exc))

        memo = st.session_state.get(
            "ai_comparison_memo"
        )

        if memo:

            st.markdown(memo)

            st.download_button(
                "Download AI Research Memo",
                data=memo.encode("utf-8"),
                file_name="bharatfinai_ai_research_memo.txt",
                mime="text/plain",
                key="cmp_download_memo"
            )

        st.caption(
            "Historical estimates and AI interpretations cannot "
            "guarantee future market outcomes."
        )
# -----------------------------------
# PORTFOLIO TRACKER UPGRADE
# -----------------------------------

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Portfolio Tracker")

df_port = pd.read_csv(PORTFOLIO_FILE)

if len(df_port) > 0:
    portfolio_rows = []
    total_investment = 0
    current_value = 0

    for _, row in df_port.iterrows():
        symbol = str(row["Symbol"]).upper()
        qty = float(row["Quantity"])
        buy_price = float(row["BuyPrice"])

        try:
            yf_symbol = symbol if symbol.endswith(".NS") else symbol + ".NS"
            hist = yf.Ticker(yf_symbol).history(period="5d")

            if not hist.empty:
                current_price = hist["Close"].iloc[-1]
                investment = qty * buy_price
                value = qty * current_price
                pnl = value - investment
                pnl_pct = (pnl / investment) * 100 if investment > 0 else 0

                total_investment += investment
                current_value += value

                portfolio_rows.append({
                    "Stock": symbol,
                    "Qty": qty,
                    "Buy": round(buy_price, 2),
                    "Current": round(current_price, 2),
                    "Investment": round(investment, 2),
                    "Value": round(value, 2),
                    "P/L ₹": round(pnl, 2),
                    "P/L %": round(pnl_pct, 2)
                })

        except Exception:
            pass

    if portfolio_rows:
        portfolio_df = pd.DataFrame(portfolio_rows)

        total_pnl = current_value - total_investment
        total_pnl_pct = (total_pnl / total_investment) * 100 if total_investment > 0 else 0

        st.sidebar.metric("Total Investment", f"₹{total_investment:,.2f}")
        st.sidebar.metric("Current Value", f"₹{current_value:,.2f}")
        st.sidebar.metric("Profit / Loss", f"₹{total_pnl:,.2f}", f"{total_pnl_pct:.2f}%")

        st.sidebar.dataframe(portfolio_df, use_container_width="stretch")
    else:
        st.sidebar.info("Portfolio empty hai.")
else:
    st.sidebar.info("No stocks added.")

            # -----------------------------------
# WATCHLIST SCANNER
# -----------------------------------

st.sidebar.markdown("---")
st.sidebar.markdown("### 👀 Watchlist Scanner")

watch_df = pd.read_csv(WATCHLIST_FILE)

signals = []

for stock in watch_df["Symbol"]:
    try:
        symbol = str(stock).upper()

        yf_symbol = symbol if symbol.endswith(".NS") else symbol + ".NS"

        df = yf.Ticker(yf_symbol).history(period="6mo")

        if len(df) < 50:
            continue

        delta = df["Close"].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = -delta.where(delta < 0, 0).rolling(14).mean()
        rs = gain / loss
        df["RSI"] = 100 - (100 / (1 + rs))
        current = df["Close"].iloc[-1]
        sma50 = df["Close"].rolling(50).mean().iloc[-1]
        rsi = df["RSI"].iloc[-1]

        signal = "HOLD"

        score = 50

        if current > sma50:
            score += 20

        if rsi < 70:
            score += 15

        if rsi > 40:
            score += 15

        if current > sma50 and rsi < 70:
            signal = "BUY"

        elif current < sma50 and rsi > 30:
            signal = "AVOID"

        signals.append({
    "Stock": symbol,
    "Price": round(current, 2),
    "RSI": round(rsi, 1),
    "Signal": signal,
    "Score": score
})

    except:
        pass

if signals:

    watchlist_table = pd.DataFrame(signals)

    watchlist_table = watchlist_table.sort_values(
        by="Score",
        ascending=False
    )

    # --------------------------------
# WATCHLIST BATTLE ROYALE
# --------------------------------

watchlist_table = []

if len(watchlist_table) >= 3:

    top1 = watchlist_table.iloc[0]
    top2 = watchlist_table.iloc[1]
    top3 = watchlist_table.iloc[2]

    st.sidebar.markdown("### Watchlist Battle Royale")

    st.sidebar.success(
        f"🥇 #1 {top1['Stock']} | Score: {top1['Score']}"
    )

    st.sidebar.info(
        f"🥈 #2 {top2['Stock']} | Score: {top2['Score']}"
    )

    st.sidebar.warning(
        f"🥉 #3 {top3['Stock']} | Score: {top3['Score']}"
    )

    st.sidebar.caption(
        "AI ranked opportunities from your watchlist."
    )

    st.sidebar.dataframe(
        watchlist_table,
        use_container_width="stretch"
    )

    top_pick = watchlist_table.iloc[0]

    oversold_stocks = watchlist_table[watchlist_table["RSI"] < 40]

st.sidebar.markdown("### 🚨 Oversold Alerts")

import pandas as pd

oversold_stocks = pd.DataFrame()

if not oversold_stocks.empty:
    for _, row in oversold_stocks.iterrows():
        st.sidebar.warning(
            f"🚨 {row['Stock']} oversold zone me hai | RSI: {row['RSI']}"
        )
else:
    st.sidebar.info("Abhi koi oversold opportunity nahi mili.")

st.sidebar.markdown("### Top Watchlist Pick")

import pandas as pd

if "top_pick" not in locals():
    top_pick = {"Score": 0, "Stock": "N/A"}


if top_pick["Score"] >= 80:
    st.sidebar.success(
        f"🟢 {top_pick['Stock']} strongest opportunity hai | Score: {top_pick['Score']}"
    )
elif top_pick["Score"] >= 60:
    st.sidebar.info(
        f"🟡 {top_pick['Stock']} decent watchlist pick hai | Score: {top_pick['Score']}"
    )
else:
    st.sidebar.warning(
        f"⚠️ Abhi strong opportunity nahi hai | Best: {top_pick['Stock']} | Score: {top_pick['Score']}"
    )

# -----------------------------------
# AI PORTFOLIO ADVISOR
# -----------------------------------

st.sidebar.markdown("---")
st.sidebar.markdown("### 🧠 AI Portfolio Advisor")

try:
    if "portfolio_df" in locals() and not portfolio_df.empty:
        best_stock = portfolio_df.sort_values("P/L %", ascending=False).iloc[0]
        worst_stock = portfolio_df.sort_values("P/L %", ascending=True).iloc[0]

        st.sidebar.success(
            f"🏆 Best: {best_stock['Stock']} ({best_stock['P/L %']}%)"
        )

        st.sidebar.error(
            f"⚠️ Weak: {worst_stock['Stock']} ({worst_stock['P/L %']}%)"
        )

        # Portfolio Health Score

        health_score = 0

        if len(portfolio_df) >= 3:
            health_score += 30

        if worst_stock["P/L %"] > -10:
            health_score += 30

        if best_stock["P/L %"] > 0:
            health_score += 40

        st.sidebar.markdown("### ❤️ Portfolio Health")

        if health_score >= 80:
            st.sidebar.success(f"{health_score}/100 Excellent")
        elif health_score >= 60:
            st.sidebar.info(f"{health_score}/100 Good")
        elif health_score >= 40:
            st.sidebar.warning(f"{health_score}/100 Average")
        else:
            st.sidebar.error(f"{health_score}/100 Weak")

        if len(portfolio_df) < 3:
            st.sidebar.warning("Diversification low hai. 3-5 stocks rakho.")
        else:
            st.sidebar.info("Portfolio diversification decent hai.")

        if worst_stock["P/L %"] < -10:
            st.sidebar.warning(
                f"{worst_stock['Stock']} me loss high hai. Review karo."
            )

        if best_stock["P/L %"] > 10:
            st.sidebar.success(
                f"{best_stock['Stock']} strong performer hai. Hold/Trail SL."
            )

            # Portfolio Rebalancing Advisor
        st.sidebar.markdown("### ⚖️ Rebalancing Advisor")

        if worst_stock["P/L %"] < -10:
            st.sidebar.warning(
                f"📉 Reduce: {worst_stock['Stock']} exposure by 10-15%"
            )

        if best_stock["P/L %"] > 0:
            st.sidebar.success(
                f"📈 Increase/Hold: {best_stock['Stock']} strong hai"
            )

        if len(portfolio_df) < 5:
            st.sidebar.info(
                "🏦 Add 1-2 new sectors: Banking, FMCG, Auto ya Pharma"
            )

        st.sidebar.caption("Goal: loss control + diversification improve karna.")

    else:
        st.sidebar.info("Portfolio advisor ke liye stocks add karo.")

except Exception as e:
    st.sidebar.error(f"Advisor Error: {e}")

    # -----------------------------------
# MARKET MOOD INDEX
# -----------------------------------

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Market Mood Index")

try:
    nifty = yf.Ticker("^NSEI").history(period="5d")

    if not nifty.empty:
        nifty_change = (
            (nifty["Close"].iloc[-1] - nifty["Close"].iloc[-2])
            / nifty["Close"].iloc[-2]
        ) * 100

        if nifty_change > 0.5:
            st.sidebar.success(f"🟢 Bullish Market | NIFTY: {nifty_change:.2f}%")
        elif nifty_change < -0.5:
            st.sidebar.error(f"🔴 Bearish Market | NIFTY: {nifty_change:.2f}%")
        else:
            st.sidebar.warning(f"🟡 Sideways Market | NIFTY: {nifty_change:.2f}%")

except Exception as e:
    st.sidebar.info("Market mood data unavailable.")

    # -----------------------------------
# EXPORT REPORT
# -----------------------------------

st.sidebar.markdown("---")
st.sidebar.markdown("### 📄 Export Report")

if "best_stock" not in locals():
    best_stock = {"Stock": "N/A", "P/L %": 0}

if "worst_stock" not in locals():
    worst_stock = {"Stock": "N/A", "P/L %": 0}
    
if "best_stock" not in locals():
    best_stock = {"Stock": "N/A", "P/L %": 0}

if "worst_stock" not in locals():
    worst_stock = {"Stock": "N/A", "P/L %": 0}

if "portfolio_df" not in locals():
    portfolio_df = []

report = f"""
BHARATFINAI REPORT

Portfolio Health Score : {health_score}/100

Best Stock : {best_stock['Stock']}
Worst Stock : {worst_stock['Stock']}

Diversification Status :
{"Good" if len(portfolio_df)>=3 else "Low"}

Generated by BharatFinAI
"""

st.sidebar.download_button(
    label="📥 Download Report",
    data=report,
    file_name="bharatfinai_report.txt",
    mime="text/plain"
)
with tab4:
    # ============================================================
    # BHARATFINAI — QUANT LAB V2
    # Strategy Builder + Backtester + Risk + Factor + Research
    # ============================================================

    st.markdown("## 🧮 Quant Lab")
    st.caption(
        "Research-grade quantitative workspace for strategy design, "
        "backtesting, risk analysis, factor research and benchmark comparison."
    )

    # ============================================================
    # 1. BASIC CONTROLS
    # ============================================================

    c1, c2, c3 = st.columns([1.1, 1.1, 1.2])

    with c1:
        q_symbol = st.text_input(
            "Stock / NSE Symbol",
            value="RELIANCE",
            key="quant_v2_symbol"
        )

    with c2:
        q_period = st.selectbox(
            "Historical Period",
            ["6mo", "1y", "2y", "5y", "10y"],
            index=2,
            key="quant_v2_period"
        )

    with c3:
        q_capital = st.number_input(
            "Initial Capital (₹)",
            min_value=1000.0,
            value=100000.0,
            step=10000.0,
            key="quant_v2_capital"
        )

    q_yf_symbol = q_symbol.strip().upper()

    if q_yf_symbol and not q_yf_symbol.startswith("^") and "." not in q_yf_symbol:
        q_yf_symbol += ".NS"

    # ============================================================
    # DATA FUNCTIONS
    # ============================================================

    @st.cache_data(ttl=600)
    def quant_get_history(symbol, period):
        try:
            df = yf.Ticker(symbol).history(
                period=period,
                auto_adjust=True
            )

            if df.empty:
                return pd.DataFrame()

            df = df.copy()

            if isinstance(df.index, pd.DatetimeIndex):
                df.index = df.index.tz_localize(None)

            return df

        except Exception:
            return pd.DataFrame()


    @st.cache_data(ttl=600)
    def quant_get_nifty(period):
        try:
            df = yf.Ticker("^NSEI").history(
                period=period,
                auto_adjust=True
            )

            if df.empty:
                return pd.DataFrame()

            df = df.copy()

            if isinstance(df.index, pd.DatetimeIndex):
                df.index = df.index.tz_localize(None)

            return df

        except Exception:
            return pd.DataFrame()


    # ============================================================
    # FEATURE ENGINE
    # ============================================================

    def quant_features(df):

        d = df.copy()

        if d.empty:
            return d

        close = d["Close"]

        d["Return"] = close.pct_change()

        # Moving averages
        d["SMA20"] = close.rolling(20).mean()
        d["SMA50"] = close.rolling(50).mean()
        d["SMA100"] = close.rolling(100).mean()
        d["SMA200"] = close.rolling(200).mean()

        d["EMA20"] = close.ewm(span=20, adjust=False).mean()
        d["EMA50"] = close.ewm(span=50, adjust=False).mean()

        # Momentum
        d["Momentum20"] = close.pct_change(20)
        d["Momentum60"] = close.pct_change(60)

        # Volatility
        d["Volatility20"] = d["Return"].rolling(20).std() * np.sqrt(252)

        # RSI
        delta = close.diff()

        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()

        rs = avg_gain / avg_loss.replace(0, np.nan)

        d["RSI"] = 100 - (100 / (1 + rs))

        # Bollinger Bands
        bb_mid = close.rolling(20).mean()
        bb_std = close.rolling(20).std()

        d["BB_Middle"] = bb_mid
        d["BB_Upper"] = bb_mid + 2 * bb_std
        d["BB_Lower"] = bb_mid - 2 * bb_std

        # Z-score
        d["ZScore"] = (
            close - bb_mid
        ) / bb_std.replace(0, np.nan)

        # Breakout
        d["High20"] = close.rolling(20).max()
        d["Low20"] = close.rolling(20).min()

        # ATR
        high_low = d["High"] - d["Low"]
        high_close = abs(d["High"] - d["Close"].shift())
        low_close = abs(d["Low"] - d["Close"].shift())

        tr = pd.concat(
            [high_low, high_close, low_close],
            axis=1
        ).max(axis=1)

        d["ATR14"] = tr.rolling(14).mean()

        return d


    # ============================================================
    # STRATEGY ENGINE
    # ============================================================

    def quant_signal(d, strategy, params):

        signal = pd.Series(
            0.0,
            index=d.index
        )

        # --------------------------------------------------------
        # SMA CROSSOVER
        # --------------------------------------------------------

        if strategy == "SMA Crossover":

            fast = params["fast"]
            slow = params["slow"]

            fast_ma = d["Close"].rolling(fast).mean()
            slow_ma = d["Close"].rolling(slow).mean()

            signal = (
                fast_ma > slow_ma
            ).astype(float)

        # --------------------------------------------------------
        # EMA CROSSOVER
        # --------------------------------------------------------

        elif strategy == "EMA Crossover":

            fast = params["fast"]
            slow = params["slow"]

            fast_ma = d["Close"].ewm(
                span=fast,
                adjust=False
            ).mean()

            slow_ma = d["Close"].ewm(
                span=slow,
                adjust=False
            ).mean()

            signal = (
                fast_ma > slow_ma
            ).astype(float)

        # --------------------------------------------------------
        # RSI MEAN REVERSION
        # --------------------------------------------------------

        elif strategy == "RSI Mean Reversion":

            buy_level = params["rsi_buy"]
            exit_level = params["rsi_exit"]

            signal = (
                d["RSI"] < buy_level
            ).astype(float)

            # Exit when RSI becomes strong
            signal = signal.where(
                d["RSI"] < exit_level,
                0
            )

        # --------------------------------------------------------
        # BOLLINGER MEAN REVERSION
        # --------------------------------------------------------

        elif strategy == "Bollinger Mean Reversion":

            signal = (
                d["Close"] < d["BB_Lower"]
            ).astype(float)

            signal = signal.where(
                d["Close"] < d["BB_Middle"],
                0
            )

        # --------------------------------------------------------
        # MOMENTUM
        # --------------------------------------------------------

        elif strategy == "Momentum":

            threshold = params["momentum_threshold"]

            signal = (
                d["Momentum60"] > threshold
            ).astype(float)

        # --------------------------------------------------------
        # BREAKOUT
        # --------------------------------------------------------

        elif strategy == "Breakout":

            lookback = params["breakout"]

            rolling_high = (
                d["High"].rolling(lookback).max().shift(1)
            )

            signal = (
                d["Close"] > rolling_high
            ).astype(float)

        return signal.fillna(0)


    # ============================================================
    # BACKTEST ENGINE
    # ============================================================

    def quant_backtest(
        df,
        signal,
        capital,
        fee_bps,
        slippage_bps
    ):

        x = df.copy()

        x["Signal"] = signal.astype(float)

        # Execute next day
        x["Position"] = (
            x["Signal"]
            .shift(1)
            .fillna(0)
        )

        x["Market_Return"] = (
            x["Close"]
            .pct_change()
            .fillna(0)
        )

        # Turnover
        x["Turnover"] = (
            x["Position"]
            .diff()
            .abs()
            .fillna(
                x["Position"].abs()
            )
        )

        cost_rate = (
            fee_bps + slippage_bps
        ) / 10000

        x["Transaction_Cost"] = (
            x["Turnover"] * cost_rate
        )

        x["Strategy_Return"] = (
            x["Position"]
            * x["Market_Return"]
            - x["Transaction_Cost"]
        )

        x["Equity"] = (
            capital
            * (
                1 + x["Strategy_Return"]
            ).cumprod()
        )

        x["BuyHold"] = (
            capital
            * (
                1 + x["Market_Return"]
            ).cumprod()
        )

        # Drawdown
        x["Peak"] = x["Equity"].cummax()

        x["Drawdown"] = (
            x["Equity"] / x["Peak"] - 1
        )

        returns = (
            x["Strategy_Return"]
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )

        if len(returns) == 0:
            return x, {}

        total_return = (
            x["Equity"].iloc[-1] /
            capital - 1
        )

        days = max(
            (x.index[-1] - x.index[0]).days,
            1
        )

        years = days / 365.25

        final_equity = x["Equity"].iloc[-1]

        cagr = (
            (final_equity / capital)
            ** (1 / years) - 1
            if years > 0
            else 0
        )

        annual_vol = (
            returns.std()
            * np.sqrt(252)
        )

        sharpe = (
            returns.mean()
            / returns.std()
            * np.sqrt(252)
            if returns.std() != 0
            else 0
        )

        downside = returns[
            returns < 0
        ].std()

        sortino = (
            returns.mean()
            / downside
            * np.sqrt(252)
            if downside and not pd.isna(downside)
            else 0
        )

        max_dd = abs(
            x["Drawdown"].min()
        )

        calmar = (
            cagr / max_dd
            if max_dd > 0
            else 0
        )

        # VaR
        var95 = np.percentile(
            returns,
            5
        )

        tail = returns[
            returns <= var95
        ]

        cvar95 = (
            tail.mean()
            if len(tail)
            else var95
        )

        # Trades
        trade_changes = (
            x["Position"]
            .diff()
            .abs()
        )

        trades = int(
            (trade_changes > 0).sum()
        )

        active_returns = returns[
            x.loc[returns.index, "Position"] > 0
        ]

        winning_trades = (
            active_returns > 0
        ).sum()

        losing_trades = (
            active_returns < 0
        ).sum()

        win_rate = (
            winning_trades /
            len(active_returns)
            if len(active_returns)
            else 0
        )

        gross_profit = (
            active_returns[
                active_returns > 0
            ].sum()
        )

        gross_loss = abs(
            active_returns[
                active_returns < 0
            ].sum()
        )

        profit_factor = (
            gross_profit /
            gross_loss
            if gross_loss > 0
            else np.inf
        )

        expectancy = (
            active_returns.mean()
            if len(active_returns)
            else 0
        )

        exposure = (
            x["Position"] > 0
        ).mean()

        metrics = {

            "Total Return": total_return,

            "CAGR": cagr,

            "Annual Volatility": annual_vol,

            "Sharpe": sharpe,

            "Sortino": sortino,

            "Calmar": calmar,

            "Max Drawdown": max_dd,

            "VaR 95": var95,

            "CVaR 95": cvar95,

            "Trades": trades,

            "Win Rate": win_rate,

            "Profit Factor": profit_factor,

            "Expectancy": expectancy,

            "Exposure": exposure,

            "Final Equity": final_equity
        }

        return x, metrics


    # ============================================================
    # STRATEGY LAB
    # ============================================================

    st.markdown("### 🧪 Strategy Builder")

    s1, s2 = st.columns([1, 1])

    with s1:

        strategy = st.selectbox(
            "Strategy",
            [
                "SMA Crossover",
                "EMA Crossover",
                "RSI Mean Reversion",
                "Bollinger Mean Reversion",
                "Momentum",
                "Breakout"
            ],
            key="quant_v2_strategy"
        )

    with s2:

        benchmark_name = st.selectbox(
            "Benchmark",
            [
                "NIFTY 50",
                "Buy & Hold"
            ],
            key="quant_v2_benchmark"
        )


    # ============================================================
    # STRATEGY PARAMETERS
    # ============================================================

    params = {}

    if strategy in [
        "SMA Crossover",
        "EMA Crossover"
    ]:

        p1, p2 = st.columns(2)

        with p1:

            params["fast"] = st.slider(
                "Fast Period",
                5,
                100,
                20,
                key="quant_fast"
            )

        with p2:

            params["slow"] = st.slider(
                "Slow Period",
                20,
                300,
                50,
                key="quant_slow"
            )

        if params["fast"] >= params["slow"]:

            st.warning(
                "Fast period slow period se chhota hona chahiye."
            )


    elif strategy == "RSI Mean Reversion":

        p1, p2 = st.columns(2)

        with p1:

            params["rsi_buy"] = st.slider(
                "RSI Buy Level",
                10,
                50,
                30,
                key="quant_rsi_buy"
            )

        with p2:

            params["rsi_exit"] = st.slider(
                "RSI Exit Level",
                40,
                80,
                55,
                key="quant_rsi_exit"
            )


    elif strategy == "Momentum":

        params["momentum_threshold"] = st.slider(
            "60-Day Momentum Threshold",
            -0.20,
            0.50,
            0.00,
            step=0.01,
            key="quant_momentum_threshold"
        )


    elif strategy == "Breakout":

        params["breakout"] = st.slider(
            "Breakout Lookback",
            10,
            100,
            20,
            key="quant_breakout"
        )


    fee_col, slip_col, run_col = st.columns(3)

    with fee_col:

        fee_bps = st.number_input(
            "Brokerage + Fees (bps)",
            min_value=0.0,
            max_value=100.0,
            value=5.0,
            step=1.0,
            key="quant_fee"
        )

    with slip_col:

        slippage_bps = st.number_input(
            "Slippage (bps)",
            min_value=0.0,
            max_value=100.0,
            value=5.0,
            step=1.0,
            key="quant_slippage"
        )

    with run_col:

        run_quant = st.button(
            "🚀 Run Quant Research",
            type="primary",
            use_container_width="stretch",
            key="quant_run_v2"
        )


    # ============================================================
    # RUN BACKTEST
    # ============================================================

    if run_quant:

        if (
            strategy in
            ["SMA Crossover", "EMA Crossover"]
            and params["fast"] >= params["slow"]
        ):

            st.error(
                "Fast period slow period se chhota hona chahiye."
            )

            st.stop()


        with st.spinner(
            "Downloading market data + running quantitative engine..."
        ):

            raw = quant_get_history(
                q_yf_symbol,
                q_period
            )

            nifty = quant_get_nifty(
                q_period
            )


        if raw.empty:

            st.error(
                "❌ Historical data nahi mila. NSE symbol check karo."
            )

            st.stop()


        if len(raw) < 100:

            st.warning(
                "⚠️ Data relatively short hai. "
                "Longer period se research result more reliable hoga."
            )


        data = quant_features(raw)

        signal = quant_signal(
            data,
            strategy,
            params
        )

        bt, metrics = quant_backtest(
            data,
            signal,
            q_capital,
            fee_bps,
            slippage_bps
        )


        # ========================================================
        # NIFTY BENCHMARK
        # ========================================================

        nifty_return = 0

        if not nifty.empty:

            nifty_close = (
                nifty["Close"]
                .reindex(bt.index)
                .ffill()
                .dropna()
            )

            if len(nifty_close) > 1:

                nifty_return = (
                    nifty_close.iloc[-1] /
                    nifty_close.iloc[0] - 1
                )

                bt["NIFTY"] = (
                    q_capital
                    * nifty_close /
                    nifty_close.iloc[0]
                )


        # ========================================================
        # TOP KPI CARDS
        # ========================================================

        st.markdown("### 📊 Performance Overview")

        k1, k2, k3, k4, k5, k6 = st.columns(6)

        k1.metric(
            "Strategy Return",
            f"{metrics['Total Return'] * 100:.2f}%"
        )

        k2.metric(
            "CAGR",
            f"{metrics['CAGR'] * 100:.2f}%"
        )

        k3.metric(
            "Sharpe",
            f"{metrics['Sharpe']:.2f}"
        )

        k4.metric(
            "Max Drawdown",
            f"-{metrics['Max Drawdown'] * 100:.2f}%"
        )

        k5.metric(
            "Win Rate",
            f"{metrics['Win Rate'] * 100:.1f}%"
        )

        k6.metric(
            "Profit Factor",
            (
                f"{metrics['Profit Factor']:.2f}"
                if np.isfinite(metrics["Profit Factor"])
                else "∞"
            )
        )


        # ========================================================
        # EQUITY CURVE
        # ========================================================

        st.markdown("### 📈 Equity Curve")

        fig_equity = go.Figure()

        fig_equity.add_trace(
            go.Scatter(
                x=bt.index,
                y=bt["Equity"],
                name="Strategy",
                mode="lines"
            )
        )

        fig_equity.add_trace(
            go.Scatter(
                x=bt.index,
                y=bt["BuyHold"],
                name="Buy & Hold",
                mode="lines"
            )
        )

        if "NIFTY" in bt.columns:

            fig_equity.add_trace(
                go.Scatter(
                    x=bt.index,
                    y=bt["NIFTY"],
                    name="NIFTY 50",
                    mode="lines"
                )
            )

        fig_equity.update_layout(
            template="plotly_dark",
            height=430,
            title=(
                f"{q_symbol.upper()} — "
                f"{strategy}"
            ),
            yaxis_title="Portfolio Value (₹)",
            xaxis_title="Date"
        )

        st.plotly_chart(
            fig_equity,
            use_container_width="stretch",
            key="quant_equity_v2"
        )


        # ========================================================
        # DRAWDOWN
        # ========================================================

        st.markdown("### 📉 Drawdown")

        fig_dd = go.Figure()

        fig_dd.add_trace(
            go.Scatter(
                x=bt.index,
                y=bt["Drawdown"] * 100,
                mode="lines",
                fill="tozeroy",
                name="Drawdown"
            )
        )

        fig_dd.update_layout(
            template="plotly_dark",
            height=300,
            yaxis_title="Drawdown (%)"
        )

        st.plotly_chart(
            fig_dd,
            use_container_width="stretch",
            key="quant_drawdown_v2"
        )


        # ========================================================
        # MONTHLY RETURNS
        # ========================================================

        st.markdown("### 🗓️ Monthly Returns")

        monthly_returns = (
            bt["Strategy_Return"]
            .resample("ME")
            .apply(
                lambda x: (
                    (1 + x).prod() - 1
                )
            )
        )

        monthly_df = monthly_returns.to_frame(
            "Return"
        )

        monthly_df["Year"] = (
            monthly_df.index.year
        )

        monthly_df["Month"] = (
            monthly_df.index.month
        )

        monthly_pivot = monthly_df.pivot(
            index="Year",
            columns="Month",
            values="Return"
        )

        monthly_pivot.columns = [
            calendar.month_abbr[int(m)]
            for m in monthly_pivot.columns
        ]

        st.dataframe(
            (
                monthly_pivot * 100
            ).round(2),
            use_container_width="stretch"
        )


        # ========================================================
        # ROLLING SHARPE
        # ========================================================

        st.markdown("### 📐 Rolling 6-Month Sharpe")

        rolling_mean = (
            bt["Strategy_Return"]
            .rolling(126)
            .mean()
        )

        rolling_std = (
            bt["Strategy_Return"]
            .rolling(126)
            .std()
        )

        rolling_sharpe = (
            rolling_mean /
            rolling_std *
            np.sqrt(252)
        )

        fig_rs = go.Figure()

        fig_rs.add_trace(
            go.Scatter(
                x=bt.index,
                y=rolling_sharpe,
                mode="lines",
                name="Rolling Sharpe"
            )
        )

        fig_rs.add_hline(
            y=1,
            line_dash="dash",
            annotation_text="Sharpe = 1"
        )

        fig_rs.update_layout(
            template="plotly_dark",
            height=300,
            yaxis_title="Sharpe"
        )

        st.plotly_chart(
            fig_rs,
            use_container_width="stretch",
            key="quant_rolling_sharpe"
        )


        # ========================================================
        # RESEARCH METRICS
        # ========================================================

        st.markdown("### 🔬 Research Metrics")

        research_df = pd.DataFrame(
            [
                [
                    "Total Return",
                    metrics["Total Return"] * 100,
                    "%"
                ],
                [
                    "CAGR",
                    metrics["CAGR"] * 100,
                    "%"
                ],
                [
                    "Annual Volatility",
                    metrics["Annual Volatility"] * 100,
                    "%"
                ],
                [
                    "Sharpe Ratio",
                    metrics["Sharpe"],
                    ""
                ],
                [
                    "Sortino Ratio",
                    metrics["Sortino"],
                    ""
                ],
                [
                    "Calmar Ratio",
                    metrics["Calmar"],
                    ""
                ],
                [
                    "Maximum Drawdown",
                    metrics["Max Drawdown"] * 100,
                    "%"
                ],
                [
                    "VaR 95%",
                    metrics["VaR 95"] * 100,
                    "%"
                ],
                [
                    "CVaR 95%",
                    metrics["CVaR 95"] * 100,
                    "%"
                ],
                [
                    "Trades",
                    metrics["Trades"],
                    ""
                ],
                [
                    "Win Rate",
                    metrics["Win Rate"] * 100,
                    "%"
                ],
                [
                    "Profit Factor",
                    metrics["Profit Factor"],
                    ""
                ],
                [
                    "Expectancy / Day",
                    metrics["Expectancy"] * 100,
                    "%"
                ],
                [
                    "Market Exposure",
                    metrics["Exposure"] * 100,
                    "%"
                ],
                [
                    "Final Equity",
                    metrics["Final Equity"],
                    "₹"
                ]
            ],
            columns=[
                "Metric",
                "Value",
                "Unit"
            ]
        )

        st.dataframe(
            research_df.round(3),
            use_container_width="stretch",
            hide_index=True
        )


        # ========================================================
        # QUANT INTERPRETATION
        # ========================================================

        st.markdown("### 🧠 Quant Interpretation")

        sharpe = metrics["Sharpe"]
        max_dd = metrics["Max Drawdown"]

        if sharpe >= 2:

            st.success(
                "🟢 Excellent historical risk-adjusted performance. "
                "Sharpe 2+ is strong, but overfitting must still be checked."
            )

        elif sharpe >= 1:

            st.info(
                "🟡 Reasonable historical risk-adjusted performance. "
                "Further out-of-sample testing recommended."
            )

        else:

            st.warning(
                "🔴 Weak historical risk-adjusted performance. "
                "Strategy may not have enough edge in this sample."
            )


        if max_dd > 0.30:

            st.warning(
                "⚠️ Maximum drawdown 30%+ hai. "
                "Capital aur psychology dono ke liye high-risk."
            )

        elif max_dd > 0.20:

            st.info(
                "🟠 Drawdown 20%+ hai. Position sizing important rahegi."
            )


        if metrics["Exposure"] < 0.30:

            st.info(
                "ℹ️ Strategy ka market exposure low hai. "
                "Low exposure ke wajah se absolute return naturally lower ho sakta hai."
            )


        # ========================================================
        # STRATEGY COMPARISON
        # ========================================================

        st.markdown("### Strategy Comparison")

        comparison_strategies = [
            "SMA Crossover",
            "EMA Crossover",
            "RSI Mean Reversion",
            "Bollinger Mean Reversion",
            "Momentum",
            "Breakout"
        ]

        comparison_rows = []

        comparison_params = {

            "SMA Crossover": {
                "fast": 20,
                "slow": 50
            },

            "EMA Crossover": {
                "fast": 20,
                "slow": 50
            },

            "RSI Mean Reversion": {
                "rsi_buy": 30,
                "rsi_exit": 55
            },

            "Bollinger Mean Reversion": {},

            "Momentum": {
                "momentum_threshold": 0
            },

            "Breakout": {
                "breakout": 20
            }
        }


        comparison_progress = st.progress(0)

        for i, strat in enumerate(
            comparison_strategies
        ):

            sig = quant_signal(
                data,
                strat,
                comparison_params[strat]
            )

            _, mm = quant_backtest(
                data,
                sig,
                q_capital,
                fee_bps,
                slippage_bps
            )

            if mm:

                comparison_rows.append(
                    {
                        "Strategy": strat,

                        "Return %":
                            mm["Total Return"] * 100,

                        "CAGR %":
                            mm["CAGR"] * 100,

                        "Sharpe":
                            mm["Sharpe"],

                        "Sortino":
                            mm["Sortino"],

                        "Max DD %":
                            mm["Max Drawdown"] * 100,

                        "Win Rate %":
                            mm["Win Rate"] * 100,

                        "Profit Factor":
                            mm["Profit Factor"],

                        "Trades":
                            mm["Trades"]
                    }
                )

            comparison_progress.progress(
                (i + 1) /
                len(comparison_strategies)
            )

        comparison_progress.empty()

        if comparison_rows:

            comparison_df = pd.DataFrame(
                comparison_rows
            )

            st.dataframe(
                comparison_df.round(3),
                use_container_width="stretch",
                hide_index=True
            )


            # Best strategy
            best_row = comparison_df.loc[
                comparison_df["Sharpe"].idxmax()
            ]

            st.success(
                f"🏆 Best historical Sharpe: "
                f"{best_row['Strategy']} "
                f"({best_row['Sharpe']:.2f})"
            )


        # ========================================================
        # RECENT SIGNALS
        # ========================================================

        st.markdown("### 🔎 Recent Quant Signals")

        signal_columns = [

            "Close",

            "SMA20",
            "SMA50",
            "SMA200",

            "EMA20",
            "EMA50",

            "RSI",

            "BB_Upper",
            "BB_Lower",

            "Momentum20",
            "Momentum60",

            "Volatility20",

            "ZScore",

            "ATR14",

            "Signal",
            "Position",

            "Strategy_Return"
        ]

        signal_columns = [
            c for c in signal_columns
            if c in bt.columns
        ]

        st.dataframe(
            bt[
                signal_columns
            ].tail(30).round(4),
            use_container_width="stretch"
        )


        # ========================================================
        # DOWNLOAD
        # ========================================================

        st.download_button(
            "📥 Download Full Backtest CSV",

            bt.to_csv().encode(
                "utf-8"
            ),

            file_name=(
                f"{q_symbol.upper()}_"
                f"{strategy.replace(' ', '_')}_"
                f"quant_backtest.csv"
            ),

            mime="text/csv",

            key="quant_download_v2"
        )


    # ============================================================
    # FACTOR LAB
    # ============================================================

    st.divider()

    st.markdown("## 🧬 Factor Lab")

    st.caption(
        "Multiple stocks ko NIFTY ke against compare karo — "
        "Momentum, Volatility, Beta, Alpha, R² and correlation."
    )

    f1, f2 = st.columns([2, 1])

    with f1:

        factor_input = st.text_area(
            "Stocks",
            value=(
                "RELIANCE,TCS,"
                "HDFCBANK,INFY,"
                "SBIN,ITC"
            ),
            key="quant_factor_input"
        )

    with f2:

        factor_period = st.selectbox(
            "Factor Period",
            ["6mo", "1y", "2y", "5y"],
            index=1,
            key="quant_factor_period"
        )


    run_factor = st.button(
        "🔬 Run Factor Analysis",
        type="secondary",
        key="quant_factor_run_v2"
    )


    if run_factor:

        symbols = [
            x.strip().upper()
            for x in factor_input.split(",")
            if x.strip()
        ]

        if len(symbols) < 2:

            st.warning(
                "At least 2 stocks required."
            )

        else:

            factor_prices = pd.DataFrame()

            progress = st.progress(0)

            for i, sym in enumerate(symbols):

                yf_sym = (
                    sym
                    if sym.endswith(".NS")
                    else sym + ".NS"
                )

                h = quant_get_history(
                    yf_sym,
                    factor_period
                )

                if not h.empty:

                    factor_prices[sym] = (
                        h["Close"]
                    )

                progress.progress(
                    (i + 1) / len(symbols)
                )

            progress.empty()

            nifty_factor = quant_get_nifty(
                factor_period
            )

            if not nifty_factor.empty:

                factor_prices["NIFTY"] = (
                    nifty_factor["Close"]
                )


            factor_prices = (
                factor_prices
                .dropna()
            )


            if (
                "NIFTY" not in
                factor_prices.columns
                or len(factor_prices) < 30
            ):

                st.error(
                    "❌ Stock/NIFTY overlapping data insufficient."
                )

            else:

                factor_returns = (
                    factor_prices
                    .pct_change()
                    .dropna()
                )

                factor_rows = []

                for sym in symbols:

                    if sym not in factor_returns:
                        continue

                    y = factor_returns[sym]

                    x = factor_returns["NIFTY"]

                    beta = (
                        y.cov(x) /
                        x.var()
                        if x.var()
                        else 0
                    )

                    alpha_daily = (
                        y.mean() -
                        beta * x.mean()
                    )

                    expected = (
                        alpha_daily +
                        beta * x
                    )

                    residual = (
                        y - expected
                    )

                    ss_res = (
                        residual ** 2
                    ).sum()

                    ss_tot = (
                        (y - y.mean()) ** 2
                    ).sum()

                    r2 = (
                        1 -
                        ss_res / ss_tot
                        if ss_tot
                        else 0
                    )

                    momentum60 = (
                        factor_prices[sym]
                        .pct_change(60)
                        .iloc[-1]
                        if len(
                            factor_prices[sym]
                        ) > 60
                        else np.nan
                    )

                    volatility = (
                        y.std()
                        * np.sqrt(252)
                    )

                    total_return = (
                        factor_prices[sym].iloc[-1]
                        /
                        factor_prices[sym].iloc[0]
                        - 1
                    )

                    positive_days = (
                        y > 0
                    ).mean()

                    trend = np.polyfit(
                        np.arange(
                            len(
                                factor_prices[sym]
                            )
                        ),
                        factor_prices[sym].values,
                        1
                    )[0]

                    factor_rows.append(
                        {
                            "Stock": sym,

                            "Return %":
                                total_return * 100,

                            "Momentum 60D %":
                                momentum60 * 100,

                            "Volatility %":
                                volatility * 100,

                            "Beta":
                                beta,

                            "Alpha %":
                                alpha_daily
                                * 252
                                * 100,

                            "R² vs NIFTY":
                                r2,

                            "Positive Days %":
                                positive_days * 100,

                            "Trend Slope":
                                trend
                        }
                    )


                factor_df = pd.DataFrame(
                    factor_rows
                )


                # ====================================================
                # FACTOR TABLE
                # ====================================================

                st.markdown(
                    "### 📊 Factor Scorecard"
                )

                st.dataframe(
                    factor_df.round(3),
                    use_container_width="stretch",
                    hide_index=True
                )


                # ====================================================
                # CORRELATION
                # ====================================================

                st.markdown(
                    "### 🔗 Correlation Matrix"
                )

                fig_corr = px.imshow(
                    factor_returns.corr(),
                    text_auto=".2f",
                    zmin=-1,
                    zmax=1,
                    color_continuous_scale="RdBu",
                    title="Daily Return Correlation"
                )

                st.plotly_chart(
                    fig_corr,
                    use_container_width="stretch",
                    key="quant_factor_corr_v2"
                )


                # ====================================================
                # RISK VS RETURN
                # ====================================================

                st.markdown(
                    "### ⚖️ Risk vs Return"
                )

                fig_risk = px.scatter(
                    factor_df,
                    x="Volatility %",
                    y="Return %",
                    text="Stock",
                    size="Beta",
                    title="Return vs Annualized Volatility"
                )

                fig_risk.update_traces(
                    textposition="top center"
                )

                fig_risk.update_layout(
                    template="plotly_dark",
                    height=400
                )

                st.plotly_chart(
                    fig_risk,
                    use_container_width="stretch",
                    key="quant_factor_risk_v2"
                )


                # ====================================================
                # HIGH CORRELATION WARNING
                # ====================================================

                corr_matrix = (
                    factor_returns[
                        [
                            s for s in symbols
                            if s in factor_returns.columns
                        ]
                    ]
                    .corr()
                )

                high_corr = []

                available_symbols = list(
                    corr_matrix.columns
                )

                for i in range(
                    len(available_symbols)
                ):

                    for j in range(
                        i + 1,
                        len(available_symbols)
                    ):

                        a = available_symbols[i]
                        b = available_symbols[j]

                        corr_value = (
                            corr_matrix
                            .loc[a, b]
                        )

                        if abs(
                            corr_value
                        ) >= 0.80:

                            high_corr.append(
                                f"{a} — {b} "
                                f"({corr_value:.2f})"
                            )


                if high_corr:

                    st.warning(
                        "⚠️ High-correlation pairs: "
                        + ", ".join(high_corr)
                    )

                else:

                    st.success(
                        "✅ No pair above ±0.80 "
                        "correlation."
                    )


                # ====================================================
                # FACTOR INSIGHTS
                # ====================================================

                st.markdown(
                    "### 🧠 Factor Insights"
                )

                if not factor_df.empty:

                    best_return = factor_df.loc[
                        factor_df["Return %"].idxmax()
                    ]

                    lowest_vol = factor_df.loc[
                        factor_df["Volatility %"].idxmin()
                    ]

                    lowest_beta = factor_df.loc[
                        factor_df["Beta"].idxmin()
                    ]

                    highest_momentum = factor_df.loc[
                        factor_df["Momentum 60D %"].idxmax()
                    ]


                    st.write(
                        f"🏆 **Highest Return:** "
                        f"{best_return['Stock']} "
                        f"({best_return['Return %']:.2f}%)"
                    )

                    st.write(
                        f"🛡️ **Lowest Volatility:** "
                        f"{lowest_vol['Stock']} "
                        f"({lowest_vol['Volatility %']:.2f}%)"
                    )

                    st.write(
                        f"📉 **Lowest Beta:** "
                        f"{lowest_beta['Stock']} "
                        f"({lowest_beta['Beta']:.2f})"
                    )

                    st.write(
                        f"🚀 **Strongest 60D Momentum:** "
                        f"{highest_momentum['Stock']} "
                        f"({highest_momentum['Momentum 60D %']:.2f}%)"
                    )


# ============================================================
    # QUANT V3 — RESEARCH ENGINE
    # Walk-Forward + Optimization + Monte Carlo + Regime Detection
    # ============================================================

    st.divider()

    st.markdown("## 🔬 Quant Research Engine")
    st.caption(
        "Advanced strategy validation: parameter optimization, "
        "walk-forward testing, Monte Carlo simulation and market-regime analysis."
    )

    # ============================================================
    # RESEARCH CONTROLS
    # ============================================================

    r1, r2, r3 = st.columns(3)

    with r1:
        research_strategy = st.selectbox(
            "Research Strategy",
            [
                "SMA Crossover",
                "EMA Crossover",
                "RSI Mean Reversion",
                "Momentum",
                "Breakout"
            ],
            key="quant_v3_research_strategy"
        )

    with r2:
        research_capital = st.number_input(
            "Research Capital (₹)",
            min_value=10000.0,
            value=100000.0,
            step=10000.0,
            key="quant_v3_capital"
        )

    with r3:
        mc_simulations = st.selectbox(
            "Monte Carlo Simulations",
            [500, 1000, 2000, 5000],
            index=1,
            key="quant_v3_mc"
        )

    run_research = st.button(
        "🧠 Run Advanced Quant Research",
        type="primary",
        use_container_width="stretch",
        key="quant_v3_run"
    )

    if run_research:

        # ========================================================
        # DOWNLOAD DATA
        # ========================================================

        with st.spinner(
            "Running research engine..."
        ):

            research_raw = quant_get_history(
                q_yf_symbol,
                q_period
            )

        if research_raw.empty:

            st.error(
                "❌ Historical data nahi mila."
            )

            st.stop()

        research_data = quant_features(
            research_raw
        )

        # ========================================================
        # PARAMETER OPTIMIZATION
        # ========================================================

        st.markdown("### ⚙️ Parameter Optimization")

        st.caption(
            "Different parameter combinations ko test karke "
            "historical Sharpe aur return compare kiye ja rahe hain."
        )

        optimization_rows = []

        progress = st.progress(0)

        if research_strategy in [
            "SMA Crossover",
            "EMA Crossover"
        ]:

            fast_values = [
                5, 10, 15, 20, 25, 30, 40, 50
            ]

            slow_values = [
                50, 75, 100, 125, 150, 200
            ]

            combinations = [
                (f, s)
                for f in fast_values
                for s in slow_values
                if f < s
            ]

            for i, (fast, slow) in enumerate(
                combinations
            ):

                params_opt = {
                    "fast": fast,
                    "slow": slow
                }

                sig = quant_signal(
                    research_data,
                    research_strategy,
                    params_opt
                )

                _, mm = quant_backtest(
                    research_data,
                    sig,
                    research_capital,
                    5,
                    5
                )

                if mm:

                    optimization_rows.append(
                        {
                            "Fast": fast,
                            "Slow": slow,
                            "Return %":
                                mm["Total Return"] * 100,
                            "CAGR %":
                                mm["CAGR"] * 100,
                            "Sharpe":
                                mm["Sharpe"],
                            "Sortino":
                                mm["Sortino"],
                            "Max DD %":
                                mm["Max Drawdown"] * 100,
                            "Win Rate %":
                                mm["Win Rate"] * 100,
                            "Trades":
                                mm["Trades"]
                        }
                    )

                progress.progress(
                    (i + 1) /
                    len(combinations)
                )

        elif research_strategy == "RSI Mean Reversion":

            rsi_buy_values = [
                20, 25, 30, 35, 40
            ]

            rsi_exit_values = [
                50, 55, 60, 65, 70
            ]

            combinations = [
                (b, e)
                for b in rsi_buy_values
                for e in rsi_exit_values
                if b < e
            ]

            for i, (buy, exit_level) in enumerate(
                combinations
            ):

                params_opt = {
                    "rsi_buy": buy,
                    "rsi_exit": exit_level
                }

                sig = quant_signal(
                    research_data,
                    research_strategy,
                    params_opt
                )

                _, mm = quant_backtest(
                    research_data,
                    sig,
                    research_capital,
                    5,
                    5
                )

                if mm:

                    optimization_rows.append(
                        {
                            "RSI Buy": buy,
                            "RSI Exit": exit_level,
                            "Return %":
                                mm["Total Return"] * 100,
                            "CAGR %":
                                mm["CAGR"] * 100,
                            "Sharpe":
                                mm["Sharpe"],
                            "Sortino":
                                mm["Sortino"],
                            "Max DD %":
                                mm["Max Drawdown"] * 100,
                            "Win Rate %":
                                mm["Win Rate"] * 100,
                            "Trades":
                                mm["Trades"]
                        }
                    )

                progress.progress(
                    (i + 1) /
                    len(combinations)
                )

        elif research_strategy == "Momentum":

            thresholds = [
                -0.20,
                -0.15,
                -0.10,
                -0.05,
                0.00,
                0.05,
                0.10,
                0.15,
                0.20,
                0.30
            ]

            for i, threshold in enumerate(
                thresholds
            ):

                params_opt = {
                    "momentum_threshold":
                        threshold
                }

                sig = quant_signal(
                    research_data,
                    research_strategy,
                    params_opt
                )

                _, mm = quant_backtest(
                    research_data,
                    sig,
                    research_capital,
                    5,
                    5
                )

                if mm:

                    optimization_rows.append(
                        {
                            "Threshold":
                                threshold,
                            "Return %":
                                mm["Total Return"] * 100,
                            "CAGR %":
                                mm["CAGR"] * 100,
                            "Sharpe":
                                mm["Sharpe"],
                            "Sortino":
                                mm["Sortino"],
                            "Max DD %":
                                mm["Max Drawdown"] * 100,
                            "Win Rate %":
                                mm["Win Rate"] * 100,
                            "Trades":
                                mm["Trades"]
                        }
                    )

                progress.progress(
                    (i + 1) /
                    len(thresholds)
                )

        elif research_strategy == "Breakout":

            breakout_values = [
                10, 15, 20, 30, 40,
                50, 60, 75, 100
            ]

            for i, breakout in enumerate(
                breakout_values
            ):

                params_opt = {
                    "breakout":
                        breakout
                }

                sig = quant_signal(
                    research_data,
                    research_strategy,
                    params_opt
                )

                _, mm = quant_backtest(
                    research_data,
                    sig,
                    research_capital,
                    5,
                    5
                )

                if mm:

                    optimization_rows.append(
                        {
                            "Breakout":
                                breakout,
                            "Return %":
                                mm["Total Return"] * 100,
                            "CAGR %":
                                mm["CAGR"] * 100,
                            "Sharpe":
                                mm["Sharpe"],
                            "Sortino":
                                mm["Sortino"],
                            "Max DD %":
                                mm["Max Drawdown"] * 100,
                            "Win Rate %":
                                mm["Win Rate"] * 100,
                            "Trades":
                                mm["Trades"]
                        }
                    )

                progress.progress(
                    (i + 1) /
                    len(breakout_values)
                )

        progress.empty()

        # ========================================================
        # OPTIMIZATION RESULTS
        # ========================================================

        if optimization_rows:

            optimization_df = pd.DataFrame(
                optimization_rows
            )

            optimization_df = (
                optimization_df
                .sort_values(
                    "Sharpe",
                    ascending=False
                )
            )

            st.dataframe(
                optimization_df.head(15).round(3),
                use_container_width="stretch",
                hide_index=True
            )

            best = optimization_df.iloc[0]

            st.success(
                f"🏆 Best historical parameter set — "
                f"Sharpe: {best['Sharpe']:.2f} | "
                f"CAGR: {best['CAGR %']:.2f}% | "
                f"Max DD: {best['Max DD %']:.2f}%"
            )

        # ========================================================
        # WALK-FORWARD TEST
        # ========================================================

        st.markdown(
            "### 🔄 Walk-Forward Validation"
        )

        st.caption(
            "Historical data ko sequential train/test windows "
            "me divide karke out-of-sample performance estimate ki ja rahi hai."
        )

        wf_data = research_data.copy()

        total_rows = len(wf_data)

        if total_rows >= 500:

            train_size = int(
                total_rows * 0.60
            )

            test_size = int(
                total_rows * 0.20
            )

            wf_results = []

            start = 0

            while (
                start +
                train_size +
                test_size
                <= total_rows
            ):

                train = wf_data.iloc[
                    start:
                    start + train_size
                ]

                test = wf_data.iloc[
                    start + train_size:
                    start + train_size + test_size
                ]

                                # ====================================================
                # TRAIN-ONLY PARAMETER SELECTION
                # Select parameters using training data only.
                # Evaluate the selected parameters on the next test window.
                # ====================================================

                if research_strategy in [
                    "SMA Crossover",
                    "EMA Crossover"
                ]:

                    candidates = [
                        {
                            "fast": fast,
                            "slow": slow
                        }
                        for fast in [5, 10, 15, 20, 25, 30, 40, 50]
                        for slow in [50, 75, 100, 125, 150, 200]
                        if fast < slow
                    ]

                elif research_strategy == "RSI Mean Reversion":

                    candidates = [
                        {
                            "rsi_buy": buy,
                            "rsi_exit": exit_level
                        }
                        for buy in [20, 25, 30, 35, 40]
                        for exit_level in [50, 55, 60, 65, 70]
                        if buy < exit_level
                    ]

                elif research_strategy == "Momentum":

                    candidates = [
                        {
                            "momentum_threshold": threshold
                        }
                        for threshold in [
                            -0.20, -0.10, 0.00, 0.05,
                            0.10, 0.20, 0.30, 0.50
                        ]
                    ]

                elif research_strategy == "Breakout":

                    candidates = [
                        {
                            "breakout": lookback
                        }
                        for lookback in [
                            10, 15, 20, 30, 40,
                            50, 60, 75, 100
                        ]
                    ]

                else:

                    candidates = []

                # Choose the best eligible candidate on TRAIN data.
                best_params = None
                best_train_sharpe = -np.inf

                for candidate in candidates:

                    train_signal = quant_signal(
                        train,
                        research_strategy,
                        candidate
                    )

                    _, train_metrics = quant_backtest(
                        train,
                        train_signal,
                        research_capital,
                        fee_bps,
                        slippage_bps
                    )

                    if not train_metrics:
                        continue

                    try:

                        candidate_sharpe = float(
                            train_metrics.get("Sharpe", np.nan)
                        )

                        candidate_trades = int(
                            train_metrics.get("Trades", 0)
                        )

                    except (TypeError, ValueError):

                        continue

                    # Avoid selecting a candidate with too little trading activity.
                    if candidate_trades < 2:
                        continue

                    if not np.isfinite(candidate_sharpe):
                        continue

                    if candidate_sharpe > best_train_sharpe:

                        best_train_sharpe = candidate_sharpe
                        best_params = candidate.copy()

                # Do not silently fall back to arbitrary fixed parameters.
                if best_params is None:

                    st.warning(
                        f"Walk-forward window {len(wf_results) + 1}: "
                        "no eligible parameter set was found in training data."
                    )

                    start += test_size
                    continue

                params_wf = best_params

                test_signal = quant_signal(
                    test,
                    research_strategy,
                    params_wf
                )

                _, test_metrics = quant_backtest(
                    test,
                    test_signal,
                    research_capital,
                _, test_metrics = quant_backtest(
                    test,
                    test_signal,
                    research_capital,
                    fee_bps,
                    slippage_bps
                )
                )

                if test_metrics:

                    wf_results.append(
                        {
                            "Test Window": len(wf_results) + 1,
                            "Selected Parameters": str(params_wf),
                            "Training Sharpe": round(best_train_sharpe, 3),

                            "OOS Return %": test_metrics["Total Return"] * 100,

                            "OOS CAGR %": test_metrics["CAGR"] * 100,

                            "OOS Sharpe": test_metrics["Sharpe"],

                            "OOS Max DD %":test_metrics["Max Drawdown"] * 100
                        }
                    )

                start += test_size

            if wf_results:

                wf_df = pd.DataFrame(
                    wf_results
                )

                st.dataframe(
                    wf_df.round(3),
                    use_container_width="stretch",
                    hide_index=True
                )

                oos_sharpe = (
                    wf_df["OOS Sharpe"]
                    .mean()
                )

                oos_return = (
                    wf_df["OOS Return %"]
                    .mean()
                )

                st.metric(
                    "Average Out-of-Sample Sharpe",
                    f"{oos_sharpe:.2f}"
                )

                if oos_sharpe > 1:

                    st.success(
                        "🟢 Strategy ne OOS testing me "
                        "reasonable robustness dikhayi."
                    )

                elif oos_sharpe > 0:

                    st.warning(
                        "🟡 OOS performance positive hai, "
                        "lekin edge weak hai."
                    )

                else:

                    st.error(
                        "🔴 OOS Sharpe negative hai. "
                        "Historical in-sample performance "
                        "potentially overfit ho sakti hai."
                    )

        else:

            st.info(
                "Walk-forward ke liye longer historical "
                "period recommended hai."
            )

        # ========================================================
        # MONTE CARLO
        # ========================================================

        st.markdown(
            "### Monte Carlo Strategy Validation"
        )

        st.caption(
            "Historical trade/return distribution ko randomize "
            "karke possible future outcome ranges estimate kiye ja rahe hain."
        )

        # Use robust baseline strategy

        if research_strategy in [
            "SMA Crossover",
            "EMA Crossover"
        ]:

            mc_params = {
                "fast": 20,
                "slow": 50
            }

        elif research_strategy == "RSI Mean Reversion":

            mc_params = {
                "rsi_buy": 30,
                "rsi_exit": 55
            }

        elif research_strategy == "Momentum":

            mc_params = {
                "momentum_threshold": 0
            }

        else:

            mc_params = {
                "breakout": 20
            }

        mc_signal = quant_signal(
            research_data,
            research_strategy,
            mc_params
        )

        mc_bt, mc_metrics = quant_backtest(
            research_data,
            mc_signal,
            research_capital,
            5,
            5
        )

        mc_returns = (
            mc_bt["Strategy_Return"]
            .replace(
                [np.inf, -np.inf],
                np.nan
            )
            .dropna()
        )

        mc_returns = mc_returns[
            mc_returns != 0
        ]

        if len(mc_returns) > 20:

            rng = np.random.default_rng(42)

            simulation_days = min(
                252,
                len(mc_returns)
            )

            simulation_matrix = rng.choice(
                mc_returns.values,
                size=(
                    int(mc_simulations),
                    simulation_days
                ),
                replace=True
            )

            simulated_equity = (
                research_capital
                * np.cumprod(
                    1 + simulation_matrix,
                    axis=1
                )
            )

            final_values = (
                simulated_equity[:, -1]
            )

            simulated_returns = (
                final_values /
                research_capital - 1
            )

            simulated_max_dd = []

            for path in simulated_equity:

                peak = np.maximum.accumulate(
                    path
                )

                dd = (
                    path / peak - 1
                )

                simulated_max_dd.append(
                    abs(dd.min())
                )

            simulated_max_dd = np.array(
                simulated_max_dd
            )

            mc_c1, mc_c2, mc_c3, mc_c4 = st.columns(4)

            mc_c1.metric(
                "Median Final Capital",
                f"₹{np.median(final_values):,.0f}"
            )

            mc_c2.metric(
                "5% Worst Capital",
                f"₹{np.percentile(final_values, 5):,.0f}"
            )

            mc_c3.metric(
                "95% Best Capital",
                f"₹{np.percentile(final_values, 95):,.0f}"
            )

            mc_c4.metric(
                "Median Max DD",
                f"{np.median(simulated_max_dd) * 100:.2f}%"
            )

            # Distribution

            fig_mc = go.Figure()

            fig_mc.add_trace(
                go.Histogram(
                    x=simulated_returns * 100,
                    nbinsx=50,
                    name="Simulated Returns"
                )
            )

            fig_mc.add_vline(
                x=0,
                line_dash="dash",
                annotation_text="Break-even"
            )

            fig_mc.update_layout(
                template="plotly_dark",
                height=380,
                title="Monte Carlo Return Distribution",
                xaxis_title="1-Year Simulated Return (%)",
                yaxis_title="Frequency"
            )

            st.plotly_chart(
                fig_mc,
                use_container_width="stretch",
                key="quant_mc_distribution"
            )

            probability_loss = (
                simulated_returns < 0
            ).mean()

            probability_positive = (
                simulated_returns > 0
            ).mean()

            if probability_positive >= 0.70:

                st.success(
                    f"🟢 Monte Carlo: "
                    f"{probability_positive * 100:.1f}% "
                    f"simulations profitable."
                )

            elif probability_positive >= 0.50:

                st.warning(
                    f"🟡 Monte Carlo: "
                    f"{probability_positive * 100:.1f}% "
                    f"simulations profitable."
                )

            else:

                st.error(
                    f"🔴 Monte Carlo: "
                    f"only {probability_positive * 100:.1f}% "
                    f"simulations profitable."
                )

        else:

            st.info(
                "Monte Carlo ke liye sufficient strategy returns nahi hain."
            )

        # ========================================================
        # MARKET REGIME DETECTION
        # ========================================================

        st.markdown(
            "### 🌦️ Market Regime Detection"
        )

        regime = research_data.copy()

        regime["SMA50"] = (
            regime["Close"]
            .rolling(50)
            .mean()
        )

        regime["SMA200"] = (
            regime["Close"]
            .rolling(200)
            .mean()
        )

        regime["Vol20"] = (
            regime["Return"]
            .rolling(20)
            .std()
            * np.sqrt(252)
        )

        latest = regime.iloc[-1]

        current_price = latest["Close"]
        sma50 = latest["SMA50"]
        sma200 = latest["SMA200"]
        volatility = latest["Vol20"]

        if (
            current_price > sma200
            and sma50 > sma200
        ):

            market_regime = "🟢 BULL TREND"

        elif (
            current_price < sma200
            and sma50 < sma200
        ):

            market_regime = "🔴 BEAR TREND"

        else:

            market_regime = "🟡 SIDEWAYS / TRANSITION"


        regime_c1, regime_c2, regime_c3 = st.columns(3)

        regime_c1.metric(
            "Current Regime",
            market_regime
        )

        regime_c2.metric(
            "Price vs SMA200",
            f"{((current_price / sma200) - 1) * 100:.2f}%"
            if pd.notna(sma200)
            else "N/A"
        )

        regime_c3.metric(
            "Annualized Volatility",
            f"{volatility * 100:.2f}%"
            if pd.notna(volatility)
            else "N/A"
        )


        # ========================================================
        # QUANT ROBUSTNESS SCORE
        # ========================================================

        st.markdown(
            "###  Quant Robustness Score"
        )

        score = 0

        # Sharpe
        base_sharpe = (
            mc_metrics["Sharpe"]
            if mc_metrics
            else 0
        )

        if base_sharpe >= 2:
            score += 25
        elif base_sharpe >= 1:
            score += 18
        elif base_sharpe > 0:
            score += 10

        # Drawdown
        base_dd = (
            mc_metrics["Max Drawdown"]
            if mc_metrics
            else 1
        )

        if base_dd < 0.10:
            score += 20
        elif base_dd < 0.20:
            score += 15
        elif base_dd < 0.30:
            score += 8

        # Win rate
        base_win = (
            mc_metrics["Win Rate"]
            if mc_metrics
            else 0
        )

        if base_win >= 0.60:
            score += 20
        elif base_win >= 0.50:
            score += 14
        elif base_win >= 0.40:
            score += 8

        # Profit factor
        base_pf = (
            mc_metrics["Profit Factor"]
            if mc_metrics
            else 0
        )

        if np.isfinite(base_pf):

            if base_pf >= 2:
                score += 20

            elif base_pf >= 1.5:
                score += 15

            elif base_pf >= 1:
                score += 8

        else:

            score += 20

        # Monte Carlo
        if (
            len(mc_returns) > 20
        ):

            if probability_positive >= 0.70:
                score += 15

            elif probability_positive >= 0.55:
                score += 10

            elif probability_positive >= 0.50:
                score += 5


        score = min(
            100,
            int(score)
        )


        score_c1, score_c2 = st.columns(
            [1, 3]
        )

        with score_c1:

            st.metric(
                "Robustness Score",
                f"{score}/100"
            )

        with score_c2:

            st.progress(
                score / 100
            )

            if score >= 80:

                st.success(
                    "🟢 Strong research characteristics"
                )

            elif score >= 60:

                st.info(
                    "🟡 Moderate robustness — further validation required"
                )

            elif score >= 40:

                st.warning(
                    "🟠 Weak/moderate strategy robustness"
                )

            else:

                st.error(
                    "🔴 High research risk / weak historical edge"
                )


        # ========================================================
        # AI-STYLE RESEARCH SUMMARY
        # ========================================================

        st.markdown(
            "### 🧠 Research Summary"
        )

        summary_points = []

        if base_sharpe >= 1:

            summary_points.append(
                "Risk-adjusted performance historically positive hai."
            )

        else:

            summary_points.append(
                "Risk-adjusted performance weak hai."
            )

        if base_dd < 0.20:

            summary_points.append(
                "Maximum drawdown relatively controlled raha."
            )

        else:

            summary_points.append(
                "Drawdown significant raha — position sizing important hai."
            )

        if probability_positive >= 0.60:

            summary_points.append(
                "Monte Carlo simulations me majority outcomes profitable rahe."
            )

        else:

            summary_points.append(
                "Monte Carlo results uncertain hain."
            )

        if market_regime.startswith("🟢"):

            summary_points.append(
                "Current market regime bullish trend jaisa behave kar raha hai."
            )

        elif market_regime.startswith("🔴"):

            summary_points.append(
                "Current market regime bearish trend jaisa behave kar raha hai."
            )

        else:

            summary_points.append(
                "Current market regime transition/sideways zone me hai."
            )

        for point in summary_points:

            st.write(
                f"• {point}"
            )


        # ========================================================
        # DOWNLOAD RESEARCH REPORT
        # ========================================================

        research_report = pd.DataFrame(
            {
                "Metric": [
                    "Strategy",
                    "Current Regime",
                    "Robustness Score",
                    "Sharpe",
                    "Sortino",
                    "CAGR",
                    "Max Drawdown",
                    "Win Rate",
                    "Profit Factor",
                    "Monte Carlo Profit Probability"
                ],

                "Value": [
                    research_strategy,
                    market_regime,
                    score,
                    mc_metrics.get(
                        "Sharpe",
                        np.nan
                    ),
                    mc_metrics.get(
                        "Sortino",
                        np.nan
                    ),
                    mc_metrics.get(
                        "CAGR",
                        np.nan
                    ),
                    mc_metrics.get(
                        "Max Drawdown",
                        np.nan
                    ),
                    mc_metrics.get(
                        "Win Rate",
                        np.nan
                    ),
                    mc_metrics.get(
                        "Profit Factor",
                        np.nan
                    ),
                    probability_positive
                    if len(mc_returns) > 20
                    else np.nan
                ]
            }
        )

        st.download_button(
            "📥 Download Quant Research Report",
            research_report.to_csv(
                index=False
            ).encode("utf-8"),
            file_name=(
                f"{q_symbol.upper()}_"
                f"quant_research_report.csv"
            ),
            mime="text/csv",
            key="quant_v3_download"
        )

            # ============================================================
    # QUANT V4 — PORTFOLIO + RISK + POSITION SIZING ENGINE
    # ============================================================

    st.markdown("---")
    st.subheader("🚀 Quant V4 — Portfolio & Risk Engine")

    st.caption(
        "Portfolio backtesting, position sizing, risk analytics and "
        "portfolio optimization research."
    )

    # ------------------------------------------------------------
    # 1. PORTFOLIO STOCK SELECTION
    # ------------------------------------------------------------

    v4_default_stocks = [
        "RELIANCE.NS",
        "TCS.NS",
        "HDFCBANK.NS",
        "INFY.NS",
        "ICICIBANK.NS",
        "SBIN.NS",
        "ITC.NS",
        "LT.NS",
    ]

    v4_stocks = st.multiselect(
        "📊 Select Portfolio Stocks",
        options=v4_default_stocks,
        default=v4_default_stocks[:5],
        key="quant_v4_stocks"
    )

    col_v4_1, col_v4_2, col_v4_3 = st.columns(3)

    with col_v4_1:
        v4_capital = st.number_input(
            "💰 Portfolio Capital",
            min_value=10000,
            value=100000,
            step=10000,
            key="quant_v4_capital"
        )

    with col_v4_2:
        v4_period = st.selectbox(
            "📅 Backtest Period",
            ["1y", "2y", "3y", "5y"],
            index=1,
            key="quant_v4_period"
        )

    with col_v4_3:
        v4_sizing = st.selectbox(
            "⚖️ Position Sizing",
            [
                "Equal Weight",
                "Volatility Weighted",
                "Risk Parity Proxy"
            ],
            key="quant_v4_sizing"
        )


    # ------------------------------------------------------------
    # 2. PORTFOLIO SETTINGS
    # ------------------------------------------------------------

    col_v4_4, col_v4_5, col_v4_6 = st.columns(3)

    with col_v4_4:
        v4_fee_bps = st.number_input(
            "Brokerage / Fees (bps)",
            min_value=0.0,
            value=5.0,
            step=0.5,
            key="quant_v4_fee"
        )

    with col_v4_5:
        v4_slippage_bps = st.number_input(
            "Slippage (bps)",
            min_value=0.0,
            value=5.0,
            step=0.5,
            key="quant_v4_slippage"
        )

    with col_v4_6:
        v4_max_position = st.slider(
            "Max Position %",
            10,
            100,
            40,
            key="quant_v4_max_position"
        ) / 100


    # ------------------------------------------------------------
    # 3. DOWNLOAD PORTFOLIO DATA
    # ------------------------------------------------------------

    if st.button(
        "▶️ Run Quant V4 Portfolio Research",
        use_container_width="stretch",
        key="run_quant_v4"
    ):

        if len(v4_stocks) < 2:
            st.warning("Please select at least 2 stocks.")
            st.stop()

        v4_data = {}

        progress_v4 = st.progress(0)

        for i, symbol in enumerate(v4_stocks):

            try:
                ticker = yf.Ticker(symbol)

                hist = ticker.history(
                    period=v4_period,
                    auto_adjust=True
                )

                if hist is not None and not hist.empty:
                    hist = hist[["Close"]].copy()
                    hist.columns = [symbol]
                    v4_data[symbol] = hist[symbol]

            except Exception:
                pass

            progress_v4.progress(
                int((i + 1) / len(v4_stocks) * 100)
            )

        progress_v4.empty()

        if len(v4_data) < 2:
            st.error("Unable to download enough portfolio data.")
            st.stop()

        # --------------------------------------------------------
        # 4. CREATE PRICE MATRIX
        # --------------------------------------------------------

        v4_prices = pd.concat(
            v4_data.values(),
            axis=1
        )

        v4_prices.columns = list(v4_data.keys())

        v4_prices = v4_prices.ffill().dropna()

        if len(v4_prices) < 100:
            st.warning("Not enough historical observations.")
            st.stop()

        # --------------------------------------------------------
        # 5. RETURNS
        # --------------------------------------------------------

        v4_returns = v4_prices.pct_change().dropna()

        # --------------------------------------------------------
        # 6. VOLATILITY
        # --------------------------------------------------------

        v4_volatility = v4_returns.std() * np.sqrt(252)

        # --------------------------------------------------------
        # 7. POSITION WEIGHTS
        # --------------------------------------------------------

        if v4_sizing == "Equal Weight":

            v4_weights = pd.Series(
                1 / len(v4_returns.columns),
                index=v4_returns.columns
            )

        elif v4_sizing == "Volatility Weighted":

            inverse_vol = 1 / v4_volatility.replace(0, np.nan)

            inverse_vol = inverse_vol.fillna(0)

            v4_weights = inverse_vol / inverse_vol.sum()

        else:

            # Risk parity proxy
            inverse_vol = 1 / v4_volatility.replace(0, np.nan)

            inverse_vol = inverse_vol.fillna(0)

            v4_weights = inverse_vol / inverse_vol.sum()

        # --------------------------------------------------------
        # 8. MAX POSITION CONSTRAINT
        # --------------------------------------------------------

        v4_weights = v4_weights.clip(
            upper=v4_max_position
        )

        if v4_weights.sum() > 0:
            v4_weights = v4_weights / v4_weights.sum()

        # --------------------------------------------------------
        # 9. PORTFOLIO RETURNS
        # --------------------------------------------------------

        v4_portfolio_returns = (
            v4_returns * v4_weights
        ).sum(axis=1)

        # Transaction-cost approximation
        v4_cost = (
            (v4_fee_bps + v4_slippage_bps) / 10000
        )

        v4_turnover = v4_weights.abs().sum()

        v4_portfolio_returns = (
            v4_portfolio_returns
            - (v4_cost * v4_turnover / 252)
        )

        # --------------------------------------------------------
        # 10. EQUITY CURVE
        # --------------------------------------------------------

        v4_equity = (
            1 + v4_portfolio_returns
        ).cumprod() * v4_capital

        # --------------------------------------------------------
        # 11. RISK METRICS
        # --------------------------------------------------------

        v4_total_return = (
            v4_equity.iloc[-1] / v4_capital
        ) - 1

        v4_years = (
            len(v4_portfolio_returns) / 252
        )

        if v4_years > 0:

            v4_cagr = (
                v4_equity.iloc[-1] / v4_capital
            ) ** (1 / v4_years) - 1

        else:
            v4_cagr = 0

        v4_ann_vol = (
            v4_portfolio_returns.std()
            * np.sqrt(252)
        )

        if v4_ann_vol > 0:

            v4_sharpe = (
                v4_portfolio_returns.mean()
                / v4_portfolio_returns.std()
            ) * np.sqrt(252)

        else:
            v4_sharpe = 0

        # --------------------------------------------------------
        # 12. DRAWDOWN
        # --------------------------------------------------------

        v4_running_max = v4_equity.cummax()

        v4_drawdown = (
            v4_equity / v4_running_max
        ) - 1

        v4_max_dd = v4_drawdown.min()

        # --------------------------------------------------------
        # 13. VAR / CVAR
        # --------------------------------------------------------

        v4_var_95 = (
            v4_portfolio_returns
            .quantile(0.05)
        )

        v4_cvar_95 = (
            v4_portfolio_returns[
                v4_portfolio_returns <= v4_var_95
            ].mean()
        )

        # --------------------------------------------------------
        # 14. BETA VS NIFTY
        # --------------------------------------------------------

        try:

            v4_nifty = yf.Ticker("^NSEI").history(
                period=v4_period,
                auto_adjust=True
            )["Close"]

            v4_nifty_returns = (
                v4_nifty.pct_change()
                .dropna()
            )

            v4_beta_df = pd.concat(
                [
                    v4_portfolio_returns,
                    v4_nifty_returns
                ],
                axis=1
            ).dropna()

            v4_beta_df.columns = [
                "Portfolio",
                "NIFTY"
            ]

            if v4_beta_df["NIFTY"].var() > 0:

                v4_beta = (
                    v4_beta_df["Portfolio"]
                    .cov(v4_beta_df["NIFTY"])
                    /
                    v4_beta_df["NIFTY"].var()
                )

            else:
                v4_beta = 0

        except Exception:

            v4_beta = np.nan

        # --------------------------------------------------------
        # 15. ALPHA
        # --------------------------------------------------------

        if not np.isnan(v4_beta):

            try:

                nifty_mean = v4_beta_df["NIFTY"].mean()

                portfolio_mean = (
                    v4_beta_df["Portfolio"].mean()
                )

                v4_alpha = (
                    portfolio_mean
                    -
                    v4_beta * nifty_mean
                ) * 252

            except Exception:

                v4_alpha = np.nan

        else:

            v4_alpha = np.nan

        # --------------------------------------------------------
        # 16. WIN RATE
        # --------------------------------------------------------

        v4_win_rate = (
            (v4_portfolio_returns > 0).mean()
        )

        # --------------------------------------------------------
        # 17. PROFIT FACTOR
        # --------------------------------------------------------

        v4_profit = (
            v4_portfolio_returns[
                v4_portfolio_returns > 0
            ].sum()
        )

        v4_loss = abs(
            v4_portfolio_returns[
                v4_portfolio_returns < 0
            ].sum()
        )

        if v4_loss > 0:
            v4_profit_factor = (
                v4_profit / v4_loss
            )
        else:
            v4_profit_factor = np.inf

        # --------------------------------------------------------
        # 18. PERFORMANCE METRICS UI
        # --------------------------------------------------------

        st.markdown("### 📈 Portfolio Performance")

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Total Return",
            f"{v4_total_return * 100:.2f}%"
        )

        m2.metric(
            "CAGR",
            f"{v4_cagr * 100:.2f}%"
        )

        m3.metric(
            "Sharpe",
            f"{v4_sharpe:.2f}"
        )

        m4.metric(
            "Max Drawdown",
            f"{v4_max_dd * 100:.2f}%"
        )

        m5, m6, m7, m8 = st.columns(4)

        m5.metric(
            "Volatility",
            f"{v4_ann_vol * 100:.2f}%"
        )

        m6.metric(
            "Beta",
            f"{v4_beta:.2f}"
            if not np.isnan(v4_beta)
            else "N/A"
        )

        m7.metric(
            "Win Rate",
            f"{v4_win_rate * 100:.2f}%"
        )

        m8.metric(
            "Profit Factor",
            f"{v4_profit_factor:.2f}"
            if np.isfinite(v4_profit_factor)
            else "∞"
        )

        # --------------------------------------------------------
        # 19. FINAL CAPITAL
        # --------------------------------------------------------

        st.success(
            f"💰 Final Portfolio Value: "
            f"₹{v4_equity.iloc[-1]:,.2f}"
        )

        # --------------------------------------------------------
        # 20. EQUITY CURVE
        # --------------------------------------------------------

        st.markdown("### 📊 Portfolio Equity Curve")

        fig_v4_equity = go.Figure()

        fig_v4_equity.add_trace(
            go.Scatter(
                x=v4_equity.index,
                y=v4_equity.values,
                mode="lines",
                name="Portfolio"
            )
        )

        fig_v4_equity.update_layout(
            xaxis_title="Date",
            yaxis_title="Portfolio Value",
            hovermode="x unified"
        )

        st.plotly_chart(
            fig_v4_equity,
            use_container_width="stretch",
            key="quant_v4_equity"
        )

        # --------------------------------------------------------
        # 21. DRAWDOWN CHART
        # --------------------------------------------------------

        st.markdown("### 📉 Portfolio Drawdown")

        fig_v4_dd = go.Figure()

        fig_v4_dd.add_trace(
            go.Scatter(
                x=v4_drawdown.index,
                y=v4_drawdown.values * 100,
                mode="lines",
                name="Drawdown"
            )
        )

        fig_v4_dd.update_layout(
            xaxis_title="Date",
            yaxis_title="Drawdown (%)",
            hovermode="x unified"
        )

        st.plotly_chart(
            fig_v4_dd,
            use_container_width="stretch",
            key="quant_v4_drawdown"
        )

        # --------------------------------------------------------
        # 22. ALLOCATION
        # --------------------------------------------------------

        st.markdown("### ⚖️ Portfolio Allocation")

        allocation_df = pd.DataFrame({
            "Stock": v4_weights.index,
            "Weight": v4_weights.values
        })

        fig_v4_alloc = px.pie(
            allocation_df,
            names="Stock",
            values="Weight",
            title="Portfolio Allocation"
        )

        st.plotly_chart(
            fig_v4_alloc,
            use_container_width="stretch",
            key="quant_v4_allocation"
        )

        # --------------------------------------------------------
        # 23. WEIGHT TABLE
        # --------------------------------------------------------

        allocation_display = allocation_df.copy()

        allocation_display["Weight"] = (
            allocation_display["Weight"] * 100
        ).round(2)

        allocation_display["Capital"] = (
            allocation_display["Weight"] / 100
            * v4_capital
        ).round(2)

        allocation_display.columns = [
            "Stock",
            "Weight %",
            "Capital ₹"
        ]

        st.dataframe(
            allocation_display,
            use_container_width="stretch",
            hide_index=True
        )

        # --------------------------------------------------------
        # 24. STOCK RISK TABLE
        # --------------------------------------------------------

        st.markdown("### 🛡️ Individual Stock Risk")

        v4_risk_table = pd.DataFrame({
            "Stock": v4_volatility.index,
            "Annual Volatility %": (
                v4_volatility.values * 100
            )
        })

        v4_risk_table = v4_risk_table.sort_values(
            "Annual Volatility %",
            ascending=False
        )

        st.dataframe(
            v4_risk_table.round(2),
            use_container_width="stretch",
            hide_index=True
        )

        # --------------------------------------------------------
        # 25. CORRELATION MATRIX
        # --------------------------------------------------------

        st.markdown("### 🔗 Portfolio Correlation Matrix")

        v4_corr = v4_returns.corr()

        fig_v4_corr = px.imshow(
            v4_corr,
            text_auto=".2f",
            aspect="auto",
            title="Stock Return Correlation"
        )

        st.plotly_chart(
            fig_v4_corr,
            use_container_width="stretch",
            key="quant_v4_corr"
        )

        # --------------------------------------------------------
        # 26. RISK-RETURN MAP
        # --------------------------------------------------------

        st.markdown("### 🎯 Risk vs Return")

        v4_stock_return = (
            v4_returns.mean() * 252
        )

        v4_risk_return = pd.DataFrame({
            "Stock": v4_stock_return.index,
            "Annual Return": v4_stock_return.values,
            "Annual Risk": v4_volatility.values
        })

        fig_v4_rr = px.scatter(
            v4_risk_return,
            x="Annual Risk",
            y="Annual Return",
            text="Stock",
            title="Risk vs Return"
        )

        fig_v4_rr.update_traces(
            textposition="top center"
        )

        st.plotly_chart(
            fig_v4_rr,
            use_container_width="stretch",
            key="quant_v4_risk_return"
        )

        # --------------------------------------------------------
        # 27. PORTFOLIO RISK SCORE
        # --------------------------------------------------------

        v4_risk_score = 100

        if v4_ann_vol > 0.30:
            v4_risk_score -= 20
        elif v4_ann_vol > 0.20:
            v4_risk_score -= 10

        if abs(v4_max_dd) > 0.30:
            v4_risk_score -= 25
        elif abs(v4_max_dd) > 0.20:
            v4_risk_score -= 15

        if abs(v4_beta) > 1.30 if not np.isnan(v4_beta) else False:
            v4_risk_score -= 10

        if v4_sharpe > 1:
            v4_risk_score += 5

        v4_risk_score = int(
            np.clip(v4_risk_score, 0, 100)
        )

        st.markdown("### 🧠 Portfolio Risk Score")

        r1, r2 = st.columns(2)

        with r1:
            st.metric(
                "Risk Score",
                f"{v4_risk_score}/100"
            )

        with r2:

            if v4_risk_score >= 80:
                st.success("🟢 Strong Risk Profile")

            elif v4_risk_score >= 60:
                st.info("🟡 Moderate Risk")

            else:
                st.warning("🔴 High Risk")

        # --------------------------------------------------------
        # 28. QUANT V4 RESEARCH SUMMARY
        # --------------------------------------------------------

        st.markdown("### 🤖 Quant V4 Research Summary")

        if v4_sharpe >= 1:
            st.write(
                "• Portfolio has a strong risk-adjusted return profile."
            )
        elif v4_sharpe >= 0.5:
            st.write(
                "• Portfolio has a moderate risk-adjusted return profile."
            )
        else:
            st.write(
                "• Risk-adjusted performance is currently weak."
            )

        if abs(v4_max_dd) < 0.15:
            st.write(
                "• Historical drawdown is relatively controlled."
            )
        elif abs(v4_max_dd) < 0.30:
            st.write(
                "• Portfolio experienced meaningful historical drawdowns."
            )
        else:
            st.write(
                "• Portfolio has experienced high historical drawdown."
            )

        if not np.isnan(v4_beta):

            if v4_beta > 1:
                st.write(
                    "• Portfolio is more sensitive to NIFTY movements."
                )
            else:
                st.write(
                    "• Portfolio has lower market sensitivity than NIFTY."
                )

        st.write(
            f"• Position sizing method: **{v4_sizing}**"
        )

        st.write(
            f"• Maximum allowed single-stock allocation: "
            f"**{v4_max_position * 100:.0f}%**"
        )

        # --------------------------------------------------------
        # 29. CSV EXPORT
        # --------------------------------------------------------

        v4_report = pd.DataFrame({
            "Metric": [
                "Initial Capital",
                "Final Capital",
                "Total Return",
                "CAGR",
                "Annual Volatility",
                "Sharpe",
                "Max Drawdown",
                "VaR 95",
                "CVaR 95",
                "Beta",
                "Alpha",
                "Win Rate",
                "Profit Factor",
                "Risk Score"
            ],
            "Value": [
                v4_capital,
                v4_equity.iloc[-1],
                v4_total_return,
                v4_cagr,
                v4_ann_vol,
                v4_sharpe,
                v4_max_dd,
                v4_var_95,
                v4_cvar_95,
                v4_beta,
                v4_alpha,
                v4_win_rate,
                v4_profit_factor,
                v4_risk_score
            ]
        })

        st.download_button(
            "📥 Download Quant V4 Research Report",
            data=v4_report.to_csv(index=False).encode("utf-8"),
            file_name="BharatFinAI_Quant_V4_Report.csv",
            mime="text/csv",
            key="download_quant_v4"
        )


    # ============================================================
    # END QUANT V4



    # ============================================================
    # QUANT V5 — ML QUANT SIGNAL ENGINE
    # ============================================================

    st.markdown("---")
    st.subheader("🤖 Quant V5 — ML Quant Signal Engine")
    st.caption(
        "Machine-learning based directional signal research. "
        "Time-series aware validation. No random shuffle of financial data."
    )

    v5_c1, v5_c2, v5_c3 = st.columns(3)
    with v5_c1:
        v5_symbol = st.text_input("Stock Symbol", value="RELIANCE", key="quant_v5_symbol")
    with v5_c2:
        v5_period = st.selectbox("History Period", ["1y", "2y", "3y", "5y"], index=2, key="quant_v5_period")
    with v5_c3:
        v5_horizon = st.selectbox("Prediction Horizon (days)", [1, 3, 5, 10], index=1, key="quant_v5_horizon")

    v5_threshold = st.slider("Future Return Threshold (%) for BUY", 0.5, 5.0, 1.0, 0.1, key="quant_v5_thresh") / 100

    if st.button("▶️ Run ML Analysis", key="run_quant_v5", use_container_width="stretch"):
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import (
                accuracy_score, precision_score, recall_score, f1_score,
                roc_auc_score, confusion_matrix
            )
            from sklearn.preprocessing import StandardScaler
            import warnings
            warnings.filterwarnings("ignore")

            yf_sym = v5_symbol.upper() if v5_symbol.upper().endswith(".NS") else v5_symbol.upper() + ".NS"
            hist = yf.Ticker(yf_sym).history(period=v5_period, auto_adjust=True)

            if hist is None or len(hist) < 120:
                st.warning("Insufficient historical data for reliable ML training (need ~120+ trading days).")
            else:
                df = hist.copy()
                df["Return"] = df["Close"].pct_change()
                df["RSI"] = 100 - (100 / (1 + (
                    df["Close"].diff().clip(lower=0).rolling(14).mean() /
                    (-df["Close"].diff().clip(upper=0).rolling(14).mean()).replace(0, np.nan)
                )))
                df["SMA20"] = df["Close"].rolling(20).mean()
                df["SMA50"] = df["Close"].rolling(50).mean()
                df["EMA12"] = df["Close"].ewm(span=12, adjust=False).mean()
                df["EMA26"] = df["Close"].ewm(span=26, adjust=False).mean()
                df["MACD"] = df["EMA12"] - df["EMA26"]
                df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
                df["BB_Mid"] = df["Close"].rolling(20).mean()
                df["BB_Std"] = df["Close"].rolling(20).std()
                df["BB_Upper"] = df["BB_Mid"] + 2 * df["BB_Std"]
                df["BB_Lower"] = df["BB_Mid"] - 2 * df["BB_Std"]
                df["Momentum"] = df["Close"] / df["Close"].shift(10) - 1
                df["Volatility"] = df["Return"].rolling(20).std()
                df["Volume_Change"] = df["Volume"].pct_change()
                df["ATR"] = (
                    pd.concat([
                        df["High"] - df["Low"],
                        (df["High"] - df["Close"].shift()).abs(),
                        (df["Low"] - df["Close"].shift()).abs()
                    ], axis=1).max(axis=1).rolling(14).mean()
                )
                df["Dist_SMA20"] = (df["Close"] - df["SMA20"]) / df["SMA20"]
                df["Dist_EMA12"] = (df["Close"] - df["EMA12"]) / df["EMA12"]

                # Target: future return > threshold
                df["Future_Return"] = df["Close"].shift(-v5_horizon) / df["Close"] - 1
                df["Target"] = (df["Future_Return"] > v5_threshold).astype(int)

                feature_cols = [
                    "Return", "RSI", "MACD", "MACD_Signal", "SMA20", "SMA50",
                    "EMA12", "EMA26", "Momentum", "Volatility", "Volume_Change",
                    "ATR", "Dist_SMA20", "Dist_EMA12"
                ]
                # Keep only available
                feature_cols = [c for c in feature_cols if c in df.columns]
                data = df[feature_cols + ["Target"]].dropna()

                if len(data) < 80:
                    st.warning("After feature engineering, not enough clean rows for training.")
                else:
                    # Time-series split: first 70% train, last 30% test (NO shuffle)
                    split_idx = int(len(data) * 0.70)
                    X = data[feature_cols]
                    y = data["Target"]
                    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
                    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

                    scaler = StandardScaler()
                    X_train_s = scaler.fit_transform(X_train)
                    X_test_s = scaler.transform(X_test)

                    models = {
                        "Logistic Regression": LogisticRegression(max_iter=500, class_weight="balanced"),
                        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42, class_weight="balanced"),
                        "HistGradientBoosting": HistGradientBoostingClassifier(max_depth=5, learning_rate=0.08, random_state=42),
                    }

                    # Optional XGBoost
                    try:
                        from xgboost import XGBClassifier
                        models["XGBoost (optional)"] = XGBClassifier(
                            n_estimators=80, max_depth=4, learning_rate=0.1,
                            use_label_encoder=False, eval_metric="logloss",
                            random_state=42, verbosity=0
                        )
                    except ImportError:
                        pass

                    results = []
                    trained = {}
                    for name, model in models.items():
                        try:
                            if "Logistic" in name or "XGBoost" in name:
                                model.fit(X_train_s, y_train)
                                pred = model.predict(X_test_s)
                                proba = model.predict_proba(X_test_s)[:, 1] if hasattr(model, "predict_proba") else pred
                            else:
                                model.fit(X_train, y_train)
                                pred = model.predict(X_test)
                                proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else pred

                            acc = accuracy_score(y_test, pred)
                            prec = precision_score(y_test, pred, zero_division=0)
                            rec = recall_score(y_test, pred, zero_division=0)
                            f1 = f1_score(y_test, pred, zero_division=0)
                            try:
                                auc = roc_auc_score(y_test, proba)
                            except Exception:
                                auc = np.nan

                            results.append({
                                "Model": name,
                                "Accuracy": round(acc, 3),
                                "Precision": round(prec, 3),
                                "Recall": round(rec, 3),
                                "F1": round(f1, 3),
                                "ROC-AUC": round(auc, 3) if not np.isnan(auc) else "N/A"
                            })
                            trained[name] = (model, proba, pred)
                        except Exception as e:
                            st.warning(f"{name} failed: {e}")

                    if results:
                        res_df = pd.DataFrame(results).sort_values("F1", ascending=False)
                        st.markdown("### Model Comparison")
                        st.dataframe(res_df, use_container_width="stretch", hide_index=True)

                        best_name = res_df.iloc[0]["Model"]
                        best_model, best_proba, best_pred = trained[best_name]

                        st.success(f"Best model by F1: **{best_name}**")

                        # Confusion matrix
                        cm = confusion_matrix(y_test, best_pred)
                        st.markdown("#### Confusion Matrix (Best Model)")
                        st.write(pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]))

                        # Latest signal
                        latest_feat = X.iloc[[-1]]
                        if "Logistic" in best_name or "XGBoost" in best_name:
                            latest_s = scaler.transform(latest_feat)
                            latest_prob = best_model.predict_proba(latest_s)[0, 1]
                            latest_sig = best_model.predict(latest_s)[0]
                        else:
                            latest_prob = best_model.predict_proba(latest_feat)[0, 1]
                            latest_sig = best_model.predict(latest_feat)[0]

                        signal_label = "BUY" if latest_sig == 1 and latest_prob > 0.55 else ("SELL" if latest_prob < 0.40 else "HOLD")
                        st.metric("ML Signal (latest)", signal_label)
                        st.metric("Prediction Probability (up)", f"{latest_prob*100:.1f}%")

                        # Feature importance
                        st.markdown("#### Feature Importance")
                        if hasattr(best_model, "feature_importances_"):
                            imp = pd.Series(best_model.feature_importances_, index=feature_cols).sort_values(ascending=False)
                            fig_imp = px.bar(x=imp.values, y=imp.index, orientation="h", title="Feature Importance")
                            st.plotly_chart(fig_imp, use_container_width="stretch", key="v5_feat_imp")
                        elif hasattr(best_model, "coef_"):
                            coef = pd.Series(np.abs(best_model.coef_[0]), index=feature_cols).sort_values(ascending=False)
                            fig_imp = px.bar(x=coef.values, y=coef.index, orientation="h", title="|Coefficient| Importance")
                            st.plotly_chart(fig_imp, use_container_width="stretch", key="v5_coef_imp")

                        # Simple ML equity curve (long when predicted 1)
                        test_returns = df.loc[X_test.index, "Return"].fillna(0)
                        ml_pos = pd.Series(best_pred, index=X_test.index).shift(1).fillna(0)  # avoid look-ahead
                        ml_eq = (1 + test_returns * ml_pos).cumprod()
                        bh_eq = (1 + test_returns).cumprod()

                        fig_eq = go.Figure()
                        fig_eq.add_trace(go.Scatter(x=ml_eq.index, y=ml_eq.values, name="ML Strategy"))
                        fig_eq.add_trace(go.Scatter(x=bh_eq.index, y=bh_eq.values, name="Buy & Hold"))
                        fig_eq.update_layout(title="ML vs Buy & Hold (Test Period)", template="plotly_dark")
                        st.plotly_chart(fig_eq, use_container_width="stretch", key="v5_equity")

                        # Metrics
                        ml_ret = ml_eq.iloc[-1] - 1 if len(ml_eq) else 0
                        bh_ret = bh_eq.iloc[-1] - 1 if len(bh_eq) else 0
                        ml_dd = ((ml_eq / ml_eq.cummax()) - 1).min() if len(ml_eq) else 0
                        ml_sharpe = (test_returns * ml_pos).mean() / (test_returns * ml_pos).std() * np.sqrt(252) if (test_returns * ml_pos).std() > 0 else 0

                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("ML Test Return", f"{ml_ret*100:.1f}%")
                        m2.metric("Buy&Hold Return", f"{bh_ret*100:.1f}%")
                        m3.metric("ML Max DD", f"{ml_dd*100:.1f}%")
                        m4.metric("ML Sharpe (approx)", f"{ml_sharpe:.2f}")

                        # ML Quant Score
                        f1_best = res_df.iloc[0]["F1"]
                        ml_score = int(min(100, max(0, f1_best * 60 + (0.5 if ml_ret > bh_ret else 0) * 20 + (30 if ml_sharpe > 0.5 else 10))))
                        st.metric("ML Quant Score", f"{ml_score}/100")
                        st.session_state["v5_ml_score"] = ml_score
                        st.session_state["v5_signal"] = signal_label
                        st.session_state["v5_best_model"] = best_name

        except Exception as e:
            st.error(f"ML engine error: {e}")
            st.info("Ensure scikit-learn is installed and the stock has sufficient history.")

    # ============================================================
    # QUANT V6 — ADVANCED RISK + FACTOR ENGINE
    # ============================================================

    st.markdown("---")
    st.subheader("🛡️ Quant V6 — Advanced Risk + Factor Engine")
    st.caption("Institutional-style factor and risk analytics (calculated from market data).")

    v6_c1, v6_c2 = st.columns(2)
    with v6_c1:
        v6_symbol = st.text_input("Stock Symbol", value="RELIANCE", key="quant_v6_symbol")
    with v6_c2:
        v6_period = st.selectbox("Period", ["1y", "2y", "3y", "5y"], index=1, key="quant_v6_period")

    if st.button("▶️ Run Risk & Factor Analysis", key="run_quant_v6", use_container_width="stretch"):
        try:
            yf_sym = v6_symbol.upper() if v6_symbol.upper().endswith(".NS") else v6_symbol.upper() + ".NS"
            hist = yf.Ticker(yf_sym).history(period=v6_period, auto_adjust=True)
            nifty = yf.Ticker("^NSEI").history(period=v6_period, auto_adjust=True)

            if hist is None or len(hist) < 60:
                st.warning("Insufficient data.")
            else:
                ret = hist["Close"].pct_change().dropna()
                vol = ret.std() * np.sqrt(252)
                downside = ret[ret < 0].std() * np.sqrt(252) if (ret < 0).any() else 0
                cum = (1 + ret).cumprod()
                dd = (cum / cum.cummax() - 1).min()
                var95 = np.percentile(ret, 5)
                cvar95 = ret[ret <= var95].mean() if (ret <= var95).any() else var95

                # Beta
                if nifty is not None and not nifty.empty:
                    nret = nifty["Close"].pct_change().dropna()
                    aligned = pd.concat([ret, nret], axis=1).dropna()
                    aligned.columns = ["s", "n"]
                    beta = aligned["s"].cov(aligned["n"]) / aligned["n"].var() if aligned["n"].var() > 0 else np.nan
                else:
                    beta = np.nan

                # Factors
                mom = hist["Close"].iloc[-1] / hist["Close"].iloc[-21] - 1 if len(hist) > 21 else np.nan  # 1m momentum
                mom_3m = hist["Close"].iloc[-1] / hist["Close"].iloc[-63] - 1 if len(hist) > 63 else np.nan
                vol_factor = vol
                trend_strength = (hist["Close"].iloc[-1] / hist["Close"].rolling(50).mean().iloc[-1] - 1) if len(hist) > 50 else np.nan
                rel_strength = mom  # proxy vs itself; better would be vs nifty but simple
                liquidity = hist["Volume"].tail(20).mean() if "Volume" in hist else np.nan

                # Regime
                sma50 = hist["Close"].rolling(50).mean().iloc[-1]
                sma200 = hist["Close"].rolling(200).mean().iloc[-1] if len(hist) > 200 else sma50
                price = hist["Close"].iloc[-1]
                if price > sma200 and sma50 > sma200:
                    regime = "🟢 BULL"
                elif price < sma200 and sma50 < sma200:
                    regime = "🔴 BEAR"
                else:
                    regime = "🟡 SIDEWAYS"
                if vol > 0.35:
                    regime += " | HIGH VOL"
                elif vol < 0.15:
                    regime += " | LOW VOL"

                st.markdown("### Factor Scorecard")
                factor_df = pd.DataFrame({
                    "Factor": ["Momentum (1M)", "Momentum (3M)", "Volatility", "Trend Strength", "Liquidity (avg vol)", "Beta vs NIFTY"],
                    "Value": [
                        f"{mom*100:.2f}%" if pd.notna(mom) else "N/A",
                        f"{mom_3m*100:.2f}%" if pd.notna(mom_3m) else "N/A",
                        f"{vol*100:.2f}%",
                        f"{trend_strength*100:.2f}%" if pd.notna(trend_strength) else "N/A",
                        f"{liquidity:,.0f}" if pd.notna(liquidity) else "N/A",
                        f"{beta:.2f}" if pd.notna(beta) else "N/A"
                    ]
                })
                st.dataframe(factor_df, use_container_width="stretch", hide_index=True)

                st.markdown("### Risk Metrics")
                r1, r2, r3, r4 = st.columns(4)
                r1.metric("Ann. Volatility", f"{vol*100:.1f}%")
                r2.metric("Downside Vol", f"{downside*100:.1f}%")
                r3.metric("Max Drawdown", f"{dd*100:.1f}%")
                r4.metric("VaR 95% (daily)", f"{var95*100:.2f}%")

                r5, r6, r7 = st.columns(3)
                r5.metric("CVaR 95%", f"{cvar95*100:.2f}%")
                r6.metric("Beta", f"{beta:.2f}" if pd.notna(beta) else "N/A")
                r7.metric("Regime", regime)

                # Overall Risk Score (higher = safer)
                risk_score = 100
                if vol > 0.40: risk_score -= 25
                elif vol > 0.25: risk_score -= 12
                if abs(dd) > 0.35: risk_score -= 25
                elif abs(dd) > 0.20: risk_score -= 12
                if pd.notna(beta) and beta > 1.4: risk_score -= 10
                risk_score = int(np.clip(risk_score, 0, 100))
                st.metric("Overall Risk Score (higher = lower risk)", f"{risk_score}/100")
                st.session_state["v6_risk_score"] = risk_score
                st.session_state["v6_regime"] = regime

                # Drawdown chart
                dd_series = (cum / cum.cummax() - 1) * 100
                fig_dd = go.Figure(go.Scatter(x=dd_series.index, y=dd_series.values, fill="tozeroy", name="Drawdown %"))
                fig_dd.update_layout(title="Drawdown", template="plotly_dark", yaxis_title="%")
                st.plotly_chart(fig_dd, use_container_width="stretch", key="v6_dd")

        except Exception as e:
            st.error(f"Risk engine error: {e}")

    # ============================================================
    # QUANT V7 — INSTITUTIONAL RESEARCH INTELLIGENCE
    # ============================================================

    st.markdown("---")
    st.subheader("🏛️ Quant V7 — Institutional Research Intelligence")
    st.caption(
        "Transparent multi-factor research summary. "
        "Clearly separates real market data, calculated metrics, model predictions and AI-style interpretation. "
        "Not equivalent to any commercial institutional platform."
    )

    if st.button("▶️ Generate Quant Conviction Report", key="run_quant_v7", use_container_width="stretch"):
        # Aggregate scores from session or compute light versions
        ml_score = st.session_state.get("v5_ml_score", 50)
        risk_score = st.session_state.get("v6_risk_score", 60)
        regime = st.session_state.get("v6_regime", "Unknown")
        signal = st.session_state.get("v5_signal", "HOLD")
        best_model = st.session_state.get("v5_best_model", "N/A")

        # Simple consistency proxies
        signal_consistency = 70 if signal == "BUY" else (40 if signal == "SELL" else 55)
        risk_consistency = risk_score
        ml_consistency = ml_score
        factor_consistency = 60  # neutral default if V6 not run

        # Conviction components (transparent)
        components = {
            "ML Signal Strength": ml_score,
            "Risk Profile (higher safer)": risk_score,
            "Signal Consistency": signal_consistency,
            "Factor Consistency (proxy)": factor_consistency,
        }
        conviction = int(np.mean(list(components.values())))

        st.markdown("### BharatFinAI Quant Conviction Score")
        st.metric("Overall Conviction", f"{conviction}/100")
        st.progress(conviction / 100)

        st.markdown("#### Score Components (transparent)")
        for k, v in components.items():
            st.write(f"• **{k}**: {v}/100")

        st.markdown("### Research Cases")
        st.info(f"**Bull Case**: Positive momentum / ML BUY probability elevated. Regime: {regime}. Model: {best_model}.")
        st.warning(f"**Bear Case**: Drawdown risk and volatility remain. Signal currently: {signal}.")
        st.error("**Risk Case**: Always size positions according to personal risk tolerance. Past performance ≠ future results.")
        st.success(f"**Quant / ML Case**: Latest ML signal = {signal}. Risk Score = {risk_score}.")
        st.write("**Portfolio Case**: Use Quant V4 allocation tools for multi-stock exposure control.")

        st.markdown("### Final Research Conclusion")
        if conviction >= 75:
            st.success("High quant conviction — multiple engines aligned positively. Still perform independent due diligence.")
        elif conviction >= 55:
            st.info("Moderate quant conviction — mixed signals. Suitable for research watchlist, not aggressive sizing.")
        else:
            st.warning("Low quant conviction — risk or signal engines not aligned. Prefer wait or reduce exposure.")

        st.caption(
            "REAL MARKET DATA → yfinance prices/volumes | "
            "CALCULATED METRICS → returns, vol, drawdown, beta | "
            "MODEL PREDICTIONS → ML classifiers (V5) | "
            "AI-GENERATED INTERPRETATION → this summary layer"
        )

        st.session_state["v7_conviction"] = conviction

    # ============================================================
    # RESEARCH DISCLAIMER
    # ============================================================

    st.divider()

    st.caption(
        "⚠️ Quant Research Disclaimer: Historical backtests do not "
        "guarantee future returns. Results can be affected by "
        "look-ahead bias, survivorship bias, liquidity, taxes, "
        "slippage, transaction costs and overfitting. "
        "Use this module for research and education, not as a "
        "standalone investment decision engine."
    )
    
with tab5:

            st.markdown("## Monte Carlo Simulation")

            mc_symbol = st.text_input(
                "Stock Symbol",
                value="RELIANCE",
                key="mc_stock"
            )

            mc_period = st.selectbox(
                "Period",
                ["6mo", "1y", "2y", "5y"],
                index=1,
                key="mc_period"
            )

            simulations = st.slider(
                "Simulations",
                100,
                5000,
                1000,
                step=100
            )

            if st.button("Run Monte Carlo"):

                import numpy as np

                symbol = mc_symbol.upper()
                yf_symbol = symbol if symbol.endswith(".NS") else symbol + ".NS"

                df = yf.Ticker(yf_symbol).history(period=mc_period)

                if df.empty:
                    st.error("Data nahi mila")
                else:

                    returns = df["Close"].pct_change().dropna()

                    mu = returns.mean()
                    sigma = returns.std()

                    start_price = df["Close"].iloc[-1]

                    future_days = 252

                    paths = np.zeros((future_days, simulations))

                    for i in range(simulations):

                        prices = [start_price]

                        for _ in range(future_days):
                            shock = np.random.normal(mu, sigma)
                            prices.append(prices[-1] * (1 + shock))

                        paths[:, i] = prices[1:]

                    fig = go.Figure()

                    for i in range(min(100, simulations)):
                        fig.add_trace(
                            go.Scatter(
                                y=paths[:, i],
                                mode="lines",
                                line=dict(width=1),
                                showlegend=False
                            )
                        )

                    fig.update_layout(
                        template="plotly_dark",
                        title="Monte Carlo Future Price Paths"
                    )

                    st.plotly_chart(fig, use_container_width="stretch")

                    final_prices = paths[-1]

                    st.metric(
                        "Expected Price",
                        f"₹{final_prices.mean():.2f}"
                    )

                    st.metric(
                        "Best Case",
                        f"₹{final_prices.max():.2f}"
                    )

                    st.metric(
                        "Worst Case",
                        f"₹{final_prices.min():.2f}"
                    )
with tab6:
    # V8 Risk Engine is isolated in ui/risk_tab.py so the legacy app remains intact.
    render_risk_tab()

with tab7:
    st.markdown("##  Portfolio Optimizer")

    investment = st.number_input(
        "Investment Amount (₹)",
        min_value=1000,
        value=50000
    )

    risk_profile = st.selectbox(
        "Risk Profile",
        ["Low", "Medium", "High"]
    )

    horizon = st.selectbox(
        "Investment Horizon",
        ["1 Year", "3 Years", "5 Years", "10 Years"]
    )

    stock_input = st.text_area(
        "Stocks (comma separated)",
        value="RELIANCE,TCS,HDFCBANK,INFY,SBIN"
    )

    st.button("Optimize Portfolio", key="test_btn")

    import numpy as np

    symbols = [s.strip().upper().replace("$", "")for s in stock_input.split(",")if s.strip()]
    price_data = pd.DataFrame()

    for sym in symbols:
        yf_symbol = sym if sym.endswith(".NS") else sym + ".NS"

        try:
            data = yf.Ticker(yf_symbol).history(period="1y")
            if not data.empty:
                price_data[sym] = data["Close"]
        except Exception as e:
            st.warning(f"{sym} skipped: {e}")

    price_data = price_data.dropna()
    st.write("Stocks Found:", symbols)

    if len(price_data.columns) < 2:
        st.error("Kam se kam 2 valid stocks chahiye")
    else:

        returns = price_data.pct_change().dropna()

        corr_matrix = returns.corr()

        mean_returns = returns.mean() * 252
        cov_matrix = returns.cov() * 252

        n = len(price_data.columns)

        portfolio_returns = []
        portfolio_risks = []
        portfolio_sharpes = []

        best_sharpe = -999
        best_weights = None

        if risk_profile == "Low":
            max_weight = 0.30
        elif risk_profile == "Medium":
            max_weight = 0.50
        else:
            max_weight = 0.80


        max_weight = (max(max_weight, 1 / n) + 0.1)

        for _ in range(5000):

            weights = np.random.random(n)
            weights /= np.sum(weights)

            if np.max(weights) > max_weight:
                continue

            portfolio_return = np.sum(mean_returns * weights)

            portfolio_risk = np.sqrt(
                np.dot(weights.T,
                    np.dot(cov_matrix, weights))
            )

            sharpe = portfolio_return / portfolio_risk

            portfolio_returns.append(portfolio_return)

            portfolio_risks.append(portfolio_risk)

            portfolio_sharpes.append(sharpe)

            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_weights = weights
                best_return = portfolio_return
                best_risk = portfolio_risk

        # Efficient Frontier

        frontier_df = pd.DataFrame({
            "Risk": portfolio_risks,
            "Return": portfolio_returns,
            "Sharpe": portfolio_sharpes
        })

        fig_frontier = go.Figure()

        fig_frontier.add_trace(
            go.Scatter(
                x=frontier_df["Risk"],
                y=frontier_df["Return"],
                mode="markers",
                marker=dict(
                    size=5,
                    color=frontier_df["Sharpe"],
                    colorscale="Viridis",
                    showscale=True
                ),
                name="Portfolios"
            )
        )

        fig_frontier.add_trace(
            go.Scatter(
                x=[max(portfolio_risks)],
                y=[max(portfolio_returns)],
                mode="markers",
                marker=dict(size=14, color="red"),
                name="Max Return"
            )
        )

        fig_frontier.update_layout(
            template="plotly_dark",
            title="Efficient Frontier",
            xaxis_title="Risk",
            yaxis_title="Return"
        )

        st.plotly_chart(fig_frontier, use_container_width="stretch")

        result_df = pd.DataFrame({
            "Stock": price_data.columns,
            "Allocation %":
                np.round(best_weights * 100, 2)
        })

        result_df["Investment Amount (₹)"] = (
            result_df["Allocation %"] / 100
        ) * investment

        st.dataframe(result_df)
        st.subheader(" Sector Concentration Risk")

        sector_map = {
            "RELIANCE": "Energy",
            "TCS": "IT",
            "INFY": "IT",
            "HDFCBANK": "Banking",
            "SBIN": "Banking",
            "ICICIBANK": "Banking",
            "WIPRO": "IT",
            "MARUTI": "Auto",
            "SUNPHARMA": "Pharma",
            "ITC": "FMCG"
        }

        result_df["Sector"] = result_df["Stock"].map(sector_map).fillna("Unknown")

        sector_df = (
            result_df.groupby("Sector")["Allocation %"]
            .sum()
            .reset_index()
        )

        st.dataframe(sector_df)

        fig_sector = px.pie(
            sector_df,
            values="Allocation %",
            names="Sector",
            title="Sector Exposure"
        )

        st.plotly_chart(fig_sector, use_container_width="stretch")

        max_sector = sector_df.loc[sector_df["Allocation %"].idxmax()]

        if max_sector["Allocation %"] > 50:
            st.error(f"⚠ Overexposure detected in {max_sector['Sector']} sector ({max_sector['Allocation %']:.1f}%)")
        elif max_sector["Allocation %"] > 35:
            st.warning(f"⚠ Moderate concentration in {max_sector['Sector']} sector ({max_sector['Allocation %']:.1f}%)")
        else:
            st.success("✅ Sector diversification looks healthy")
        fig_pie = px.pie(
            result_df,
            names="Stock",
            values="Allocation %",
            title="Portfolio Allocation"
        )

        st.plotly_chart(fig_pie, use_container_width="stretch")

        st.subheader("📊 Correlation Heatmap")

        try:
            import matplotlib.pyplot as plt 
            import seaborn as sns
            corr_matrix = returns.corr()

            fig, ax = plt.subplots(figsize=(8,6))

            sns.heatmap(
                corr_matrix,
                annot=True,
                cmap="coolwarm",
                center=0,
                ax=ax
            )

            st.pyplot(fig)

        except Exception as e:
            st.warning("Correlation Heatmap unavailable.")

        st.subheader("🎯 Diversification Score")

        if corr_matrix is not None and not corr_matrix.empty:
            avg_corr = corr_matrix.abs().mean().mean()
            div_score = max(0, min(100, int((1 - avg_corr) * 100)))
            st.metric("Diversification Score", f"{div_score}/100")
        else:
            div_score = None
            st.info("Diversification score unavailable because correlation data could not be calculated.")

        div_score = int((1 - avg_corr) * 100)

        div_score = max(0, min(100, div_score))

        st.metric("Diversification Score", f"{div_score}/100")

        if div_score >= 80:
            st.success("✅ Excellent Diversification")
        elif div_score >= 60:
            st.info("🟢 Good Diversification")
        elif div_score >= 40:
            st.warning("⚠ Moderate Diversification")
        else:
            st.error("🚨 Poor Diversification - Highly Correlated Portfolio")

        csv = result_df.to_csv(index=False)

        st.download_button(
            label="📥 Download Portfolio CSV",
            data=csv,
            file_name="bharatfin_portfolio.csv",
            mime="text/csv"
        )

        st.subheader("📉 CVaR Risk Analysis")

        portfolio_returns = returns.mean(axis=1)

        var95 = np.percentile(
            portfolio_returns,
            5
        )

        cvar95 = portfolio_returns[
            portfolio_returns <= var95
        ].mean()

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "VaR 95%",
                f"{var95:.2%}"
            )

        with col2:
            st.metric(
                "CVaR 95%",
                f"{cvar95:.2%}"
            )

        if cvar95 < -0.03:
            st.error(
                "🚨 Crash scenario risk is HIGH"
            )
        else:
            st.success(
                "✅ Crash scenario risk is acceptable"
            )

        st.plotly_chart(fig_pie, use_container_width="stretch", key="portfolio_allocation_pie_1")

        st.subheader("📉 Drawdown Risk Monitor")

        portfolio_returns = returns.mean(axis=1)

        cumulative = (
            1 + portfolio_returns
        ).cumprod()

        rolling_max = cumulative.cummax()

        drawdown = (
            cumulative - rolling_max
        ) / rolling_max

        max_drawdown = drawdown.min()

        st.metric(
            "Max Drawdown",
            f"{max_drawdown:.2%}"
        )

        fig_dd = px.line(
            drawdown,
            title="Portfolio Drawdown"
        )

        st.plotly_chart(
            fig_dd,
            use_container_width="stretch"
        )

        if max_drawdown < -0.20:
            st.error(
                "🚨 Severe drawdown risk detected"
            )
        elif max_drawdown < -0.10:
            st.warning(
                "⚠ Moderate drawdown risk"
            )
        else:
            st.success(
                "✅ Drawdown risk under control"
            )

        exp_return = np.sum(
            mean_returns * best_weights
        ) * 100

        exp_risk = np.sqrt(
            np.dot(best_weights.T,
                np.dot(cov_matrix,
                        best_weights))
        ) * 100

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Expected Return",
            f"{exp_return:.2f}%"
        )

        c2.metric(
            "Portfolio Risk",
            f"{exp_risk:.2f}%"
        )

        c3.metric(
            "Sharpe Ratio",
            f"{best_sharpe:.2f}"
        )

        st.subheader(" Stress Testing Engine")

        stress_results = {
            "NIFTY Crash (-10%)": -10,
            "Banking Crash (-15%)": -15,
            "IT Crash (-20%)": -20,
            "Market Crash (-30%)": -30
        }

        for scenario, shock in stress_results.items():

            portfolio_loss = (
                result_df["Allocation %"].sum()
                * abs(shock)
                / 100
            )

            st.write(
                f"{scenario} → Portfolio Loss: -{portfolio_loss:.2f}%"
            )

        if portfolio_loss > 20:
            st.error(
                "🚨 High Stress Risk"
            )
        elif portfolio_loss > 10:
            st.warning(
                "⚠ Moderate Stress Risk"
            )
        else:
            st.success(
                "✅ Stress Test Passed"
            )

        st.success(
            " Maximum Sharpe Ratio Portfolio Found"
        )

        st.subheader(" AI Risk Diagnosis")

        issues = []

        if best_sharpe < 0:
            issues.append(
                "❌ Negative Sharpe Ratio - Risk ke hisab se return weak hai"
            )

        if max_drawdown < -0.20:
            issues.append(
                "❌ High Drawdown Risk (>20%)"
            )

        for _, row in sector_df.iterrows():
            if row["Allocation %"] > 50:
                issues.append(
                    f"❌ Overexposed to {row['Sector']} sector ({row['Allocation %']:.1f}%)"
                )

        if len(issues) == 0:
            st.success(
                "✅ Portfolio looks healthy"
            )
        else:
            for item in issues:
                st.warning(item)

                st.subheader("💡 AI Recommendations")

        if best_sharpe < 0:
            st.info(
                "Increase diversification and reduce weak-performing assets."
            )

        if max_drawdown < -0.20:
            st.info(
                "Add defensive sectors like FMCG and Pharma."
            )

        for _, row in sector_df.iterrows():
            if row["Allocation %"] > 50:
                st.info(
                    f"Reduce exposure to {row['Sector']} sector."
                )

        st.subheader(" Portfolio Health Score")

        st.markdown("##  AI Rebalancing Suggestions")

        top_stock = result_df.loc[
            result_df["Allocation %"].idxmax(),
            "Stock"
        ]

        top_alloc = result_df["Allocation %"].max()

        suggestions = []

        if top_alloc > 50:
            suggestions.append(
                f"⚠ Reduce {top_stock} allocation ({top_alloc:.2f}%)"
            )

        if portfolio_risk > 0.20:
            suggestions.append(
                "⚠ Portfolio risk is high. Add defensive stocks."
            )

        sharpe_ratio = best_sharpe
        if sharpe_ratio < 0.5:
            suggestions.append(
                "📈 Consider adding ITC, HINDUNILVR, ICICIBANK for diversification."
            )

        expected_return = best_return
        if expected_return > best_risk:
            suggestions.append(
                "✅ Risk-reward profile looks healthy."
            )


        score = 100

        if best_sharpe < 0:
            score -= 25

        if max_drawdown < -0.20:
            score -= 25

        if max_sector["Allocation %"] > 50:
            score -= 20

        if exp_return < 0:
            score -= 15

        score = max(0, min(100, score))

        if score >= 80:
            st.success("✅ Portfolio is already well balanced.")
        elif score >= 60:
            st.info("🟡 Portfolio needs minor optimization.")
        elif score >= 40:
            st.warning("⚠ Portfolio needs rebalancing.")
        else:
            st.error("🚨 Immediate rebalancing required.")

        if score >= 80:
            st.success("🚀 Excellent Portfolio")
        elif score >= 60:
            st.info("🟡 Good Portfolio")
        elif score >= 40:
            st.warning("⚠️ Average Portfolio")
        else:
            st.error("❌ Weak Portfolio")


        st.subheader(" AI Portfolio Advisor")

        if best_sharpe > 1:
            st.success("Excellent risk-adjusted portfolio.")
        elif best_sharpe > 0.5:
            largest_stock = result_df.loc[
                result_df["Allocation %"].idxmax()
            ]

            st.info(
                f"""
            📊 Highest Allocation: {largest_stock['Stock']} ({largest_stock['Allocation %']:.2f}%)

            📈 Expected Return: {exp_return:.2f}%

            ⚠️ Portfolio Risk: {exp_risk:.2f}%

            🎯 Sharpe Ratio: {best_sharpe:.2f}
            """
            )
        else:
            st.warning("Portfolio risk jyada hai compared to expected return.")

            st.subheader(" Monte Carlo Simulation")

        simulations = 1000
        days = 252

        portfolio_returns = returns.mean(axis=1)

        sim_results = []

        for _ in range(simulations):
            simulated = np.random.choice(
                portfolio_returns,
                size=days,
                replace=True
            )
            sim_results.append((1 + simulated).prod())

        fig_mc = px.histogram(
            x=sim_results,
            nbins=40,
            title="Monte Carlo Portfolio Outcomes"
        )

        st.plotly_chart(
            fig_mc,
            use_container_width="stretch",
            key="monte_carlo_sim"
        )

        st.metric(
            "Expected Portfolio Growth",
            f"{(np.mean(sim_results)-1)*100:.2f}%"
        )

        st.subheader("📌 Executive Risk Dashboard")

        risk_flags = 0

        if best_sharpe < 0:
            risk_flags += 1

        if max_drawdown < -0.20:
            risk_flags += 1

        if max_sector["Allocation %"] > 50:
            risk_flags += 1

        if score < 40:
            risk_flags += 1

        if risk_flags >= 3:
            final_risk = "HIGH RISK 🔴"
            grade = "D"
        elif risk_flags == 2:
            final_risk = "MEDIUM RISK 🟡"
            grade = "C"
        elif risk_flags == 1:
            final_risk = "LOW-MEDIUM RISK 🟠"
            grade = "B"
        else:
            final_risk = "LOW RISK 🟢"
            grade = "A"

        c1, c2, c3 = st.columns(3)

        c1.metric("Final Risk Level", final_risk)
        c2.metric("Portfolio Grade", grade)
        c3.metric("Risk Flags", risk_flags)

        if grade in ["D", "C"]:
            st.error("Portfolio needs active risk management before investing more.")
        else:
            st.success("Portfolio risk profile looks acceptable.")

        st.subheader("📈 Buy / Sell Signal Engine")
        for stock in result_df["Stock"]:

            hist = yf.Ticker(f"{stock}.NS").history(period="3mo")["Close"]
            delta = hist.diff()
            gain = delta.where(delta > 0, 0).rolling(14).mean()
            loss = -delta.where(delta < 0, 0).rolling(14).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs)).iloc[-1]

            if rsi < 30:
                st.success(f"🟢 {stock}: BUY Signal (RSI={rsi:.1f})")

            elif rsi > 70:
                st.error(f"🔴 {stock}: SELL Signal (RSI={rsi:.1f})")

            else:
                st.info(f"🟡 {stock}: HOLD Signal (RSI={rsi:.1f})")

        st.subheader(" Stock Ranking Engine")

        ranking_df = result_df.copy()

        ranking_df["Rank"] = ranking_df["Allocation %"].rank(
            ascending=False
        )

        ranking_df = ranking_df.sort_values(
            "Rank"
        )

        st.dataframe(
            ranking_df[
                ["Stock", "Allocation %", "Rank"]
            ],
            use_container_width="stretch"
        )

                # ─────────────────────────────────────────
# PORTFOLIO BETA
# ─────────────────────────────────────────

        st.subheader(" Portfolio Beta (vs NIFTY)")

        pi2_betas = {}

        for pi2_stock in result_df["Stock"]:
            try:
                pi2_info = yf.Ticker(f"{pi2_stock}.NS").info
                pi2_b = pi2_info.get("beta")
                if pi2_b is not None:
                    pi2_betas[pi2_stock] = pi2_b
            except Exception:
                continue

        if pi2_betas:

            pi2_weighted_beta = 0
            pi2_weight_sum_used = 0

            for _, pi2_row in result_df.iterrows():
                if pi2_row["Stock"] in pi2_betas:
                    pi2_weighted_beta += pi2_betas[pi2_row["Stock"]] * (pi2_row["Allocation %"] / 100)
                    pi2_weight_sum_used += pi2_row["Allocation %"] / 100

            if pi2_weight_sum_used > 0:

                pi2_portfolio_beta = pi2_weighted_beta / pi2_weight_sum_used

                st.metric("Portfolio Beta", f"{pi2_portfolio_beta:.2f}")

                if pi2_portfolio_beta > 1.2:
                    st.warning("⚠️ Portfolio market se zyada volatile hai (high beta) — bear market me zyada girega.")
                elif pi2_portfolio_beta < 0.8:
                    st.success("✅ Portfolio defensive hai (low beta) — market crash me relatively protected.")
                else:
                    st.info("🟡 Portfolio roughly market ke saath move karta hai.")

                if pi2_weight_sum_used < 0.9:
                    st.caption(
                        f"⚠️ Sirf {pi2_weight_sum_used*100:.0f}% allocation ke stocks ka beta data mila — "
                        "baaki stocks ke liye yfinance beta provide nahi karta."
                    )
            else:
                st.info("Portfolio beta calculate nahi ho saka — beta data available nahi hai.")
        else:
            st.info("Kisi bhi stock ka beta data yfinance se nahi mila.")

        # ─────────────────────────────────────────
# REBALANCING ANALYSIS
# ─────────────────────────────────────────

        st.subheader("⚖️ Rebalancing Analysis")

        st.caption(
            "Assumption: abhi naive equal-weight portfolio hold kar rahe ho. Ye table batata hai optimal "
            "(max-Sharpe) allocation tak pahunchne ke liye kya badlav chahiye. Agar actual holdings equal-weight "
            "se alag hain, is table ko directly follow mat karo — ye sirf ek reference point hai."
        )

        pi2_equal_weight_pct = 100 / len(result_df)

        pi2_rebalance_df = result_df[["Stock", "Allocation %"]].copy()
        pi2_rebalance_df.columns = ["Stock", "Optimal %"]
        pi2_rebalance_df["Current % (equal-weight assumption)"] = round(pi2_equal_weight_pct, 2)
        pi2_rebalance_df["Change Needed (pp)"] = (
            pi2_rebalance_df["Optimal %"] - pi2_rebalance_df["Current % (equal-weight assumption)"]
        ).round(2)
        pi2_rebalance_df["Action"] = pi2_rebalance_df["Change Needed (pp)"].apply(
            lambda x: "🟢 Increase" if x > 1 else ("🔴 Reduce" if x < -1 else "🟡 Hold")
        )
        pi2_rebalance_df["Amount to Shift (₹)"] = (
            (pi2_rebalance_df["Change Needed (pp)"] / 100) * investment
        ).round(0)

        st.dataframe(
            pi2_rebalance_df,
            use_container_width="stretch",
            hide_index=True
        )

        # ─────────────────────────────────────────
# SCENARIO & STRESS TESTING (roadmap-specific scenarios)
# ─────────────────────────────────────────

        st.subheader("🧨 Scenario & Stress Testing")

        st.caption(
            "Sector-sensitivity assumptions ke basis pe approximate impact hai — historical regression se "
            "calibrate nahi hui, directional estimate hai, exact prediction nahi."
        )

        pi2_sensitivity = {
            "Energy":  {"Crude +20%": -0.12, "Interest Rate +1%": -0.03, "USD/INR +5%": 0.02, "Market -10%": -0.10},
            "Banking": {"Crude +20%": -0.02, "Interest Rate +1%": -0.08, "USD/INR +5%": -0.01, "Market -10%": -0.12},
            "IT":      {"Crude +20%": -0.01, "Interest Rate +1%": -0.03, "USD/INR +5%": 0.06, "Market -10%": -0.08},
            "Auto":    {"Crude +20%": -0.08, "Interest Rate +1%": -0.06, "USD/INR +5%": -0.02, "Market -10%": -0.11},
            "Pharma":  {"Crude +20%": -0.01, "Interest Rate +1%": -0.02, "USD/INR +5%": 0.04, "Market -10%": -0.06},
            "FMCG":    {"Crude +20%": -0.03, "Interest Rate +1%": -0.02, "USD/INR +5%": -0.01, "Market -10%": -0.07},
            "Unknown": {"Crude +20%": -0.05, "Interest Rate +1%": -0.05, "USD/INR +5%": -0.01, "Market -10%": -0.10},
        }

        pi2_scenarios = ["Crude +20%", "Interest Rate +1%", "USD/INR +5%", "Market -10%"]

        pi2_scenario_results = []

        for pi2_scn in pi2_scenarios:

            pi2_scn_impact = 0

            for _, pi2_srow in sector_df.iterrows():
                pi2_sector = pi2_srow["Sector"]
                pi2_alloc_frac = pi2_srow["Allocation %"] / 100
                pi2_sens = pi2_sensitivity.get(pi2_sector, pi2_sensitivity["Unknown"]).get(pi2_scn, 0)
                pi2_scn_impact += pi2_alloc_frac * pi2_sens

            pi2_scenario_results.append({
                "Scenario": pi2_scn,
                "Est. Portfolio Impact": f"{pi2_scn_impact*100:+.2f}%",
                "Est. ₹ Impact": f"₹{pi2_scn_impact * investment:+,.0f}"
            })

        st.dataframe(
            pd.DataFrame(pi2_scenario_results),
            use_container_width="stretch",
            hide_index=True
        )

        with st.expander("📋 Assumptions used (sector sensitivity, approximate)"):
            st.dataframe(
                pd.DataFrame(pi2_sensitivity).T,
                use_container_width="stretch"
            )
            st.caption(
                "Energy=Crude ke saath sabse sensitive, Banking=Interest Rate ke saath, IT=USD/INR ke saath "
                "(INR depreciation IT exporters ke liye positive hota hai, isliye wahan sign positive hai)."
            )

        pi2_worst_pct = min(
            pi2_scenario_results,
            key=lambda r: float(r["Est. Portfolio Impact"].strip("%"))
        )

        st.warning(
            f"🔴 Sabse bada risk: **{pi2_worst_pct['Scenario']}** scenario me portfolio ka estimated impact "
            f"{pi2_worst_pct['Est. Portfolio Impact']} hai."
        )

        # ─────────────────────────────────────────
# INSTITUTIONAL / SMART MONEY LAYER
# ─────────────────────────────────────────

        st.subheader("🏦 Institutional / Smart Money Layer")

        st.caption(
            "yfinance se sirf institutional/insider holding % milte hain (jab available ho, Indian stocks ke liye "
            "aksar sparse hota hai). FII/DII daily flows, Bulk/Block Deals, Delivery %, Open Interest aur Futures "
            "positioning NSE ke internal/paid data se aate hain — free API me ye nahi milte, isliye yahan shamil nahi kiye."
        )

        pi2_inst_rows = []

        for pi2_stock in result_df["Stock"]:
            try:
                pi2_tkr = yf.Ticker(f"{pi2_stock}.NS")
                pi2_major = pi2_tkr.major_holders

                pi2_inst_pct = None
                pi2_insider_pct = None

                if pi2_major is not None and not pi2_major.empty:
                    for _, pi2_mrow in pi2_major.iterrows():
                        pi2_label = str(pi2_mrow.iloc[-1]).lower() if len(pi2_mrow) >= 2 else ""
                        pi2_val = pi2_mrow.iloc[0]
                        if "institutions" in pi2_label and "insider" not in pi2_label:
                            pi2_inst_pct = pi2_val
                        elif "insider" in pi2_label:
                            pi2_insider_pct = pi2_val

                pi2_inst_rows.append({
                    "Stock": pi2_stock,
                    "Institutional Holding": pi2_inst_pct if pi2_inst_pct is not None else "N/A",
                    "Insider Holding": pi2_insider_pct if pi2_insider_pct is not None else "N/A",
                })

            except Exception:
                pi2_inst_rows.append({"Stock": pi2_stock, "Institutional Holding": "N/A", "Insider Holding": "N/A"})

        if any(r["Institutional Holding"] != "N/A" for r in pi2_inst_rows):
            st.dataframe(pd.DataFrame(pi2_inst_rows), use_container_width="stretch", hide_index=True)
        else:
            st.info("Institutional holding data in stocks ke liye yfinance se available nahi hai.")

        with st.expander("📝 Manual: Promoter Holding Change (quarterly, NSE/BSE shareholding pattern se)"):

            st.caption(
                "Session-only hain — latest quarterly shareholding pattern NSE/BSE filing se check karke daalo."
            )

            pi2_promoter_rows = []

            for pi2_stock in result_df["Stock"]:
                pi2_pchange = st.number_input(
                    f"{pi2_stock} — Promoter Holding Change (QoQ, %)",
                    min_value=-20.0, max_value=20.0, value=0.0, step=0.1,
                    key=f"pi2_promoter_{pi2_stock}"
                )
                pi2_promoter_rows.append({"Stock": pi2_stock, "Promoter Change (QoQ %)": pi2_pchange})

            pi2_promoter_df = pd.DataFrame(pi2_promoter_rows)
            st.dataframe(pi2_promoter_df, use_container_width="stretch", hide_index=True)

            pi2_declining = pi2_promoter_df[pi2_promoter_df["Promoter Change (QoQ %)"] < -1]

            if not pi2_declining.empty:
                st.warning(
                    "⚠️ In stocks me promoter holding decline hui hai (manual input ke hisab se): "
                    + ", ".join(pi2_declining["Stock"].tolist())
                )
