import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import joblib

st.set_page_config(
    page_title="AI Stock Portfolio Analyzer",
    layout="wide"
)

st.title("📈 AI-Powered Stock Portfolio Analyzer")

# Load Ranking
ranking = pd.read_csv(
    "models/stock_ranking.csv"
)

# Sidebar
st.sidebar.header("Stock Selection")

selected = st.sidebar.selectbox(
    "Choose Stock",
    ranking["Stock"]
)

# Load Data
df = pd.read_csv(
    f"processed/{selected}.csv"
)

# Load Model
model = joblib.load(
    f"models/{selected}_model.pkl"
)

FEATURES = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "MA10",
    "MA20",
    "MA50",
    "Returns",
    "RSI",
    "MACD",
    "MACD_SIGNAL",
    "BB_HIGH",
    "BB_LOW",
    "Volume_Change"
]

latest = df.tail(1)

probability = model.predict_proba(
    latest[FEATURES]
)[0][1]

# KPI Cards
col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Current Price",
    f"${df['Close'].iloc[-1]:.2f}"
)

col2.metric(
    "RSI",
    f"{df['RSI'].iloc[-1]:.2f}"
)

col3.metric(
    "Bullish Probability",
    f"{probability*100:.1f}%"
)

col4.metric(
    "Volume",
    f"{int(df['Volume'].iloc[-1]):,}"
)

st.divider()
fig = go.Figure(
    data=[
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"]
        )
    ]
)

fig.update_layout(
    title=f"{selected} Candlestick Chart",
    height=600
)

st.plotly_chart(
    fig,
    use_container_width=True
)