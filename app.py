import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Forex Backtester", page_icon="📈")
st.title("📈 Forex Backtester")
st.caption("Moving-average crossover. For learning only, not financial advice.")

PAIRS = ["EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "USDCAD=X", "GC=F"]
pair = st.selectbox("Pair (GC=F is gold)", PAIRS)
years = st.selectbox("History", ["2y", "5y", "10y"], index=1)
fast = st.number_input("Fast average", 2, 200, 20)
slow = st.number_input("Slow average", 3, 400, 50)
cost = st.number_input("Cost per trade (0.0001 = 1 pip)", 0.0, 0.01, 0.0001, format="%.5f")
money = st.number_input("Start money", 100, 10_000_000, 10_000)


@st.cache_data(ttl=3600)
def load(pair, years):
    df = yf.download(pair, period=years, interval="1d", auto_adjust=True, progress=False)
    if hasattr(df.columns, "levels"):
        df.columns = df.columns.get_level_values(0)
    return df.rename(columns={"Close": "close"})[["close"]].dropna()


def backtest(df):
    df = df.copy()
    df["fast"] = df["close"].rolling(int(fast)).mean()
    df["slow"] = df["close"].rolling(int(slow)).mean()
    df["signal"] = np.where(df["fast"] > df["slow"], 1, -1)
    df.loc[df["slow"].isna(), "signal"] = 0
    df["position"] = df["signal"].shift(1).fillna(0)
    df["mret"] = df["close"].pct_change().fillna(0)
    df["sret"] = df["position"] * df["mret"] - df["position"].diff().abs().fillna(0) * cost
    df["Strategy"] = money * (1 + df["sret"]).cumprod()
    df["Buy & hold"] = money * (1 + df["mret"]).cumprod()
    return df


if st.button("Run backtest", type="primary"):
    if fast >= slow:
        st.error("Fast must be smaller than slow.")
    else:
        df = backtest(load(pair, years))
        final = df["Strategy"].iloc[-1]
        bh = df["Buy & hold"].iloc[-1]
        dd = (df["Strategy"] / df["Strategy"].cummax() - 1).min() * 100
        tid = (df["position"] != df["position"].shift()).cumsum()
        trades = df[df["position"] != 0].groupby(tid)["sret"].apply(lambda r: (1 + r).prod() - 1)
        win = (trades > 0).mean() * 100 if len(trades) else 0

        c1, c2 = st.columns(2)
        c1.metric("Strategy return", f"{(final / money - 1) * 100:.1f}%")
        c2.metric("Buy & hold", f"{(bh / money - 1) * 100:.1f}%")
        c3, c4, c5 = st.columns(3)
        c3.metric("Max drawdown", f"{dd:.1f}%")
        c4.metric("Trades", len(trades))
        c5.metric("Win rate", f"{win:.0f}%")
        if len(trades) < 30:
            st.warning("Under 30 trades: the result may be luck.")
        st.line_chart(df[["Strategy", "Buy & hold"]])
        st.caption("Past results do not predict future results.")
