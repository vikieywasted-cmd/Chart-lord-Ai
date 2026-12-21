import hashlib
import hmac
import os
import sqlite3

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
from plotly.subplots import make_subplots

st.set_page_config(page_title="Forex Backtester", page_icon="📈", layout="centered")

GREEN = "#00b050"
UP, DOWN = "#26a69a", "#ef5350"
BG, GRID = "#131722", "#2a2e39"

st.markdown(
    f"""
<style>
.stApp {{ background:#0f1218; }}
.brand {{ font-size:1.6rem; font-weight:800; color:#fff; }}
.brand span {{ color:{GREEN}; }}
div.stButton > button, div.stFormSubmitButton > button {{
    background:{GREEN}; color:#fff; border:0; border-radius:10px;
    font-weight:700; padding:.6rem 1.2rem; width:100%;
}}
div.stButton > button:hover, div.stFormSubmitButton > button:hover {{
    background:#00963f; color:#fff;
}}
[data-testid="stMetric"] {{
    background:#181c26; border:1px solid {GRID}; border-radius:12px; padding:10px 14px;
}}
.card {{ background:#181c26; border:1px solid {GRID}; border-radius:14px; padding:18px; }}
.small {{ color:#8b93a7; font-size:.85rem; }}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- accounts
DB = "users.db"


def db():
    con = sqlite3.connect(DB)
    con.execute(
        "CREATE TABLE IF NOT EXISTS users (email TEXT PRIMARY KEY, salt BLOB, hash BLOB)"
    )
    return con


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)


def create_user(email: str, password: str):
    email = email.strip().lower()
    if "@" not in email or "." not in email:
        return False, "Enter a valid email."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    salt = os.urandom(16)
    try:
        with db() as con:
            con.execute("INSERT INTO users VALUES (?,?,?)", (email, salt, _hash(password, salt)))
        return True, "Account created."
    except sqlite3.IntegrityError:
        return False, "That email is already registered."


def check_user(email: str, password: str) -> bool:
    row = db().execute(
        "SELECT salt, hash FROM users WHERE email=?", (email.strip().lower(),)
    ).fetchone()
    return bool(row) and hmac.compare_digest(row[1], _hash(password, row[0]))


def auth_screen():
    st.markdown('<div class="brand">📈 Forex<span>Backtester</span></div>', unsafe_allow_html=True)
    st.markdown('<p class="small">Log in or create a free account to continue.</p>', unsafe_allow_html=True)
    tab_in, tab_up = st.tabs(["Log in", "Create account"])
    with tab_in:
        with st.form("login"):
            e = st.text_input("Email")
            p = st.text_input("Password", type="password")
            if st.form_submit_button("Log in"):
                if check_user(e, p):
                    st.session_state.user = e.strip().lower()
                    st.rerun()
                else:
                    st.error("Wrong email or password.")
    with tab_up:
        with st.form("signup"):
            e = st.text_input("Email", key="su_e")
            p = st.text_input("Password", type="password", key="su_p")
            p2 = st.text_input("Confirm password", type="password", key="su_p2")
            if st.form_submit_button("Create account"):
                if p != p2:
                    st.error("Passwords don't match.")
                else:
                    ok, msg = create_user(e, p)
                    if ok:
                        st.session_state.user = e.strip().lower()
                        st.rerun()
                    else:
                        st.error(msg)
    st.caption("For learning only, not financial advice.")


if "user" not in st.session_state:
    auth_screen()
    st.stop()

# ---------------------------------------------------------------- app
top_l, top_r = st.columns([3, 1])
top_l.markdown('<div class="brand">📈 Forex<span>Backtester</span></div>', unsafe_allow_html=True)
if top_r.button("Log out"):
    del st.session_state["user"]
    st.rerun()
st.caption(f"Signed in as {st.session_state.user} · Moving-average crossover · Not financial advice.")

PAIRS = {
    "EURUSD=X": "FX:EURUSD",
    "GBPUSD=X": "FX:GBPUSD",
    "USDJPY=X": "FX:USDJPY",
    "AUDUSD=X": "FX:AUDUSD",
    "GC=F": "OANDA:XAUUSD",
}

tab_bt, tab_live = st.tabs(["Backtest", "Live chart"])

with tab_bt:
    pair = st.selectbox("Pair (GC=F is gold)", list(PAIRS))
    hist = st.selectbox("History", ["2y", "5y", "10y"], index=1)
    c1, c2 = st.columns(2)
    fast = c1.number_input("Fast MA", 2, 200, 20)
    slow = c2.number_input("Slow MA", 5, 400, 50)
    cost = st.number_input("Cost per trade (0.0001 = 1 pip)", 0.0, 1.0, 0.0001, format="%.5f", step=0.0001)
    start = st.number_input("Start money", 100, 10_000_000, 10_000, step=1000)
    run = st.button("Run backtest")

    if run:
        if fast >= slow:
            st.error("Fast MA must be smaller than Slow MA.")
            st.stop()
        with st.spinner("Downloading data..."):
            df = yf.download(pair, period=hist, interval="1d", auto_adjust=True, progress=False)
        if df is None or df.empty:
            st.error("No data came back. Try again in a minute.")
            st.stop()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna(subset=["Open", "High", "Low", "Close"])

        df["fast"] = df["Close"].rolling(int(fast)).mean()
        df["slow"] = df["Close"].rolling(int(slow)).mean()
        df["pos"] = np.where(df["fast"] > df["slow"], 1, -1)
        df.loc[df["slow"].isna(), "pos"] = 0
        pos = df["pos"].shift(1).fillna(0)  # trade next bar, no look-ahead
        ret = df["Close"].pct_change().fillna(0)
        trade_cost = (pos.diff().abs().fillna(0) * cost) / df["Close"]
        strat = pos * ret - trade_cost
        df["equity"] = start * (1 + strat).cumprod()
        df["bh"] = start * (1 + ret).cumprod()

        change = df["pos"].diff().fillna(0)
        buys = df[(change > 0) & (df["pos"] == 1)]
        sells = df[(change < 0) & (df["pos"] == -1)]
        n_trades = int((pos.diff().abs().fillna(0) > 0).sum())
        dd = (df["equity"] / df["equity"].cummax() - 1).min()
        final = df["equity"].iloc[-1]

        m1, m2 = st.columns(2)
        m1.metric("Final money", f"{final:,.0f}", f"{(final / start - 1) * 100:.1f}%")
        m2.metric("Buy & hold", f"{df['bh'].iloc[-1]:,.0f}", f"{(df['bh'].iloc[-1] / start - 1) * 100:.1f}%")
        m3, m4 = st.columns(2)
        m3.metric("Trades", n_trades)
        m4.metric("Max drawdown", f"{dd * 100:.1f}%")

        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.03
        )
        fig.add_trace(
            go.Candlestick(
                x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
                increasing_line_color=UP, increasing_fillcolor=UP,
                decreasing_line_color=DOWN, decreasing_fillcolor=DOWN,
                name="Price", showlegend=False,
            ),
            row=1, col=1,
        )
        fig.add_trace(go.Scatter(x=df.index, y=df["fast"], line=dict(color="#f5a623", width=1.5), name=f"MA {fast}"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["slow"], line=dict(color="#2962ff", width=1.5), name=f"MA {slow}"), row=1, col=1)
        fig.add_trace(go.Scatter(x=buys.index, y=buys["Low"] * 0.998, mode="markers",
                                 marker=dict(symbol="triangle-up", size=11, color=UP), name="Buy"), row=1, col=1)
        fig.add_trace(go.Scatter(x=sells.index, y=sells["High"] * 1.002, mode="markers",
                                 marker=dict(symbol="triangle-down", size=11, color=DOWN), name="Sell"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["equity"], line=dict(color=GREEN, width=2),
                                 fill="tozeroy", fillcolor="rgba(0,176,80,0.08)", name="Strategy"), row=2, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["bh"], line=dict(color="#8b93a7", width=1, dash="dot"),
                                 name="Buy & hold"), row=2, col=1)
        fig.update_layout(
            height=620, paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color="#d1d4dc"),
            margin=dict(l=8, r=8, t=10, b=8), hovermode="x unified", dragmode="pan",
            xaxis_rangeslider_visible=False,
            legend=dict(orientation="h", y=1.04, x=0, bgcolor="rgba(0,0,0,0)"),
        )
        fig.update_xaxes(gridcolor=GRID, showspikes=True, spikecolor="#787b86", spikethickness=1)
        fig.update_yaxes(gridcolor=GRID, side="right", showspikes=True, spikecolor="#787b86", spikethickness=1)
        st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displaylogo": False})

with tab_live:
    sym = st.selectbox("Symbol", list(PAIRS), key="live_pair")
    tv = PAIRS[sym]
    components.html(
        f"""
<div class="tradingview-widget-container" style="height:560px;width:100%">
  <div id="tv" style="height:560px;width:100%"></div>
  <script src="https://s3.tradingview.com/tv.js"></script>
  <script>
    new TradingView.widget({{
      "autosize": true, "symbol": "{tv}", "interval": "60", "timezone": "Etc/UTC",
      "theme": "dark", "style": "1", "locale": "en", "backgroundColor": "#131722",
      "hide_side_toolbar": false, "allow_symbol_change": false, "container_id": "tv"
    }});
  </script>
</div>
""",
        height=570,
    )
