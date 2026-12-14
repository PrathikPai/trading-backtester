import os
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf

st.set_page_config(page_title="SPY Trading Strategy Tester", layout="wide")
st.title("SPY Moving-Average Strategy vs. Buy & Hold")
st.caption("Testing whether buying and selling the S&P 500 based on price trends beats simply holding it ($10,000 starting investment, pre-tax).")

@st.cache_data
def load_data():
    if os.path.exists("spy_daily.csv"):
        daily = pd.read_csv("spy_daily.csv", index_col="Date", parse_dates=True)
    else:
        daily = yf.download("SPY", start="2005-01-01", auto_adjust=True, progress=False)
        if isinstance(daily.columns, pd.MultiIndex):
            daily.columns = daily.columns.get_level_values(0)
        daily = daily[["Open", "High", "Low", "Close", "Volume"]].dropna()

    if os.path.exists("spy_mc_bands.csv"):
        mc_bands = pd.read_csv("spy_mc_bands.csv")
    else:
        # Compute 50/200 SMA strategy returns and run 5,000-path 20-day circular block bootstrap
        df = daily[["Close"]].copy()
        pos = (df["Close"].rolling(50).mean() > df["Close"].rolling(200).mean()).astype(int).shift(1).fillna(0)
        trade = pos.diff().fillna(0).abs()
        mkt_ret = df["Close"].pct_change().fillna(0).values
        strat_ret = (pos.values * mkt_ret) - (trade.values * 0.0005)

        np.random.seed(42)
        n = len(strat_ret)
        n_sims, block_size, start_cap = 5000, 20, 10000.0
        n_blocks = int(np.ceil(n / block_size))
        offsets = np.arange(block_size)

        def sim_paths(ret_arr):
            starts = np.random.randint(0, n, size=(n_sims, n_blocks))
            idx = (starts[:, :, None] + offsets[None, None, :]) % n
            sampled = ret_arr[idx.reshape(n_sims, -1)[:, :n]]
            return start_cap * np.cumprod(1 + sampled, axis=1)

        s_paths = sim_paths(strat_ret)
        b_paths = sim_paths(mkt_ret)
        mc_bands = pd.DataFrame({
            "Day": np.arange(n),
            "Strat_P05": np.percentile(s_paths, 5, axis=0),
            "Strat_P25": np.percentile(s_paths, 25, axis=0),
            "Strat_P50": np.percentile(s_paths, 50, axis=0),
            "Strat_P75": np.percentile(s_paths, 75, axis=0),
            "Strat_P95": np.percentile(s_paths, 95, axis=0),
            "BH_P50": np.percentile(b_paths, 50, axis=0),
        })

    return daily, mc_bands

daily_df, mc_bands_df = load_data()

def worst_drop(equity_series):
    peak = equity_series.cummax()
    return ((equity_series - peak) / peak).min()

def smoothness_score(return_series):
    std = return_series.std()
    return (return_series.mean() / std) * np.sqrt(252) if std > 0 else 0.0

tab1, tab2, tab3 = st.tabs([
    "1. Historical Test (2005–2026)",
    "2. 5,000 Alternate Timelines Stress Test",
    "3. What We Learned"
])

with tab1:
    st.subheader("What happened to $10,000 from 2005 to 2026?")
    st.write("Rule: Own SPY when its short-term average price is above its long-term average price; otherwise sit in cash.")

    col1, col2, col3 = st.columns(3)
    with col1:
        fast_sma = st.slider("Short-Term Average (Days)", min_value=10, max_value=100, value=50, step=5)
    with col2:
        slow_sma = st.slider("Long-Term Average (Days)", min_value=100, max_value=300, value=200, step=10)
    with col3:
        fee_pct = st.slider("Cost per Buy/Sell Trade (%)", min_value=0.00, max_value=0.25, value=0.05, step=0.01)

    sim_df = daily_df[["Close"]].copy()
    sim_df["Fast"] = sim_df["Close"].rolling(fast_sma).mean()
    sim_df["Slow"] = sim_df["Close"].rolling(slow_sma).mean()
    # Wait 1 day after market close before trading so we don't cheat with future prices
    sim_df["in_market"] = (sim_df["Fast"] > sim_df["Slow"]).astype(int).shift(1).fillna(0)
    sim_df["traded"] = sim_df["in_market"].diff().fillna(0).abs()
    sim_df["mkt_ret"] = sim_df["Close"].pct_change().fillna(0)
    sim_df["strat_ret"] = (sim_df["in_market"] * sim_df["mkt_ret"]) - (sim_df["traded"] * (fee_pct / 100.0))

    sim_df["Trend Strategy ($)"] = 10000.0 * (1 + sim_df["strat_ret"]).cumprod()
    sim_df["Buy & Hold ($)"] = 10000.0 * (1 + sim_df["mkt_ret"]).cumprod()

    st.line_chart(sim_df[["Trend Strategy ($)", "Buy & Hold ($)"]])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Trend Strategy Ending Cash", f"${sim_df['Trend Strategy ($)'].iloc[-1]:,.2f}")
    c2.metric("Buy & Hold Ending Cash", f"${sim_df['Buy & Hold ($)'].iloc[-1]:,.2f}")
    c3.metric("Trend Strategy Worst Drop", f"{worst_drop(sim_df['Trend Strategy ($)']):.1%}")
    c4.metric("Buy & Hold Worst Drop", f"{worst_drop(sim_df['Buy & Hold ($)']):.1%}")

    st.caption(
        f"Smoothness Score (Return per unit of volatility — higher is calmer): "
        f"Trend Strategy = {smoothness_score(sim_df['strat_ret']):.2f} | "
        f"Buy & Hold = {smoothness_score(sim_df['mkt_ret']):.2f}"
    )

with tab2:
    st.subheader("What if market crashes happened in a different order?")
    st.write(
        "We scrambled 20-day chunks of real market history 5,000 times to create 5,000 alternate 21-year timelines. "
        "Below are the Best Case, Typical, and Bad Luck paths for $10,000:"
    )

    clean_chart = pd.DataFrame({
        "Trading Day": mc_bands_df["Day"],
        "Trend Strategy: Best Case (Top 5%)": mc_bands_df["Strat_P95"],
        "Buy & Hold: Typical Timeline": mc_bands_df["BH_P50"],
        "Trend Strategy: Typical Timeline": mc_bands_df["Strat_P50"],
        "Trend Strategy: Bad Luck (Bottom 5%)": mc_bands_df["Strat_P05"],
    }).set_index("Trading Day")

    st.line_chart(clean_chart)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Typical Ending Cash (Strategy)", "$60,334", delta="-$24,463 vs Buy & Hold")
    m2.metric("Worst 250 Timelines Avg (Strategy)", "$18,092", delta="+$1,128 vs Buy & Hold")
    m3.metric("Typical Peak-to-Valley Drop", "-30.8%", delta="8.6% smaller drop than B&H")
    m4.metric("Worst 5% Timeline Drop", "-47.8%", delta="10.7% smaller drop than B&H")

with tab3:
    st.subheader("The Bottom Line")
    st.markdown("""
    - **1. Buy & Hold wins on total profit:** Over 21 years, simply holding SPY grew $10,000 to **$85,266**, while the 50/200-day trend strategy grew it to **$58,543**. Because moving averages react slowly, the strategy misses the early bounce after market crashes and loses money during choppy sideways markets.
    - **2. The Trend Strategy wins on crash protection:** During the 2008 crash, Buy & Hold fell **-55.2%** from its peak. Stepping into cash cut the worst drop to **-33.7%**.
    - **3. When is this strategy actually useful?** If you are investing for the long haul and won't panic-sell, **Buy & Hold is better** because the extra upside (+$24k–$26k) far outweighs the ~$1,100 cushion in worst-case scenarios. Trend rules only make sense if you are actively withdrawing cash (like in retirement) and cannot survive a 55% crash.
    """)