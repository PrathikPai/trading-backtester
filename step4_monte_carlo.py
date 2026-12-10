import pandas as pd
import numpy as np

# Load backtest returns from Step 3
df = pd.read_csv("spy_backtest.csv", index_col="Date", parse_dates=True)
returns = df["strategy_return"].dropna().values
bh_returns = df["market_return"].dropna().values

np.random.seed(42)
n_days = len(returns)
n_sims = 5000
block_size = 20  # ~1 trading month per block to preserve volatility clustering
initial_capital = 10000

def run_block_bootstrap(ret_array, n_sims, block_size, start_cap):
    n = len(ret_array)
    n_blocks = int(np.ceil(n / block_size))
    
    # Random starting indices for each block across all simulations
    start_indices = np.random.randint(0, n, size=(n_sims, n_blocks))
    offsets = np.arange(block_size)
    
    # Wrap around indices modulo n (circular block bootstrap)
    block_indices = (start_indices[:, :, None] + offsets[None, None, :]) % n
    sim_returns = block_indices.reshape(n_sims, -1)[:, :n]
    sampled_rets = ret_array[sim_returns]
    
    # Compound equity paths
    equity_paths = start_cap * np.cumprod(1 + sampled_rets, axis=1)
    
    # Path-by-path max drawdowns
    running_peaks = np.maximum.accumulate(equity_paths, axis=1)
    drawdowns = (equity_paths - running_peaks) / running_peaks
    max_dds = drawdowns.min(axis=1)
    
    return equity_paths, max_dds

strat_paths, strat_mdds = run_block_bootstrap(returns, n_sims, block_size, initial_capital)
bh_paths, bh_mdds = run_block_bootstrap(bh_returns, n_sims, block_size, initial_capital)

# Save percentile fan-chart bands for Streamlit (Step 5)
fan_df = pd.DataFrame({
    "Day": np.arange(n_days),
    "Strat_P05": np.percentile(strat_paths, 5, axis=0),
    "Strat_P25": np.percentile(strat_paths, 25, axis=0),
    "Strat_P50": np.percentile(strat_paths, 50, axis=0),
    "Strat_P75": np.percentile(strat_paths, 75, axis=0),
    "Strat_P95": np.percentile(strat_paths, 95, axis=0),
    "BH_P50": np.percentile(bh_paths, 50, axis=0),
})
fan_df.to_csv("spy_mc_bands.csv", index=False)

# Compute 95% Value at Risk (VaR 95%) & Conditional VaR (CVaR 95%)
strat_final = strat_paths[:, -1]
bh_final = bh_paths[:, -1]

strat_var95 = np.percentile(strat_final, 5)
strat_cvar95 = strat_final[strat_final <= strat_var95].mean()

bh_var95 = np.percentile(bh_final, 5)
bh_cvar95 = bh_final[bh_final <= bh_var95].mean()

print(f"\n=== SIMULATED MARKET STRESS TEST ({n_sims:,} Alternate 21-Year Timelines, $10,000 Start) ===")
print("1. TYPICAL OUTCOME (Median / 50th Percentile across 5,000 timelines)")
print(f"   50/200 SMA Strategy : ${np.median(strat_final):,.2f}")
print(f"   Buy & Hold (SPY)    : ${np.median(bh_final):,.2f}")
print("-" * 74)
print("2. UNLUCKY TIMELINES (Worst 5% = 250 worst timelines out of 5,000)")
print(f"   50/200 SMA Strategy : Under ${strat_var95:,.2f} (VaR 95%) | Avg of worst 250: ${strat_cvar95:,.2f} (CVaR 95%)")
print(f"   Buy & Hold (SPY)    : Under ${bh_var95:,.2f} (VaR 95%) | Avg of worst 250: ${bh_cvar95:,.2f} (CVaR 95%)")
print("-" * 74)
print("3. WORST PEAK-TO-VALLEY DROP (Maximum Drawdown during each 21-year timeline)")
print(f"   50/200 SMA Strategy : {np.median(strat_mdds):.1%} typical drop | {np.percentile(strat_mdds, 5):.1%} in worst 5% of timelines")
print(f"   Buy & Hold (SPY)    : {np.median(bh_mdds):.1%} typical drop | {np.percentile(bh_mdds, 5):.1%} in worst 5% of timelines")