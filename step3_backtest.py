import pandas as pd
import numpy as np

# 1. Load the signals file from Step 2
df = pd.read_csv("spy_signals.csv", index_col="Date", parse_dates=True)

# 2. Calculate daily percentage returns of SPY
df["market_return"] = df["Close"].pct_change().fillna(0)

# 3. Apply transaction cost / slippage (5 bps = 0.0005 per trade)
cost_per_trade = 0.0005
df["trade_cost"] = df["trade"].abs() * cost_per_trade

# 4. Calculate net daily strategy return
df["strategy_return"] = (df["position"] * df["market_return"]) - df["trade_cost"]

# 5. Build cumulative equity curves starting with $10,000
initial_capital = 10000
df["buy_hold_equity"] = initial_capital * (1 + df["market_return"]).cumprod()
df["strategy_equity"] = initial_capital * (1 + df["strategy_return"]).cumprod()

# 6. Compute Maximum Drawdown (worst peak-to-trough drop)
def max_drawdown(equity_series):
    rolling_peak = equity_series.cummax()
    drawdown = (equity_series - rolling_peak) / rolling_peak
    return drawdown.min()

# 7. Compute Annualized Sharpe Ratio (assuming 252 trading days, 0% risk-free rate)
def annualized_sharpe(return_series):
    return (return_series.mean() / return_series.std()) * np.sqrt(252)

# Save backtest results
df.to_csv("spy_backtest.csv")

# Print performance comparison
print("=== 2005-2026 PERFORMANCE SUMMARY ($10,000 Start) ===")
print(f"Buy & Hold Final Value : ${df['buy_hold_equity'].iloc[-1]:,.2f}")
print(f"Strategy Final Value   : ${df['strategy_equity'].iloc[-1]:,.2f}")
print("-" * 50)
print(f"Buy & Hold Max Drawdown: {max_drawdown(df['buy_hold_equity']):.1%}")
print(f"Strategy Max Drawdown  : {max_drawdown(df['strategy_equity']):.1%}")
print("-" * 50)
print(f"Buy & Hold Sharpe Ratio: {annualized_sharpe(df['market_return']):.2f}")
print(f"Strategy Sharpe Ratio  : {annualized_sharpe(df['strategy_return']):.2f}")