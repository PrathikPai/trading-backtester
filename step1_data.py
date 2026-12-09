import yfinance as yf
import pandas as pd

# Download daily historical data for SPY from 2005 to today
df = yf.download("SPY", start="2005-01-01", auto_adjust=True)

# Flatten multi-level columns if yfinance returns them
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

# Keep only the columns we need for realistic simulation
df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()

# Save locally to CSV
df.to_csv("spy_daily.csv")
print(f"Saved {len(df)} trading days from {df.index[0].date()} to {df.index[-1].date()}")
print(df.head())