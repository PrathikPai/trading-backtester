import pandas as pd

# 1. Load the clean CSV we saved in Step 1
df = pd.read_csv("spy_daily.csv", index_col="Date", parse_dates=True)

# 2. Compute 50-day and 200-day Simple Moving Averages on Close
df["SMA_50"] = df["Close"].rolling(window=50).mean()
df["SMA_200"] = df["Close"].rolling(window=200).mean()

# 3. Generate raw signal at market close (1 = Uptrend, 0 = Cash)
df["raw_signal"] = (df["SMA_50"] > df["SMA_200"]).astype(int)

# 4. Shift by 1 day so today's close signal governs tomorrow's position (prevents look-ahead bias)
df["position"] = df["raw_signal"].shift(1).fillna(0).astype(int)

# 5. Detect exact trade days (1 = Buy, -1 = Sell, 0 = No trade)
df["trade"] = df["position"].diff().fillna(0).astype(int)

# Save updated dataset and inspect
df.to_csv("spy_signals.csv")

print(f"Total days in market: {df['position'].sum()} / {len(df)} ({df['position'].mean():.1%})")
print(f"Total round-trip trades triggered: {(df['trade'] == 1).sum()}")
print("\nSample around a crossover:")
print(df[df["trade"] != 0][["Close", "SMA_50", "SMA_200", "position", "trade"]].head(8))