# SPY Trading Strategy Backtester & Risk Simulator

A modular, first-principles quantitative backtesting and Monte Carlo simulation pipeline built from scratch in Python (`pandas`, `numpy`, `yfinance`, `streamlit`)—without black-box backtesting libraries.

## What It Tests
Does buying and selling the S&P 500 (`SPY`) using a 50-day vs. 200-day moving average trend rule beat simply holding it over 21 years (2005–2026), once you enforce realistic next-day execution (`shift(1)`) and 0.05% trading friction per trade?

## Verified Results ($10,000 Starting Investment | Pre-Tax)

| Metric | 50/200 SMA Strategy | Buy & Hold (SPY) | Plain-English Takeaway |
| :--- | :---: | :---: | :--- |
| **Historical Ending Cash (2005–2026)** | $58,542.61 | **$85,266.14** | Buy & Hold wins on long-term compounding |
| **Historical Worst Peak-to-Valley Drop** | **-33.7%** | -55.2% | **21.5 percentage points** shallower crash |
| **Smoothness Score (Annualized Sharpe)** | **0.66** | 0.61 | Calmer ride per unit of volatility |
| **5,000-Timeline Typical Ending Cash** | $60,333.73 | **$84,796.71** | Confirms 2005–2026 was near a typical path |
| **Worst 250 Timelines Avg (CVaR 95%)** | **$18,092.27** | $16,963.85 | Outperforms in the unluckiest 5% of timelines |
| **Worst 5% Timeline Peak-to-Valley Drop** | **-47.8%** | -58.5% | **10.7 percentage points** smaller tail drop |

## Key Engineering Details
* **Zero Look-Ahead Bias (`shift(1)`):** Trading signals generated at 4:00 PM market close only take effect on the following trading day.
* **Realistic Execution Friction:** Deducts 0.05% (5 basis points) per buy or sell execution to account for bid-ask spread and slippage.
* **Block-Bootstrap Stress Test:** Resamples contiguous 20-trading-day (~1-month) chunks of real historical returns across 5,000 synthetic timelines so multi-week crash regimes and volatility clustering stay intact.

## Project Files
1. `step1_data.py` — Downloads split- and dividend-adjusted daily `SPY` data (5,507 trading days) and saves `spy_daily.csv`.
2. `step2_signal.py` — Computes 50/200-day moving averages and shifts signals by 1 day (`shift(1)`) to prevent future-data leakage.
3. `step3_backtest.py` — Simulates compounded returns net of 0.05% per-trade friction and calculates worst drawdown and Sharpe ratio.
4. `step4_monte_carlo.py` — Runs a vectorized 5,000-path circular block bootstrap (20-day blocks) to measure worst-case drawdowns and tail outcomes.
5. `app.py` — Interactive Streamlit dashboard for testing custom moving-average windows, trade fees, and Monte Carlo probability cones.

## Run Locally
```bash
pip install -r requirements.txt
python step1_data.py
python step2_signal.py
python step3_backtest.py
python step4_monte_carlo.py
streamlit run app.py