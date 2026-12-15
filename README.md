# AutoPulse

AutoPulse is an independent Streamlit app for researching NSE cash-equity intraday strategies with Upstox historical candles. It does not import, modify, or connect to the Confluence Paper Trader app. It creates no paper positions and sends no broker orders.

## Start the app

1. Install Python 3.10 or newer.
2. In this folder, create an environment with `python -m venv .venv` and install dependencies with `python -m pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and set `UPSTOX_ACCESS_TOKEN` to your Upstox API access token.
4. Run `streamlit run app.py` (or launch `run_app.bat` on Windows after activating `.venv`).

The app's 1-minute history is stored in its own `data/market_history.sqlite` file. Upstox provides minute history from January 2022 and limits each 1–15 minute historical request to one month; the downloader breaks longer periods into monthly requests. See the [Upstox Historical Candle V3 documentation](https://upstox.com/developer/api-documentation/v3/get-historical-candle-data/).

## Research behavior

- Choose one NSE stock or the complete NSE cash-equity universe.
- Aggregate cached 1-minute candles to 5-minute or 15-minute bars.
- Compare VWAP, ORB, SMC structure-break proxy, EMA 9/20, CPR/Camarilla, and Volume Breakout.
- Signals use completed candles, next-bar-open entries, risk-based size, stop/target exits, and a chronological 70/30 in-sample/out-of-sample split.
- Estimate Upstox basic-plan charges and 5 bps of slippage per side; results can also be viewed before costs.
- Review win rate, profit factor, expectancy, drawdown, average R, Sharpe ratio, equity curves, diagnostics, and CSV exports.

SMC is currently a close-confirmed 20-bar swing break with a directional candle body. It does not model order blocks or liquidity sweeps. Results are research estimates, not a pooled portfolio simulation or a promise of future performance.
