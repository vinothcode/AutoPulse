# AutoPulse

AutoPulse is an independent Streamlit app for researching NSE cash-equity intraday strategies with Upstox historical candles. It does not import, modify, or connect to the Confluence Paper Trader app. Its optional background worker records simulated paper positions only; it never sends broker orders.

## Start the app

1. Install Python 3.10 or newer.
2. In this folder, create an environment with `python -m venv .venv` and install dependencies with `python -m pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and set `UPSTOX_ACCESS_TOKEN` to your Upstox API access token.
4. Run `streamlit run app.py` (or launch `run_app.bat` on Windows after activating `.venv`).

The app's 1-minute history is stored in its own `data/market_history.sqlite` file. Upstox provides minute history from January 2022 and limits each 1–15 minute historical request to one month; the downloader breaks longer periods into monthly requests and uses the intraday V3 endpoint for the current session. See the [Historical Candle V3 docs](https://upstox.com/developer/api-documentation/v3/get-historical-candle-data/) and [Intraday Candle V3 docs](https://upstox.com/developer/api-documentation/v3/get-intra-day-candle-data/).

## Background paper trading

1. Run an **All NSE stocks** research scan. Scanning is throttled to stay within Upstox's historical-data rate limits; a broad scan can take a long time, especially across multiple months.
2. AutoPulse saves only stock/strategy pairs with at least 70% held-out win rate, positive net expectancy, and the selected minimum number of out-of-sample trades. This is a historical filter and does not promise future performance. The simulated target is 3 times the stop distance; risk is 1% of simulated capital per position, with at most 10 simultaneous positions.
3. Install dependencies into `.venv` and configure `.env` as described above.
4. In PowerShell, run `Set-ExecutionPolicy -Scope Process Bypass` if required, then `./Install_Paper_Trader_Task.ps1`. This starts the worker at Windows logon and keeps it running when the dashboard is closed. It requires the Windows account to remain logged in. Remove it with `./Stop_Paper_Trader_Task.ps1`.
5. Review the paper ledger in the dashboard or `data/market_history.sqlite`; worker logs are in `data/paper_trader.log`.

Upstox access tokens expire at 3:30 AM the following day. Replace the token in `.env` when needed; the worker reloads `.env` on each scan cycle. See [Upstox token validity](https://upstox.com/developer/api-documentation/get-token/).

## Research behavior

- Choose one NSE stock or the complete NSE cash-equity universe.
- Use cached 1-minute bars directly or aggregate them to 5-minute or 15-minute bars.
- Compare VWAP, ORB, SMC structure-break proxy, EMA 9/20, CPR/Camarilla, and Volume Breakout.
- Signals use completed candles, next-bar-open entries, risk-based size, stop/target exits, and a chronological 70/30 in-sample/out-of-sample split.
- ORB breakouts must clear both the opening range and previous-session high/low. Paper stops use the nearest valid prior-session/opening-range level; targets are 3R.
- Estimate Upstox basic-plan charges and 5 bps of slippage per side; results can also be viewed before costs.
- Review win rate, profit factor, expectancy, drawdown, average R, Sharpe ratio, equity curves, diagnostics, and CSV exports.

SMC is currently a close-confirmed 20-bar swing break with a directional candle body. It does not model order blocks or liquidity sweeps. Results are research estimates, not a pooled portfolio simulation or a promise of future performance.
