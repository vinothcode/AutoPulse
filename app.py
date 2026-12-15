"""Standalone Streamlit entry point for NSE intraday strategy research."""
from __future__ import annotations

import gzip
import io
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".env")

from strategy_research import STRATEGIES, headers, run_universe


@st.cache_data(ttl=86400, show_spinner=False)
def instrument_master() -> pd.DataFrame:
    """Load Upstox's public instrument master without depending on another app."""
    response = requests.get(
        "https://assets.upstox.com/market-quote/instruments/exchange/complete.json.gz",
        timeout=60,
    )
    response.raise_for_status()
    frame = pd.read_json(io.BytesIO(gzip.decompress(response.content)))
    required = {"segment", "instrument_type", "trading_symbol", "instrument_key"}
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError("Upstox instrument master is missing: " + ", ".join(sorted(missing)))
    return frame


st.set_page_config(
    page_title="AutoPulse",
    page_icon="📈",
    layout="wide",
)
st.title("📈 AutoPulse")
st.caption("NSE intraday strategy research · Upstox market data · Standalone app")
st.info("₹10,00,000 starting capital · 1% risk per trade · Completed-candle signals with next-bar-open fills. Estimated Upstox basic-plan NSE charges plus 5 bps slippage per side. This app never creates or sends orders.")

try:
    headers()
    master = instrument_master()
except Exception as exc:
    st.error(str(exc))
    st.stop()

eligible = master[
    master.segment.astype(str).str.strip().str.upper().eq("NSE_EQ") &
    master.instrument_type.astype(str).str.strip().str.upper().eq("EQ") &
    master.trading_symbol.notna() & master.instrument_key.notna()
][["trading_symbol", "instrument_key"]].copy()
eligible["label"] = eligible.trading_symbol.astype(str).str.strip().str.upper()
eligible = (
    eligible[eligible.label.ne("") & eligible.label.ne("NAN")]
    .drop_duplicates("label")
    .sort_values("label")[["label", "instrument_key"]]
    .reset_index(drop=True)
)

scope = st.radio("Universe", ["One stock", "All NSE stocks"], horizontal=True)
if scope == "One stock":
    symbol = st.selectbox("NSE stock", eligible.label.tolist())
    selected = eligible[eligible.label.eq(symbol)].copy()
else:
    selected = eligible.copy()
    st.metric("NSE cash equities", f"{len(selected):,}")

c1, c2, c3 = st.columns(3)
timeframe = c1.selectbox("Signal timeframe", ["5-minute", "15-minute"])
cost_choice = c2.selectbox("Cost model", ["Estimated charges and slippage", "Gross, without costs"])
strategies = c3.multiselect("Strategies", STRATEGIES, default=STRATEGIES)
st.caption("SMC uses a close-confirmed 20-bar swing break with a directional candle body (BOS proxy); order blocks and liquidity sweeps are not modelled.")

today = pd.Timestamp.now(tz="Asia/Kolkata").date()
start_date, end_date = st.columns(2)
start = start_date.date_input("Start date", value=today.replace(day=1), min_value=date(2022, 1, 1), max_value=today)
end = end_date.date_input("End date", value=today, min_value=date(2022, 1, 1), max_value=today)
st.caption("Upstox 1-minute history is cached in this app's own data/market_history.sqlite file. The first day of this month is the default start to reduce requests. Whole-market scans are sequential; progress and errors are reported while they run.")
if scope == "All NSE stocks":
    st.warning(f"This run evaluates {len(selected):,} stocks × {len(strategies):,} strategies and may take time.")

if st.button(
    "Run strategy research",
    type="primary",
    use_container_width=True,
    disabled=selected.empty or not strategies or start > end,
):
    progress = st.progress(0.0, text="Starting market-history scan…")
    latest = st.empty()

    def update_progress(done: int, total: int, symbol: str, result: str) -> None:
        progress.progress(done / max(total, 1), text=f"{symbol}: {result} · {done:,}/{total:,} stocks")
        latest.caption(f"Latest: {symbol} — {result}")

    try:
        summary, trades = run_universe(
            selected,
            strategies,
            start,
            end,
            timeframe,
            progress=update_progress,
            costs=(cost_choice == "Estimated charges and slippage"),
        )
        st.session_state["research_summary"] = summary
        st.session_state["research_trades"] = trades
    except Exception as exc:
        st.error(str(exc))
    finally:
        progress.empty()

summary = st.session_state.get("research_summary", pd.DataFrame())
trades = st.session_state.get("research_trades", pd.DataFrame())
if not summary.empty:
    st.subheader("Out-of-sample strategy comparison")
    valid = summary[summary.strategy.fillna("").ne("")].copy()
    if not valid.empty:
        comparison = valid.groupby("strategy", as_index=False).agg(
            stocks_tested=("symbol", "nunique"),
            oos_trades=("oos_trades", "sum"),
            oos_win_rate_pct=("oos_win_rate_%", "mean"),
            oos_profit_factor=("oos_profit_factor", "mean"),
            oos_expectancy_rupees=("oos_expectancy", "mean"),
            oos_max_drawdown_rupees=("oos_max_drawdown", "mean"),
            oos_average_r=("oos_average_r", "mean"),
            oos_sharpe=("oos_sharpe", "mean"),
            mean_oos_net_pnl_per_stock=("oos_net_pnl", "mean"),
        )
        comparison["rank"] = comparison.mean_oos_net_pnl_per_stock.rank(method="min", ascending=False).astype(int)
        comparison = comparison.sort_values(["rank", "strategy"])
        st.caption("Metrics are averaged across stocks; they are comparative research statistics, not a pooled portfolio result.")
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        st.download_button("Download strategy comparison CSV", comparison.to_csv(index=False).encode("utf-8"), "intraday_strategy_comparison.csv", "text/csv")

    errors = summary[summary.error.fillna("").ne("")]
    if not errors.empty:
        st.subheader("Scan errors and data gaps")
        st.dataframe(errors[["symbol", "error"]], use_container_width=True, hide_index=True)
        st.download_button("Download scan diagnostics CSV", errors[["symbol", "error"]].to_csv(index=False).encode("utf-8"), "intraday_strategy_scan_errors.csv", "text/csv")
    st.subheader("Stock and strategy results")
    st.dataframe(summary, use_container_width=True, hide_index=True)
    st.download_button("Download stock results CSV", summary.to_csv(index=False).encode("utf-8"), "intraday_strategy_stock_results.csv", "text/csv")

if not trades.empty:
    oos = trades[trades.split.eq("out_of_sample")].copy()
    if not oos.empty:
        oos["exit_day"] = pd.to_datetime(oos.exit_time, utc=True).dt.date.astype(str)
        daily = oos.groupby(["strategy", "symbol", "exit_day"], as_index=False).net_pnl.sum()
        daily = daily.groupby(["strategy", "exit_day"], as_index=False).net_pnl.mean()
        daily["equity"] = daily.groupby("strategy").net_pnl.cumsum() + 1_000_000.0
        st.subheader("Out-of-sample equity curves")
        st.caption("Mean per-stock daily P&L rebased to ₹10,00,000; each stock is simulated independently.")
        chart = px.line(daily, x="exit_day", y="equity", color="strategy", title="Average per-stock equity (₹)")
        chart.update_layout(yaxis_title="Equity (₹)", xaxis_title="Exit date", hovermode="x unified")
        st.plotly_chart(chart, use_container_width=True)
    st.subheader("Simulated trades")
    st.dataframe(trades, use_container_width=True, hide_index=True)
    st.download_button("Download simulated trades CSV", trades.to_csv(index=False).encode("utf-8"), "intraday_strategy_trades.csv", "text/csv")
