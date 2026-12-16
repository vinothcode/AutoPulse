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

from strategy_research import (
    MIN_OOS_WIN_RATE, STRATEGIES, armed_orb_setups, headers, paper_positions,
    qualified_setups, qualify_setups, run_universe, save_armed_orb_setups,
    save_qualified_setups, scan_orb_setups,
)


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
st.info("₹10,00,000 simulated capital · 1% risk per trade · Minimum 1:3 target-to-stop · Completed-candle signals with next-bar-open fills. Estimated Upstox charges plus 5 bps slippage per side. Paper mode only; no broker orders are sent.")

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

scope = st.radio("Universe", ["One stock", "All NSE stocks"], index=1, horizontal=True)
if scope == "One stock":
    symbol = st.selectbox("NSE stock", eligible.label.tolist())
    selected = eligible[eligible.label.eq(symbol)].copy()
else:
    selected = eligible.copy()
    st.metric("NSE cash equities", f"{len(selected):,}")

c1, c2, c3, c4 = st.columns(4)
timeframe = c1.selectbox("Signal timeframe", ["1-minute", "5-minute", "15-minute"])
cost_choice = c2.selectbox("Cost model", ["Estimated charges and slippage", "Gross, without costs"])
strategies = c3.multiselect("Strategies", STRATEGIES, default=STRATEGIES)
c4.number_input("Minimum held-out trades", min_value=10, max_value=500, value=30, step=10, key="minimum_oos_trades")
minimum_oos_trades = int(st.session_state["minimum_oos_trades"])
st.caption(f"Paper eligibility requires at least {MIN_OOS_WIN_RATE:.0f}% historical out-of-sample wins, positive net expectancy, and the minimum held-out trade count above. This is a historical filter, not a future win-rate guarantee.")
st.caption("SMC uses a close-confirmed 20-bar swing break with a directional candle body (BOS proxy); order blocks and liquidity sweeps are not modelled.")

today = pd.Timestamp.now(tz="Asia/Kolkata").date()
start_date, end_date = st.columns(2)
start = start_date.date_input("Start date", value=today.replace(day=1), min_value=date(2022, 1, 1), max_value=today)
end = end_date.date_input("End date", value=today, min_value=date(2022, 1, 1), max_value=today)
st.caption("Upstox 1-minute history is cached in this app's own data/market_history.sqlite file. Later runs fetch only missing dates and refresh the latest cached day; new candles are appended and existing timestamps are updated. The first day of this month is the quick-scan default; widen the date range if fewer than 30 held-out trades qualify. All-stock scans are throttled and can take a long time across multiple months.")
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
    scan_lock = APP_DIR / "data" / "initial_scan.lock"
    scan_lock.parent.mkdir(parents=True, exist_ok=True)
    scan_lock.write_text(pd.Timestamp.now(tz="Asia/Kolkata").isoformat(), encoding="utf-8")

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
        limited = ("error" in summary and summary.error.fillna("").str.contains("rate limit", case=False).any())
        if limited:
            qualified = pd.DataFrame()
            save_qualified_setups(qualified)
            st.warning("Upstox rate limit stopped the all-stock scan early. No setups were enabled for background paper trading; rerun after the limit window resets.")
        else:
            qualified = qualify_setups(summary, minimum_oos_trades)
            saved_count = save_qualified_setups(qualified)
            st.success(f"Saved {saved_count} historically qualified stock/strategy setups for the background paper trader.")
        st.session_state["qualified_setups"] = qualified
        st.session_state["research_summary"] = summary
        st.session_state["research_trades"] = trades
    except Exception as exc:
        st.error(str(exc))
    finally:
        progress.empty()
        scan_lock.unlink(missing_ok=True)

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

st.subheader("Background paper trading")
st.caption("Scan current ORB signals from stocks that passed the historical filter, then arm only the directions you select. The background worker checks at least once a minute, waits for a fresh signal in that direction, and uses previous-session support/resistance for the stop with a 3R target. Full scans can take longer when many stocks are armed. It runs while Windows is logged in, even with this dashboard closed. Simulation only; it never sends broker orders.")
eligible_setups = st.session_state.get("qualified_setups", pd.DataFrame())
if not eligible_setups.empty:
    st.dataframe(eligible_setups[["symbol", "strategy", "timeframe", "oos_trades", "oos_win_rate_%", "oos_expectancy"]], use_container_width=True, hide_index=True)

st.markdown("#### ORB signal list")
st.caption("Today's signals use current-session candles plus the prior seven calendar days to calculate previous-session support and resistance. A same-day scan lists signals even when their historical 70% validation is not yet available; those signals cannot be armed until they pass the saved historical filter.")
if st.button("Scan current ORB setups", type="primary"):
    current_universe = eligible.rename(columns={"label": "symbol"}).copy()
    prior_passers = qualified_setups("ORB", timeframe)
    if not prior_passers.empty:
        validation = prior_passers[["symbol", "instrument_key", "oos_trades", "oos_win_rate_%", "oos_expectancy"]].copy()
        validation["historically_qualified"] = True
        current_universe = current_universe.merge(validation, on=["symbol", "instrument_key"], how="left")
    else:
        current_universe["oos_trades"] = 0
        current_universe["oos_win_rate_%"] = float("nan")
        current_universe["oos_expectancy"] = float("nan")
        current_universe["historically_qualified"] = False
    current_universe["strategy"] = "ORB"
    current_universe["timeframe"] = timeframe
    current_universe["historically_qualified"] = current_universe.historically_qualified.fillna(False)
    progress = st.progress(0.0, text="Scanning all NSE stocks for current ORB signals…")
    latest = st.empty()
    def orb_progress(done: int, total: int, symbol: str, status: str) -> None:
        progress.progress(done / max(total, 1), text=f"{symbol}: {status} · {done:,}/{total:,}")
        latest.caption(f"Latest: {symbol} — {status}")
    try:
        candidates, scan_errors = scan_orb_setups(current_universe, timeframe, progress=orb_progress)
        if not candidates.empty:
            candidates["selection"] = candidates.apply(
                lambda row: f"{row.symbol} — {row.direction} — {row.signal_time}", axis=1)
        st.session_state.pop("armed_orb_choices", None)
        st.session_state["orb_candidates"] = candidates
        st.session_state["orb_scan_errors"] = scan_errors
    except Exception as exc:
        st.error(str(exc))
    finally:
        progress.empty()

orb_candidates = st.session_state.get("orb_candidates", pd.DataFrame())
orb_errors = st.session_state.get("orb_scan_errors", pd.DataFrame())
if not orb_errors.empty:
    st.dataframe(orb_errors, use_container_width=True, hide_index=True)
if orb_candidates.empty and st.session_state.get("orb_scan_errors") is not None:
    st.info("No completed ORB breakout signal was found for today in the stocks scanned.")
if not orb_candidates.empty:
    st.dataframe(orb_candidates[["symbol", "direction", "signal_time", "signal_close",
                                 "opening_range_high", "opening_range_low", "prior_support",
                                 "prior_resistance", "oos_trades", "oos_win_rate_%", "historically_qualified"]],
                 use_container_width=True, hide_index=True)
    qualified_choices = orb_candidates[orb_candidates.historically_qualified.astype(bool)].selection.tolist()
    if not qualified_choices:
        st.info("Signals are listed, but none passed the saved 70% win-rate and minimum-trade filter. Run a longer historical ORB scan before arming trades.")
    choices = st.multiselect("Select historically qualified ORB directions to arm",
                             qualified_choices, key="armed_orb_choices")
    if st.button("Arm selected ORB setups", disabled=not choices or
                 (not orb_errors.empty and orb_errors.error.fillna("").str.contains("rate limit", case=False).any())):
        selected = orb_candidates[orb_candidates.selection.isin(choices)]
        count = save_armed_orb_setups(selected)
        st.success(f"Armed {count} selected ORB direction(s). The worker waits for the next fresh signal in each direction.")

armed = armed_orb_setups()
if not armed.empty:
    st.markdown("#### Armed directions")
    st.dataframe(armed, use_container_width=True, hide_index=True)
ledger = paper_positions()
if ledger.empty:
    st.info("No paper positions recorded yet. The background worker reads the saved eligible setups after its next scan cycle.")
else:
    st.dataframe(ledger, use_container_width=True, hide_index=True)
