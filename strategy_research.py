"""Intraday strategy research using cached Upstox 1-minute equity candles.

Signals are evaluated on completed candles and filled at the next candle open.
This module is research-only: it never creates paper positions or sends orders.
"""
from __future__ import annotations

from datetime import date, timedelta
import calendar
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote
import os
import sqlite3
from typing import Callable

import numpy as np
import pandas as pd
import requests

DB_PATH = Path(__file__).resolve().parent / "data" / "market_history.sqlite"
STRATEGIES = ["VWAP", "ORB", "SMC", "EMA 9/20", "CPR/Camarilla", "Volume Breakout"]
TIMEFRAMES = {"5-minute": "5min", "15-minute": "15min"}
INITIAL_CAPITAL = 1_000_000.0
RISK_FRACTION = 0.01
SLIPPAGE_BPS_PER_SIDE = 5.0


class UpstoxRateLimitError(RuntimeError):
    """Raised when the research scan reaches the Upstox historical API limit."""


def headers() -> dict[str, str]:
    token = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Set UPSTOX_ACCESS_TOKEN in this app's .env file before downloading history.")
    return {"Authorization": f"Bearer {token}", "Accept": "application/json"}


@contextmanager
def _connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        conn.execute("""CREATE TABLE IF NOT EXISTS candles (
            instrument_key TEXT NOT NULL, timeframe TEXT NOT NULL, timestamp TEXT NOT NULL,
            open REAL, high REAL, low REAL, close REAL, volume REAL, oi REAL,
            PRIMARY KEY(instrument_key,timeframe,timestamp))""")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_candles_key_tf ON candles(instrument_key,timeframe,timestamp)")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _download_1m(instrument_key: str, start: date, end: date) -> pd.DataFrame:
    """Fetch one bounded date range from Upstox Historical Candle V3."""
    url = ("https://api.upstox.com/v3/historical-candle/" +
           f"{quote(instrument_key, safe='')}/minutes/1/{end.isoformat()}/{start.isoformat()}")
    response = requests.get(url, headers=headers(), timeout=45)
    if response.status_code == 429:
        raise UpstoxRateLimitError("Upstox historical API rate limit reached (HTTP 429). The scan stopped to protect access; cached candles are safe to reuse after the limit window resets.")
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != "success":
        raise RuntimeError(str(payload))
    rows = payload.get("data", {}).get("candles", [])
    frame = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume", "oi"])
    if frame.empty:
        return frame
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True).dt.tz_convert("Asia/Kolkata")
    for col in ["open", "high", "low", "close", "volume", "oi"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame.dropna(subset=["timestamp", "open", "high", "low", "close"])


def load_intraday(instrument_key: str, start: date, end: date,
                  refresh: bool = True) -> pd.DataFrame:
    """Load persistent 1-minute candles, downloading missing history and recent updates."""
    if start > end:
        raise ValueError("Start date must be on or before end date.")
    with _connection() as conn:
        row = conn.execute(
            "SELECT MIN(timestamp),MAX(timestamp) FROM candles WHERE instrument_key=? AND timeframe='1minute'",
            (instrument_key,),
        ).fetchone()
    first = pd.to_datetime(row[0], errors="coerce", utc=True) if row and row[0] else None
    last = pd.to_datetime(row[1], errors="coerce", utc=True) if row and row[1] else None
    # Upstox permits at most one calendar month per 1-minute history request.
    ranges: list[tuple[date, date]] = []
    if first is None:
        ranges.append((start, end))
    elif first.date() > start:
        ranges.append((start, min(end, first.date() - timedelta(days=1))))
    if refresh and last is not None and last.date() < end:
        update_start = max(start, last.date() - timedelta(days=2))
        if update_start <= end:
            ranges.append((update_start, end))
    for range_start, range_end in ranges:
        cursor = range_start
        while cursor <= range_end:
            month_end = date(cursor.year, cursor.month, calendar.monthrange(cursor.year, cursor.month)[1])
            chunk_end = min(range_end, month_end)
            fresh = _download_1m(instrument_key, cursor, chunk_end)
            if not fresh.empty:
                records = [
                    (instrument_key, "1minute", pd.Timestamp(r.timestamp).isoformat(), float(r.open),
                     float(r.high), float(r.low), float(r.close),
                     float(r.volume) if pd.notna(r.volume) else 0.0,
                     float(r.oi) if pd.notna(r.oi) else 0.0)
                    for r in fresh.itertuples(index=False)
                ]
                with _connection() as conn:
                    conn.executemany("""INSERT INTO candles VALUES(?,?,?,?,?,?,?,?,?)
                        ON CONFLICT(instrument_key,timeframe,timestamp) DO UPDATE SET
                        open=excluded.open,high=excluded.high,low=excluded.low,close=excluded.close,
                        volume=excluded.volume,oi=excluded.oi""", records)
            cursor = chunk_end + timedelta(days=1)
    with _connection() as conn:
        frame = pd.read_sql_query("""SELECT timestamp,open,high,low,close,volume,oi FROM candles
            WHERE instrument_key=? AND timeframe='1minute' AND timestamp>=? AND timestamp<?
            ORDER BY timestamp""", conn, params=(instrument_key, start.isoformat(), (end + timedelta(days=1)).isoformat()))
    if not frame.empty:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True).dt.tz_convert("Asia/Kolkata")
        frame = frame.dropna(subset=["timestamp", "close"]).reset_index(drop=True)
    return frame


def aggregate_candles(minute: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Aggregate 1-minute data into exchange-session-aligned OHLCV candles."""
    if minutes not in (5, 15):
        raise ValueError("Only 5- and 15-minute candles are supported.")
    if minute.empty:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    frame = minute.copy()
    ts = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True).dt.tz_convert("Asia/Kolkata")
    frame = frame.loc[ts.notna()].copy()
    frame.index = ts[ts.notna()]
    frame = frame.between_time("09:15", "15:29")
    rule = f"{minutes}min"
    out = frame.resample(rule, origin="start_day", offset="9h15min", closed="left", label="left").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"),
    ).dropna(subset=["open", "high", "low", "close"])
    last_start = "15:25" if minutes == 5 else "15:15"
    out = out.iloc[out.index.indexer_between_time("09:15", last_start)]
    out.index.name = "timestamp"
    return out.reset_index()


def _prepare(frame: pd.DataFrame, opening_bars: int = 3) -> pd.DataFrame:
    d = frame.copy().sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce", utc=True).dt.tz_convert("Asia/Kolkata")
    for col in ("open", "high", "low", "close", "volume"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["timestamp", "open", "high", "low", "close"]).reset_index(drop=True)
    d["session"] = d.timestamp.dt.date
    prev_close = d.close.groupby(d.session).shift(1)
    tr = pd.concat([d.high - d.low, (d.high - prev_close).abs(), (d.low - prev_close).abs()], axis=1).max(axis=1)
    d["atr"] = tr.groupby(d.session).transform(lambda x: x.rolling(14, min_periods=5).mean())
    d["ema9"] = d.close.groupby(d.session).transform(lambda x: x.ewm(span=9, adjust=False).mean())
    d["ema20"] = d.close.groupby(d.session).transform(lambda x: x.ewm(span=20, adjust=False).mean())
    vol_price = ((d.high + d.low + d.close) / 3) * d.volume.fillna(0)
    d["vwap"] = vol_price.groupby(d.session).cumsum() / d.volume.fillna(0).groupby(d.session).cumsum().replace(0, np.nan)
    d["prior_high"] = d.high.groupby(d.session).transform(lambda x: x.shift().rolling(20, min_periods=5).max())
    d["prior_low"] = d.low.groupby(d.session).transform(lambda x: x.shift().rolling(20, min_periods=5).min())
    d["vol_median20"] = d.volume.groupby(d.session).transform(lambda x: x.shift().rolling(20, min_periods=5).median())
    # Opening range and prior-session pivot levels use only completed/previous sessions.
    opening = d.groupby("session", sort=False).head(opening_bars).groupby("session").agg(orb_high=("high", "max"), orb_low=("low", "min"))
    d = d.join(opening, on="session")
    daily = d.groupby("session", sort=True).agg(prev_high=("high", "max"), prev_low=("low", "min"), prev_close=("close", "last"))
    daily = daily.shift(1)
    d = d.join(daily, on="session")
    pivot = (d.prev_high + d.prev_low + d.prev_close) / 3
    d["cpr_p"] = pivot
    d["cpr_bc"] = (d.prev_high + d.prev_low) / 2
    d["cpr_tc"] = 2 * pivot - d.cpr_bc
    d["cam_h3"] = d.prev_close + (d.prev_high - d.prev_low) * 1.1 / 4
    d["cam_l3"] = d.prev_close - (d.prev_high - d.prev_low) * 1.1 / 4
    return d


def signal_series(frame: pd.DataFrame, strategy: str, timeframe: str = "5-minute") -> pd.Series:
    """Return -1/0/+1 signals, each known at that bar's close."""
    d = _prepare(frame, opening_bars=3 if timeframe == "5-minute" else 1)
    if strategy == "VWAP":
        long = (d.close > d.vwap) & (d.close.shift(1) <= d.vwap.shift(1))
        short = (d.close < d.vwap) & (d.close.shift(1) >= d.vwap.shift(1))
    elif strategy == "ORB":
        long = (d.close > d.orb_high) & (d.close.shift(1) <= d.orb_high.shift(1)) & (d.timestamp.dt.hour * 60 + d.timestamp.dt.minute >= 570)
        short = (d.close < d.orb_low) & (d.close.shift(1) >= d.orb_low.shift(1)) & (d.timestamp.dt.hour * 60 + d.timestamp.dt.minute >= 570)
    elif strategy == "SMC":
        # Confirmed rolling swing break with directional candle body; rolling levels exclude current bar.
        long = (d.close > d.prior_high) & (d.close > d.open)
        short = (d.close < d.prior_low) & (d.close < d.open)
    elif strategy == "EMA 9/20":
        long = (d.ema9 > d.ema20) & (d.ema9.shift(1) <= d.ema20.shift(1))
        short = (d.ema9 < d.ema20) & (d.ema9.shift(1) >= d.ema20.shift(1))
    elif strategy == "CPR/Camarilla":
        long = (d.close > d.cpr_tc) & (d.close.shift(1) <= d.cpr_tc.shift(1)) & (d.close > d.cam_h3)
        short = (d.close < d.cpr_bc) & (d.close.shift(1) >= d.cpr_bc.shift(1)) & (d.close < d.cam_l3)
    elif strategy == "Volume Breakout":
        long = (d.close > d.prior_high) & (d.volume > d.vol_median20 * 1.5)
        short = (d.close < d.prior_low) & (d.volume > d.vol_median20 * 1.5)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    return pd.Series(np.select([long.fillna(False), short.fillna(False)], [1, -1], default=0), index=d.index, dtype="int64")


def _trade_cost(entry: float, exit_price: float, quantity: int, side_code: int) -> float:
    turnover = (entry + exit_price) * quantity
    brokerage = min(20.0, entry * quantity * 0.001) + min(20.0, exit_price * quantity * 0.001)
    sell_turnover = (exit_price if side_code > 0 else entry) * quantity
    buy_turnover = (entry if side_code > 0 else exit_price) * quantity
    stt = sell_turnover * 0.00025
    exchange = turnover * 0.0000307
    sebi = turnover * 0.000001
    stamp = buy_turnover * 0.00003
    gst = (brokerage + exchange) * 0.18
    slippage = turnover * SLIPPAGE_BPS_PER_SIDE / 10000.0
    return brokerage + stt + exchange + sebi + stamp + gst + slippage


def backtest(frame: pd.DataFrame, symbol: str, strategy: str, timeframe: str,
             initial_capital: float = INITIAL_CAPITAL, risk_fraction: float = RISK_FRACTION,
             costs: bool = True) -> pd.DataFrame:
    """Single-symbol chronological simulation with next-bar fills and stop-first exits."""
    d = _prepare(frame)
    signals = signal_series(frame, strategy, timeframe)
    trades: list[dict] = []
    i = 0
    equity = float(initial_capital)
    while i < len(d) - 1:
        side_code = int(signals.iloc[i])
        row = d.iloc[i]
        if not side_code or pd.isna(row.atr) or row.atr <= 0:
            i += 1
            continue
        entry_i = i + 1
        entry_bar = d.iloc[entry_i]
        side = "LONG" if side_code > 0 else "SHORT"
        fill = float(entry_bar.open)
        stop_gap = max(float(row.atr) * 1.25, fill * 0.001)
        stop = fill - stop_gap if side_code > 0 else fill + stop_gap
        target = fill + 2 * stop_gap if side_code > 0 else fill - 2 * stop_gap
        risk_budget = max(0.0, equity) * risk_fraction
        quantity = max(0, int(min(risk_budget / stop_gap, equity / fill))) if fill > 0 else 0
        if quantity == 0:
            i += 1
            continue
        exit_i = entry_i
        exit_price = float(entry_bar.close)
        reason = "SESSION_END"
        for j in range(entry_i, len(d)):
            bar = d.iloc[j]
            if bar.session != entry_bar.session:
                exit_i = j - 1
                if exit_i >= entry_i:
                    exit_price = float(d.iloc[exit_i].close)
                reason = "SESSION_END"
                break
            stop_hit = bar.low <= stop if side_code > 0 else bar.high >= stop
            target_hit = bar.high >= target if side_code > 0 else bar.low <= target
            if stop_hit:
                exit_i, exit_price, reason = j, stop, "STOP"
                break
            if target_hit:
                exit_i, exit_price, reason = j, target, "TARGET"
                break
            if j == len(d) - 1 or d.iloc[j + 1].session != entry_bar.session:
                exit_i, exit_price, reason = j, float(bar.close), "SESSION_END"
                break
        raw_pnl = (exit_price - fill) * quantity * side_code
        fee = _trade_cost(fill, exit_price, quantity, side_code) if costs else 0.0
        pnl = raw_pnl - fee
        risk_cash = stop_gap * quantity
        equity += pnl
        trades.append({"symbol": symbol, "strategy": strategy, "timeframe": timeframe, "side": side,
            "signal_time": row.timestamp.isoformat(), "entry_time": entry_bar.timestamp.isoformat(),
            "exit_time": d.iloc[exit_i].timestamp.isoformat(), "entry": fill, "stop": stop,
            "target": target, "exit": exit_price, "exit_reason": reason, "quantity": quantity,
            "gross_pnl": raw_pnl, "costs": fee, "net_pnl": pnl, "risk_cash": risk_cash,
            "r_multiple": pnl / risk_cash if risk_cash else 0.0, "equity": equity})
        i = exit_i + 1
    return pd.DataFrame(trades)


def split_metrics(trades: pd.DataFrame, split_at: pd.Timestamp | None = None) -> tuple[dict, dict]:
    """Compute chronological in-sample and out-of-sample metrics."""
    if trades.empty:
        empty = {"trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "expectancy": 0.0,
                 "max_drawdown": 0.0, "average_r": 0.0, "sharpe": 0.0, "net_pnl": 0.0}
        return empty.copy(), empty.copy()
    d = trades.copy().sort_values("exit_time").reset_index(drop=True)
    d["exit_time"] = pd.to_datetime(d.exit_time, utc=True)
    split_at = split_at or d.exit_time.iloc[max(0, int(len(d) * 0.7) - 1)]
    def measure(sample: pd.DataFrame) -> dict:
        if sample.empty:
            return {"trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "expectancy": 0.0,
                    "max_drawdown": 0.0, "average_r": 0.0, "sharpe": 0.0, "net_pnl": 0.0}
        pnl = sample.net_pnl.astype(float)
        gains = float(pnl[pnl > 0].sum()); losses = abs(float(pnl[pnl < 0].sum()))
        equity = float(INITIAL_CAPITAL) + pnl.cumsum()
        drawdown = equity - equity.cummax()
        daily_pnl = sample.assign(_day=sample.exit_time.dt.tz_convert("Asia/Kolkata").dt.date).groupby("_day").net_pnl.sum()
        daily_returns = daily_pnl / float(INITIAL_CAPITAL)
        daily_std = float(daily_returns.std(ddof=1)) if len(daily_returns) > 1 else 0.0
        return {"trades": int(len(sample)), "win_rate": float((pnl > 0).mean() * 100),
            "profit_factor": gains / losses if losses else (float("inf") if gains else 0.0),
            "expectancy": float(pnl.mean()), "max_drawdown": float(drawdown.min()),
            "average_r": float(sample.r_multiple.mean()),
            "sharpe": float(daily_returns.mean() / daily_std * np.sqrt(252)) if daily_std else 0.0,
            "net_pnl": float(pnl.sum())}
    return measure(d[d.exit_time <= split_at]), measure(d[d.exit_time > split_at])


def run_universe(universe: pd.DataFrame, strategies: list[str], start: date, end: date,
                 timeframe: str, progress: Callable[[int, int, str, str], None] | None = None,
                 costs: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download/cache candles and evaluate all requested symbol/strategy jobs."""
    interval = 5 if timeframe == "5-minute" else 15 if timeframe == "15-minute" else 0
    if not interval:
        raise ValueError("Timeframe must be 5-minute or 15-minute.")
    if not strategies:
        raise ValueError("Select at least one strategy.")
    jobs = list(universe[["label", "instrument_key"]].itertuples(index=False, name=None))
    summaries: list[dict] = []; trades: list[pd.DataFrame] = []
    for number, (symbol, key) in enumerate(jobs, 1):
        rate_limited = False
        try:
            minute = load_intraday(str(key), start, end)
            candles = aggregate_candles(minute, interval)
            if len(candles) < 40:
                raise ValueError(f"Only {len(candles)} aggregated candles; at least 40 are needed.")
            cut = int(len(candles) * 0.7)
            split_at = pd.Timestamp(candles.timestamp.iloc[cut])
            for strategy in strategies:
                outcome = backtest(candles, str(symbol), strategy, timeframe, costs=costs)
                ins, oos = split_metrics(outcome, split_at)
                summaries.append({"symbol": symbol, "strategy": strategy, "timeframe": timeframe,
                    "bars": len(candles), "data_start": pd.Timestamp(candles.timestamp.iloc[0]).isoformat(),
                    "data_end": pd.Timestamp(candles.timestamp.iloc[-1]).isoformat(), "split_at": split_at.isoformat(),
                    "is_trades": ins["trades"], "is_net_pnl": ins["net_pnl"],
                    "oos_trades": oos["trades"], "oos_win_rate_%": oos["win_rate"],
                    "oos_profit_factor": oos["profit_factor"], "oos_expectancy": oos["expectancy"],
                    "oos_max_drawdown": oos["max_drawdown"], "oos_average_r": oos["average_r"],
                    "oos_sharpe": oos["sharpe"], "oos_net_pnl": oos["net_pnl"], "error": ""})
                if not outcome.empty:
                    split_utc = split_at.tz_localize("Asia/Kolkata").tz_convert("UTC") if split_at.tzinfo is None else split_at.tz_convert("UTC")
                    outcome["split"] = np.where(pd.to_datetime(outcome.exit_time, utc=True) <= split_utc, "in_sample", "out_of_sample")
                    trades.append(outcome)
        except UpstoxRateLimitError as exc:
            summaries.append({"symbol": symbol, "strategy": "", "timeframe": timeframe,
                              "bars": 0, "error": str(exc)[:300]})
            rate_limited = True
        except Exception as exc:
            summaries.append({"symbol": symbol, "strategy": "", "timeframe": timeframe,
                              "bars": 0, "error": str(exc)[:300]})
        if progress:
            progress(number, len(jobs), str(symbol), "error" if summaries and summaries[-1].get("error") else "complete")
        if rate_limited:
            for skipped_number, (skipped_symbol, _) in enumerate(jobs[number:], number + 1):
                summaries.append({"symbol": skipped_symbol, "strategy": "", "timeframe": timeframe,
                                  "bars": 0, "error": "Skipped after Upstox rate limit; rerun after the limit window resets."})
                if progress:
                    progress(skipped_number, len(jobs), str(skipped_symbol), "skipped after rate limit")
            break
    summary = pd.DataFrame(summaries)
    if not summary.empty and "oos_net_pnl" in summary:
        totals = summary[summary.strategy.ne("")].groupby("strategy", as_index=False).agg(
            oos_trades=("oos_trades", "sum"), oos_net_pnl=("oos_net_pnl", "mean"))
        totals["rank"] = totals.oos_net_pnl.rank(method="min", ascending=False).astype(int)
        summary = summary.merge(totals[["strategy", "rank"]], on="strategy", how="left")
    trade_frame = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()
    return summary, trade_frame

