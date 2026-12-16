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
import time
from threading import Lock
from typing import Callable

import numpy as np
import pandas as pd
import requests

DB_PATH = Path(__file__).resolve().parent / "data" / "market_history.sqlite"
STRATEGIES = ["VWAP", "ORB", "SMC", "EMA 9/20", "CPR/Camarilla", "Volume Breakout"]
TIMEFRAME_MINUTES = {"1-minute": 1, "5-minute": 5, "15-minute": 15}
TIMEFRAMES = {name: f"{minutes}min" for name, minutes in TIMEFRAME_MINUTES.items()}
INITIAL_CAPITAL = 1_000_000.0
RISK_FRACTION = 0.01
SLIPPAGE_BPS_PER_SIDE = 5.0
RISK_REWARD = 3.0
MIN_OOS_WIN_RATE = 70.0
_REQUEST_LOCK = Lock()
_LAST_REQUEST_AT = 0.0


class UpstoxRateLimitError(RuntimeError):
    """Raised when the research scan reaches the Upstox historical API limit."""


def opening_range_bars(timeframe: str) -> int:
    """Return the bar count needed to form a 15-minute opening range."""
    if timeframe not in TIMEFRAME_MINUTES:
        raise ValueError("Timeframe must be 1-minute, 5-minute, or 15-minute.")
    return 15 // TIMEFRAME_MINUTES[timeframe]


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
        conn.execute("""CREATE TABLE IF NOT EXISTS paper_setups (
            instrument_key TEXT NOT NULL, symbol TEXT NOT NULL, strategy TEXT NOT NULL,
            timeframe TEXT NOT NULL, oos_trades INTEGER NOT NULL, oos_win_rate REAL NOT NULL,
            oos_expectancy REAL NOT NULL, oos_average_r REAL NOT NULL,
            PRIMARY KEY(instrument_key,strategy,timeframe))""")
        conn.execute("""CREATE TABLE IF NOT EXISTS paper_positions (
            signal_id TEXT PRIMARY KEY, instrument_key TEXT NOT NULL, symbol TEXT NOT NULL,
            strategy TEXT NOT NULL, timeframe TEXT NOT NULL, side INTEGER NOT NULL,
            signal_time TEXT NOT NULL, state TEXT NOT NULL, entry_time TEXT, entry REAL,
            stop REAL, target REAL, quantity INTEGER, last_checked TEXT,
            exit_time TEXT, exit REAL, exit_reason TEXT, net_pnl REAL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS paper_armed (
            instrument_key TEXT NOT NULL, symbol TEXT NOT NULL, strategy TEXT NOT NULL,
            timeframe TEXT NOT NULL, side INTEGER NOT NULL, signal_time TEXT NOT NULL,
            support REAL, resistance REAL, oos_trades INTEGER NOT NULL,
            oos_win_rate REAL NOT NULL, oos_expectancy REAL NOT NULL,
            armed_at TEXT NOT NULL,
            PRIMARY KEY(instrument_key,strategy,timeframe))""")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _download_1m(instrument_key: str, start: date, end: date) -> pd.DataFrame:
    """Fetch history, using Upstox's intraday endpoint for the current session."""
    global _LAST_REQUEST_AT
    # Protect the documented rolling 30-minute historical-data limit. This
    # also spaces large all-market scans so they do not burst the user's API.
    with _REQUEST_LOCK:
        wait = 1.1 - (time.monotonic() - _LAST_REQUEST_AT)
        if wait > 0:
            time.sleep(wait)
        _LAST_REQUEST_AT = time.monotonic()
    encoded_key = quote(instrument_key, safe="")
    today = pd.Timestamp.now(tz="Asia/Kolkata").date()
    if start == end == today:
        url = f"https://api.upstox.com/v3/historical-candle/intraday/{encoded_key}/minutes/1"
    else:
        url = ("https://api.upstox.com/v3/historical-candle/" +
               f"{encoded_key}/minutes/1/{end.isoformat()}/{start.isoformat()}")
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
    """Load cached candles, fetching only missing history and the latest day forward."""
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
    if refresh and last is not None:
        # The API accepts date bounds, not a timestamp. Re-fetch only the latest
        # cached day so an in-progress session can receive newer candles; the
        # primary key upsert keeps old rows and appends only new timestamps.
        update_start = max(start, last.date())
        if update_start <= end:
            ranges.append((update_start, end))
    for range_start, range_end in ranges:
        cursor = range_start
        while cursor <= range_end:
            month_end = date(cursor.year, cursor.month, calendar.monthrange(cursor.year, cursor.month)[1])
            current_day = pd.Timestamp.now(tz="Asia/Kolkata").date()
            if cursor < current_day <= range_end:
                chunk_end = min(range_end, month_end, current_day - timedelta(days=1))
            elif cursor == current_day:
                chunk_end = current_day
            else:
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
    if minutes not in (1, 5, 15):
        raise ValueError("Only 1-, 5-, and 15-minute candles are supported.")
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
    last_start = {1: "15:29", 5: "15:25", 15: "15:15"}[minutes]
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
    d = _prepare(frame, opening_bars=opening_range_bars(timeframe))
    if strategy == "VWAP":
        long = (d.close > d.vwap) & (d.close.shift(1) <= d.vwap.shift(1))
        short = (d.close < d.vwap) & (d.close.shift(1) >= d.vwap.shift(1))
    elif strategy == "ORB":
        long = ((d.close > d.orb_high) & (d.close.shift(1) <= d.orb_high.shift(1)) &
                (d.close > d.prev_high) & (d.timestamp.dt.hour * 60 + d.timestamp.dt.minute >= 570))
        short = ((d.close < d.orb_low) & (d.close.shift(1) >= d.orb_low.shift(1)) &
                 (d.close < d.prev_low) & (d.timestamp.dt.hour * 60 + d.timestamp.dt.minute >= 570))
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


def risk_levels(row: pd.Series, entry: float, side_code: int, strategy: str) -> tuple[float, float]:
    """Return stop and 3R target; ORB stops use prior-session S/R and opening range."""
    atr_gap = max(float(row.atr) * 1.25, entry * 0.001)
    gap = atr_gap
    if strategy == "ORB":
        if side_code > 0:
            support = max(float(row.prev_high), float(row.orb_high))
            level_gap = entry - support
        else:
            resistance = min(float(row.prev_low), float(row.orb_low))
            level_gap = resistance - entry
        if np.isfinite(level_gap) and level_gap >= entry * 0.001:
            gap = level_gap
    stop = entry - gap if side_code > 0 else entry + gap
    target = entry + RISK_REWARD * gap if side_code > 0 else entry - RISK_REWARD * gap
    return stop, target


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
    d = _prepare(frame, opening_bars=opening_range_bars(timeframe))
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
        stop, target = risk_levels(row, fill, side_code, strategy)
        stop_gap = abs(fill - stop)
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
    interval = TIMEFRAME_MINUTES.get(timeframe, 0)
    if not interval:
        raise ValueError("Timeframe must be 1-minute, 5-minute, or 15-minute.")
    if not strategies:
        raise ValueError("Select at least one strategy.")
    jobs = list(universe[["label", "instrument_key"]].itertuples(index=False, name=None))
    summaries: list[dict] = []; trades: list[pd.DataFrame] = []
    for number, (symbol, key) in enumerate(jobs, 1):
        rate_limited = False
        try:
            minute = load_intraday(str(key), start, end)
            candles = aggregate_candles(minute, interval)
            minimum_bars = ({1: 20, 5: 5, 15: 5}[interval] if strategies == ["ORB"] else 40)
            if len(candles) < minimum_bars:
                raise ValueError(f"Only {len(candles)} aggregated candles; at least {minimum_bars} are needed for this scan.")
            cut = int(len(candles) * 0.7)
            split_at = pd.Timestamp(candles.timestamp.iloc[cut])
            for strategy in strategies:
                outcome = backtest(candles, str(symbol), strategy, timeframe, costs=costs)
                ins, oos = split_metrics(outcome, split_at)
                summaries.append({"symbol": symbol, "instrument_key": str(key), "strategy": strategy, "timeframe": timeframe,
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
            error_text = summaries[-1].get("error", "") if summaries else ""
            status = f"error: {error_text[:180]}" if error_text else "complete"
            progress(number, len(jobs), str(symbol), status)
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


def qualify_setups(summary: pd.DataFrame, min_oos_trades: int = 30) -> pd.DataFrame:
    """Select stock/strategy pairs by held-out win rate and positive expectancy."""
    if summary.empty:
        return pd.DataFrame()
    needed = {"instrument_key", "symbol", "strategy", "timeframe", "oos_trades",
              "oos_win_rate_%", "oos_expectancy", "oos_average_r"}
    if not needed.issubset(summary.columns):
        return pd.DataFrame()
    frame = summary.copy()
    frame["oos_trades"] = pd.to_numeric(frame.oos_trades, errors="coerce").fillna(0)
    frame["oos_win_rate_%"] = pd.to_numeric(frame["oos_win_rate_%"], errors="coerce").fillna(0)
    frame["oos_expectancy"] = pd.to_numeric(frame.oos_expectancy, errors="coerce").fillna(0)
    qualified = frame[(frame.oos_trades >= min_oos_trades) &
                      (frame["oos_win_rate_%"] >= MIN_OOS_WIN_RATE) &
                      (frame.oos_expectancy > 0)].copy()
    return qualified.sort_values(["oos_win_rate_%", "oos_trades", "oos_expectancy"],
                                 ascending=[False, False, False]).reset_index(drop=True)


def save_qualified_setups(summary: pd.DataFrame) -> int:
    """Replace the worker's approved paper-trading universe with scan results."""
    cols = ["instrument_key", "symbol", "strategy", "timeframe", "oos_trades",
            "oos_win_rate_%", "oos_expectancy", "oos_average_r"]
    with _connection() as conn:
        conn.execute("DELETE FROM paper_setups")
        if summary.empty:
            return 0
        rows = [(str(r.instrument_key), str(r.symbol), str(r.strategy), str(r.timeframe),
                 int(r.oos_trades), float(r["oos_win_rate_%"]), float(r.oos_expectancy),
                 float(r.oos_average_r)) for _, r in summary[cols].iterrows()]
        conn.executemany("INSERT INTO paper_setups VALUES(?,?,?,?,?,?,?,?)", rows)
    return len(summary)


def paper_positions() -> pd.DataFrame:
    """Return the persisted simulation ledger for display in the app."""
    with _connection() as conn:
        return pd.read_sql_query("""SELECT symbol,strategy,timeframe,side,state,signal_time,
            entry_time,entry,stop,target,quantity,exit_time,exit,exit_reason,net_pnl
            FROM paper_positions ORDER BY created_at DESC""", conn)


def qualified_setups(strategy: str = "ORB", timeframe: str | None = None) -> pd.DataFrame:
    """Read previously qualified stock/strategy pairs for live setup scanning."""
    sql = """SELECT instrument_key,symbol,strategy,timeframe,oos_trades,
        oos_win_rate AS "oos_win_rate_%",oos_expectancy,oos_average_r
        FROM paper_setups WHERE strategy=?"""
    params: list[object] = [strategy]
    if timeframe:
        sql += " AND timeframe=?"
        params.append(timeframe)
    sql += " ORDER BY oos_win_rate DESC,oos_trades DESC"
    with _connection() as conn:
        return pd.read_sql_query(sql, conn, params=params)


def scan_orb_setups(universe: pd.DataFrame, timeframe: str,
                    progress: Callable[[int, int, str, str], None] | None = None
                    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Find today's latest completed ORB breakout among historically qualified stocks."""
    interval = TIMEFRAME_MINUTES.get(timeframe, 0)
    if not interval:
        raise ValueError("Timeframe must be 1-minute, 5-minute, or 15-minute.")
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    today = now.date()
    start = today - timedelta(days=7)
    candidates: list[dict] = []
    errors: list[dict] = []
    jobs = list(universe.drop_duplicates("instrument_key").itertuples(index=False))
    for number, item in enumerate(jobs, 1):
        symbol, key = str(item.symbol), str(item.instrument_key)
        result = "no current signal"
        try:
            minute = load_intraday(key, start, today)
            candles = aggregate_candles(minute, interval)
            prepared = _prepare(candles, opening_bars=opening_range_bars(timeframe))
            closed = prepared[prepared.timestamp + pd.to_timedelta(interval, unit="m") <= now].copy().reset_index(drop=True)
            todays = closed[closed.timestamp.dt.date.eq(today)]
            if not todays.empty:
                signals = signal_series(closed, "ORB", timeframe)
                indices = [i for i in todays.index if int(signals.iloc[i]) != 0]
                if indices:
                    idx = indices[-1]
                    row = closed.iloc[idx]
                    candidate = universe[universe.instrument_key.astype(str).eq(key)].iloc[0]
                    side = int(signals.iloc[idx])
                    trade_count = int(candidate.oos_trades) if pd.notna(candidate.get("oos_trades")) else 0
                    win_rate = float(candidate["oos_win_rate_%"]) if pd.notna(candidate.get("oos_win_rate_%")) else float("nan")
                    expectancy = float(candidate.oos_expectancy) if pd.notna(candidate.get("oos_expectancy")) else float("nan")
                    candidates.append({
                        "symbol": symbol, "instrument_key": key, "strategy": "ORB", "timeframe": timeframe,
                        "side": side, "direction": "LONG" if side > 0 else "SHORT",
                        "signal_time": row.timestamp.isoformat(), "signal_close": float(row.close),
                        "opening_range_high": float(row.orb_high), "opening_range_low": float(row.orb_low),
                        "prior_support": float(row.prev_low), "prior_resistance": float(row.prev_high),
                        "oos_trades": trade_count, "oos_win_rate_%": win_rate,
                        "oos_expectancy": expectancy,
                        "historically_qualified": bool(candidate.get("historically_qualified", trade_count > 0)),
                    })
                    result = "LONG setup" if side > 0 else "SHORT setup"
        except UpstoxRateLimitError:
            errors.append({"symbol": symbol, "error": "Upstox rate limit reached; ORB scan stopped."})
            if progress:
                progress(number, len(jobs), symbol, "rate limited")
            break
        except Exception as exc:
            errors.append({"symbol": symbol, "error": str(exc)[:300]})
            result = "error"
        if progress:
            progress(number, len(jobs), symbol, result)
    return pd.DataFrame(candidates), pd.DataFrame(errors)


def save_armed_orb_setups(selected: pd.DataFrame) -> int:
    """Replace the background worker's user-selected ORB watchlist."""
    with _connection() as conn:
        conn.execute("DELETE FROM paper_armed")
        if selected.empty:
            return 0
        now = pd.Timestamp.now(tz="Asia/Kolkata").isoformat()
        rows = [(str(r.instrument_key), str(r.symbol), "ORB", str(r.timeframe), int(r.side),
                 str(r.signal_time), float(r.prior_support), float(r.prior_resistance),
                 int(r.oos_trades), float(r["oos_win_rate_%"]), float(r.oos_expectancy), now)
                for _, r in selected.iterrows()]
        conn.executemany("INSERT INTO paper_armed VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    return len(selected)


def armed_orb_setups() -> pd.DataFrame:
    """Read the user's selected ORB directions."""
    with _connection() as conn:
        return pd.read_sql_query("""SELECT symbol,CASE WHEN side>0 THEN 'LONG' ELSE 'SHORT' END AS direction,timeframe,signal_time,
            support AS prior_support,resistance AS prior_resistance,oos_win_rate AS "oos_win_rate_%"
            FROM paper_armed ORDER BY symbol""", conn)

