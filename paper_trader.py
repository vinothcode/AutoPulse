"""Background, simulation-only paper trader for historically qualified setups."""
from __future__ import annotations

from datetime import datetime, time as clock_time, timedelta
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import time

import pandas as pd
import requests
from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".env", override=True)

from strategy_research import (  # noqa: E402
    INITIAL_CAPITAL, RISK_FRACTION,
    TIMEFRAME_MINUTES, UpstoxRateLimitError, _connection, _prepare, _trade_cost,
    aggregate_candles, opening_range_bars, risk_levels,
    load_intraday, signal_series,
)

POLL_SECONDS = 60
MAX_OPEN_POSITIONS = 10
LOG_PATH = APP_DIR / "data" / "paper_trader.log"
SCAN_LOCK = APP_DIR / "data" / "initial_scan.lock"


def logger() -> logging.Logger:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("autopulse.paper")
    if not log.handlers:
        handler = RotatingFileHandler(LOG_PATH, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(handler)
        log.setLevel(logging.INFO)
    return log


def _setups() -> pd.DataFrame:
    with _connection() as conn:
        setups = pd.read_sql_query("""SELECT instrument_key,symbol,strategy,timeframe,side AS armed_side,
            oos_trades,oos_win_rate,oos_expectancy,signal_time AS armed_signal_time,
            armed_at,1 AS qualified FROM paper_armed
            ORDER BY oos_win_rate DESC,oos_trades DESC""", conn)
        active = pd.read_sql_query("""SELECT DISTINCT instrument_key,symbol,strategy,timeframe
            FROM paper_positions WHERE state IN ('PENDING','OPEN')""", conn)
    if not active.empty:
        active = active.merge(setups[["instrument_key", "strategy", "timeframe"]],
                              on=["instrument_key", "strategy", "timeframe"], how="left", indicator=True)
        active = active[active._merge.eq("left_only")].drop(columns="_merge")
        active["oos_trades"] = 0
        active["oos_win_rate"] = 0.0
        active["oos_expectancy"] = 0.0
        active["oos_average_r"] = 0.0
        active["qualified"] = False
        active["armed_side"] = 0
        active["armed_signal_time"] = ""
        active["armed_at"] = "1970-01-01T00:00:00+00:00"
        setups = pd.concat([setups, active], ignore_index=True)
    return setups


def _active_for_key(instrument_key: str) -> pd.DataFrame:
    with _connection() as conn:
        return pd.read_sql_query("""SELECT * FROM paper_positions
            WHERE instrument_key=? AND state IN ('PENDING','OPEN')""", conn, params=(instrument_key,))


def _finish_position(conn, signal_id: str, entry: float, exit_price: float,
                     quantity: int, side: int, exit_time: str, reason: str) -> None:
    pnl = (exit_price - entry) * quantity * side
    pnl -= _trade_cost(entry, exit_price, quantity, side)
    conn.execute("""UPDATE paper_positions SET state='CLOSED',exit_time=?,exit=?,
        exit_reason=?,net_pnl=?,last_checked=? WHERE signal_id=?""",
        (exit_time, exit_price, reason, pnl, exit_time, signal_id))


def _process_pair(candidate: pd.Series, bars: pd.DataFrame, now: pd.Timestamp) -> None:
    instrument_key = str(candidate.instrument_key)
    symbol, strategy, timeframe = str(candidate.symbol), str(candidate.strategy), str(candidate.timeframe)
    minutes = TIMEFRAME_MINUTES[timeframe]
    d = _prepare(bars, opening_bars=opening_range_bars(timeframe))
    if d.empty:
        return
    now_local = now.tz_convert("Asia/Kolkata")
    d = d[d.timestamp + pd.to_timedelta(minutes, unit="m") <= now_local].copy().reset_index(drop=True)
    if d.empty:
        return
    signals = signal_series(d, strategy, timeframe)
    today = now_local.date()

    # Resolve pending entries at the next bar's open and manage all open positions
    # against completed bars. If stop and target overlap in one bar, assume the stop.
    active = _active_for_key(instrument_key)
    with _connection() as conn:
        for pos in active.itertuples(index=False):
            signal_ts = pd.to_datetime(pos.signal_time, utc=True).tz_convert("Asia/Kolkata")
            later = d[d.timestamp > signal_ts]
            if pos.state == "PENDING":
                if later.empty:
                    continue
                entry_bar = later.iloc[0]
                if entry_bar.timestamp.date() != signal_ts.date():
                    conn.execute("UPDATE paper_positions SET state='CANCELLED' WHERE signal_id=?", (pos.signal_id,))
                    continue
                signal_rows = d[d.timestamp.eq(signal_ts)]
                if signal_rows.empty:
                    continue
                atr = float(signal_rows.iloc[-1].atr)
                if pd.isna(atr) or atr <= 0:
                    continue
                entry = float(entry_bar.open)
                stop, target = risk_levels(signal_rows.iloc[-1], entry, pos.side, strategy)
                gap = abs(entry - stop)
                quantity = max(0, int(min(INITIAL_CAPITAL * RISK_FRACTION / gap,
                                          INITIAL_CAPITAL / entry))) if entry > 0 else 0
                if not quantity:
                    conn.execute("UPDATE paper_positions SET state='CANCELLED' WHERE signal_id=?", (pos.signal_id,))
                    continue
                conn.execute("""UPDATE paper_positions SET state='OPEN',entry_time=?,entry=?,stop=?,
                    target=?,quantity=?,last_checked=? WHERE signal_id=?""",
                    (entry_bar.timestamp.isoformat(), entry, stop, target, quantity,
                     entry_bar.timestamp.isoformat(), pos.signal_id))
                pos_entry, pos_stop, pos_target, pos_qty = entry, stop, target, quantity
                from_ts = entry_bar.timestamp
            else:
                pos_entry, pos_stop, pos_target, pos_qty = float(pos.entry), float(pos.stop), float(pos.target), int(pos.quantity)
                from_ts = pd.to_datetime(pos.entry_time, utc=True).tz_convert("Asia/Kolkata")

            future = d[d.timestamp >= from_ts]
            exited = False
            previous_bar = None
            for bar in future.itertuples(index=False):
                if previous_bar is not None and bar.timestamp.date() > from_ts.date():
                    _finish_position(conn, pos.signal_id, pos_entry, float(previous_bar.close),
                                     pos_qty, pos.side, previous_bar.timestamp.isoformat(), "SESSION_END")
                    exited = True
                    break
                stop_hit = bar.low <= pos_stop if pos.side > 0 else bar.high >= pos_stop
                target_hit = bar.high >= pos_target if pos.side > 0 else bar.low <= pos_target
                if stop_hit:
                    _finish_position(conn, pos.signal_id, pos_entry, pos_stop, pos_qty,
                                     pos.side, bar.timestamp.isoformat(), "STOP")
                    exited = True
                    break
                previous_bar = bar
                if target_hit:
                    _finish_position(conn, pos.signal_id, pos_entry, pos_target, pos_qty,
                                     pos.side, bar.timestamp.isoformat(), "TARGET")
                    exited = True
                    break
            if not exited and now_local.time() >= clock_time(15, 31):
                session_bars = future[future.timestamp.dt.date.eq(from_ts.date())]
                if not session_bars.empty:
                    last_bar = session_bars.iloc[-1]
                    _finish_position(conn, pos.signal_id, pos_entry, float(last_bar.close),
                                     pos_qty, pos.side, last_bar.timestamp.isoformat(), "SESSION_END")

        # Only paper a signal from today's completed bars, and cap portfolio exposure.
        open_count = conn.execute("SELECT COUNT(*) FROM paper_positions WHERE state IN ('PENDING','OPEN')").fetchone()[0]
        has_key_position = conn.execute("SELECT 1 FROM paper_positions WHERE instrument_key=? AND state IN ('PENDING','OPEN') LIMIT 1", (instrument_key,)).fetchone()
        if open_count >= MAX_OPEN_POSITIONS or has_key_position:
            return
        if not bool(candidate.get("qualified", True)):
            return
        today_mask = d.timestamp.dt.date.eq(today)
        fresh = d[today_mask]
        if fresh.empty:
            return
        for idx in fresh.index:
            side = int(signals.iloc[idx])
            if not side or side != int(candidate.armed_side):
                continue
            signal_ts = d.iloc[idx].timestamp
            # Never backfill an entry whose next bar had already started before
            # the user armed this direction.
            next_bar = d[d.timestamp > signal_ts]
            entry_start = next_bar.iloc[0].timestamp if not next_bar.empty else signal_ts + pd.Timedelta(minutes=minutes)
            armed_at = pd.to_datetime(candidate.armed_at, utc=True).tz_convert("Asia/Kolkata")
            if entry_start < armed_at:
                continue
            signal_id = f"{instrument_key}|{strategy}|{timeframe}|{signal_ts.isoformat()}"
            conn.execute("""INSERT OR IGNORE INTO paper_positions
                (signal_id,instrument_key,symbol,strategy,timeframe,side,signal_time,state)
                VALUES(?,?,?,?,?,?,?,'PENDING')""",
                (signal_id, instrument_key, symbol, strategy, timeframe, side, signal_ts.isoformat()))
            break


def run_once(log: logging.Logger) -> int:
    # Re-read the local token so the user can replace a daily-expiring token without
    # exposing it in logs or restarting the background process.
    load_dotenv(APP_DIR / ".env", override=True)
    if SCAN_LOCK.exists():
        try:
            if time.time() - SCAN_LOCK.stat().st_mtime > 5 * 60 * 60:
                SCAN_LOCK.unlink(missing_ok=True)
            else:
                log.info("Pausing paper scan while the all-stock history scan uses the API.")
                return 0
        except OSError:
            log.warning("Could not inspect the all-stock scan lock; postponing this cycle.")
            return 0
    setups = _setups()
    if setups.empty:
        log.info("No qualified setups saved. Run the all-stock scan in AutoPulse first.")
        return 0
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    today = now.date()
    start = today - timedelta(days=7)
    instruments = setups.drop_duplicates("instrument_key")
    processed = 0
    for item in instruments.itertuples(index=False):
        if SCAN_LOCK.exists():
            log.info("Stopping paper scan because the all-stock history scan started.")
            break
        try:
            minute = load_intraday(str(item.instrument_key), start, today)
            if minute.empty:
                continue
            for _, candidate in setups[setups.instrument_key.eq(item.instrument_key)].iterrows():
                bars = aggregate_candles(minute, TIMEFRAME_MINUTES[candidate.timeframe])
                _process_pair(candidate, bars, now)
            processed += 1
        except UpstoxRateLimitError:
            log.exception("Historical API limit reached; ending this paper scan cycle.")
            break
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status in (401, 403):
                log.error("Upstox rejected the access token (HTTP %s). Update .env; the next scan cycle will retry.", status)
                break
            log.exception("Paper scan HTTP error; continuing.")
        except Exception:
            log.exception("Paper scan failed for an instrument; continuing.")
    log.info("Paper scan cycle processed %d of %d qualified instruments.", processed, len(instruments))
    return processed


def main() -> None:
    log = logger()
    log.info("AutoPulse simulation-only background paper trader started; broker orders are disabled.")
    while True:
        now = pd.Timestamp.now(tz="Asia/Kolkata").to_pydatetime()
        if now.weekday() < 5 and clock_time(9, 15) <= now.time() <= clock_time(15, 40):
            started = time.monotonic()
            try:
                run_once(log)
            except Exception:
                log.exception("Paper scan cycle failed.")
            time.sleep(max(5, POLL_SECONDS - (time.monotonic() - started)))
        else:
            time.sleep(60)


if __name__ == "__main__":
    main()
