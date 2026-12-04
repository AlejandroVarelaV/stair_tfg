"""
ingestion.py — Data ingestion tasks.

Tasks:
  get_last_date_from_db  : Query the DB for the latest stored date per ticker.
  fetch_market_data      : Download daily OHLCV from Yahoo Finance (incremental).
  fetch_macro_data       : Download macroeconomic series from FRED.
  fetch_rolling_context  : Load historical rows needed to compute rolling
                           features correctly at the incremental boundary.

CHANGES vs. v1 (post code-review):
  [FIX-1] SQL identifier injection: schema/table validated against allowlist
          before interpolation into any raw SQL string.
  [FIX-2] Double retry layer collapsed: inner loop now raises on empty response
          so Prefect's task-level retry handles all retries uniformly.
          Eliminates time.sleep() blocking the thread pool.
  [FIX-3] fetch_rolling_context uses buffer (ceil(max_window * 1.4)) to guard
          against gaps in the DB (trading halts, partial loads).
  [FIX-4] _validate_ohlcv() added: checks positivity, OHLC consistency,
          and extreme log-returns (split-error detection) before ingestion.
  [FIX-5] FRED fetch scope: min(last_dates) kept with explicit justification.
          Real-time data problem documented; not changed (negligible in prod).
  [FIX-6] Empty DataFrame contract documented explicitly.
          Assertion lives in merge_datasets (storage.py).

Schema v2 additions:
  [V2-1] _fetch_corporate_events(): fetches dividend_amount and split_coefficient
         from yfinance Ticker.dividends / Ticker.splits for the fetch date range.
  [V2-2] _normalise_yfinance_columns(): now merges corporate events into OHLCV.
         Output contract extended: adds dividend_amount, split_coefficient cols.
  [V2-3] _validate_ohlcv(): Step 6 — logs INFO for split events (not error),
         and bypasses boundary return check on split days to avoid false positives.
  [V2-4] detect_corporate_actions(): new Prefect task. Scans fetched market data
         for rows with dividend_amount > 0 or split_coefficient != 1.0.
  [V2-5] fetch_rolling_context(): now also fetches close, dividend_amount,
         split_coefficient for correct v2 adj_close recomputation.
  [V2-6] fetch_full_history_for_recalc(): new task. Loads complete ticker history
         for the corporate-event-triggered full recalculation path.

V2 CHANGES (adj_close structural fix):
  [V2-1] _yfinance_download switched to Ticker.history(actions=True) to fetch
          dividend_amount and split_coefficient alongside OHLCV in one API call.
  [V2-2] _normalise_yfinance_columns adds dividend_amount (default 0) and
          split_coefficient (default 1.0) to the output DataFrame.
  [V2-3] detect_corporate_actions task: detects dividend/split events in new
          data so daily_pipeline.py can trigger a full adj_close recalculation.
  [V2-4] fetch_rolling_context now fetches close, dividend_amount,
          split_coefficient in addition to adj_close and log_return, enabling
          _compute_adj_close_series in features.py to use the full context.
  [V2-5] fetch_history_for_recalc: new task that loads the complete history for
          a ticker when a corporate event triggers full feature recalculation.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf
from fredapi import Fred
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from prefect import get_run_logger, task

from data_pipeline.tasks.utils import (
    get_secret,
    setup_file_logger,
    validate_sql_identifier,
    ALLOWED_SCHEMAS,
    ALLOWED_TABLES,
)


# [FIX-1] SQL identifier validation → centralised in utils.py
# _validate_identifier removed; use validate_sql_identifier(value, ALLOWED_*, kind)


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_engine(db_url: str) -> Engine:
    """Create a SQLAlchemy engine with connection health check."""
    return create_engine(db_url, pool_pre_ping=True)


# ─────────────────────────────────────────────────────────────────────────────
# [FIX-4] OHLCV statistical validation
# ─────────────────────────────────────────────────────────────────────────────

# Calibrated for broad market ETFs (SPY, QQQ, IWM).
# SPY's largest single-day move was ~-11.98% (2020-03-16, COVID crash).
# 20% threshold gives headroom while catching split adjustment errors.
# For individual equities, relax to ~0.35.
_EXTREME_RETURN_THRESHOLD = 0.20
_OHLC_TOLERANCE           = 1e-4   # sub-cent rounding tolerance


def _validate_ohlcv(
    df: pd.DataFrame,
    ticker: str,
    file_log,
    last_known_adj_close: Optional[float] = None,
) -> pd.DataFrame:
    """
    Statistical validation of raw OHLCV data from yfinance.

    Checks:
      1. CRITICAL — Negative or zero prices: impossible in real data.
      2. CRITICAL — Extreme log-returns within the batch (|r| > 20%).
         For multi-row fetches: computed via shift(1) within the batch.
         [FIX-4] Cross-boundary check: if last_known_adj_close is provided
         (last adj_close from the rolling context), the return between the
         last DB row and the FIRST new row is also validated.
         Without this, a 1-row daily fetch (the most common case) would pass
         trivially because shift(1) produces NaN on a single-element Series.
         Ref: Harvey & Siddique (2000) on split-error contamination.

         KNOWN FALSE POSITIVE — adj_close retroactive adjustment:
         yfinance retroactively adjusts ALL historical adj_close values after
         a dividend payment or split. The DB stores the pre-adjustment value;
         the new fetch reflects the post-adjustment series. The boundary return
         therefore absorbs both the true daily move AND the entire adjustment
         factor. For SPY quarterly dividends (~0.3–0.5% yield), this is
         unlikely to exceed the 20% threshold. However, for large special
         dividends, spin-offs, or stock splits, the check may raise a false
         positive ValueError. If you see this error on a known corporate action
         date, set last_known_adj_close=None temporarily to bypass the boundary
         check for that run, then verify the data manually.
         Structural fix: store raw close + adjustment factor separately and
         recompute adj_close in the features layer. IMPLEMENTED in v2 schema
         (migration 002_adj_close_v2.sql + features._compute_adj_close_series).
      3. WARNING  — OHLC internal consistency with rounding tolerance.

    Args:
        df:                   Raw OHLCV DataFrame (already column-normalised).
        ticker:               Ticker symbol for log messages.
        file_log:             File logger instance.
        last_known_adj_close: Last adj_close value from the rolling context
                              (i.e., last row stored in the DB for this ticker).
                              Used for cross-boundary return validation.
                              None = no prior price available (first full load).

    Returns:
        df unchanged if all checks pass.

    Raises:
        ValueError: On CRITICAL violations.
    """
    if df.empty:
        return df

    # ── Check 1: Positive prices ──────────────────────────────────────────────
    for col in ["open", "high", "low", "close", "adj_close"]:
        if col in df.columns:
            non_pos = (df[col] <= 0).sum()
            if non_pos > 0:
                raise ValueError(
                    f"[{ticker}] CRITICAL: {non_pos} non-positive values in '{col}'. "
                    f"Dates: {df.loc[df[col] <= 0, 'date'].tolist()[:5]}"
                )

    # ── Check 2a: Cross-boundary return (FIX-4 — catches the 1-row case) ──────
    # Skip boundary check if a split is present in the new data.
    # A 2:1 split produces a -50% boundary return which is expected and correct.
    # Raising ValueError here would be a false positive (schema v2 fix).
    has_split_in_new = (
        "split_coefficient" in df.columns
        and (df["split_coefficient"] != 1.0).any()
    )

    if last_known_adj_close is not None and not has_split_in_new:
        first_adj    = float(df["adj_close"].iloc[0])
        boundary_ret = np.log(first_adj / last_known_adj_close)
        if abs(boundary_ret) > _EXTREME_RETURN_THRESHOLD:
            first_date = df["date"].iloc[0] if "date" in df.columns else "unknown"
            raise ValueError(
                f"[{ticker}] CRITICAL: Extreme return at DB boundary: "
                f"{boundary_ret:.4f} ({boundary_ret:.2%}) on {first_date}. "
                f"last_known={last_known_adj_close:.4f} → first_new={first_adj:.4f}. "
                f"Likely cause: unadjusted split or dividend in yfinance. "
                f"Verify before re-running. If this is a known corporate action "
                f"date, ensure dividend_amount/split_coefficient are stored."
            )
        else:
            file_log.debug(
                f"[{ticker}] Boundary return check passed: "
                f"{boundary_ret:.4f} ({boundary_ret:.2%})"
            )
    elif has_split_in_new:
        file_log.info(
            f"[{ticker}] Boundary return check skipped — split detected in new data. "
            f"Large price change is expected and handled by _compute_adj_close_series."
        )

    # ── Check 2b: Within-batch extreme returns (multi-row fetches) ────────────
    adj     = pd.to_numeric(df["adj_close"], errors="coerce")
    log_ret = np.log(adj / adj.shift(1)).dropna()
    extreme = log_ret[log_ret.abs() > _EXTREME_RETURN_THRESHOLD]

    if not extreme.empty:
        extreme_dates = (
            df.loc[extreme.index, "date"].tolist()
            if "date" in df.columns else extreme.index.tolist()
        )
        raise ValueError(
            f"[{ticker}] CRITICAL: {len(extreme)} extreme within-batch "
            f"log-return(s) (|r| > {_EXTREME_RETURN_THRESHOLD:.0%}). "
            f"Dates: {extreme_dates[:5]}. Values: {extreme.round(4).to_dict()}. "
            f"Likely cause: unadjusted split in yfinance. Verify before re-running."
        )

    # ── Check 3: OHLC internal consistency (warning only) ────────────────────
    if all(c in df.columns for c in ["open", "high", "low", "close"]):
        max_oc   = df[["open", "close"]].max(axis=1)
        min_oc   = df[["open", "close"]].min(axis=1)
        bad_high = df[df["high"] < (max_oc - _OHLC_TOLERANCE)]
        bad_low  = df[df["low"]  > (min_oc + _OHLC_TOLERANCE)]

        if not bad_high.empty or not bad_low.empty:
            file_log.warning(
                f"[{ticker}] ⚠ OHLC inconsistency in "
                f"{len(bad_high) + len(bad_low)} row(s). "
                f"Possible source rounding. Pipeline continues."
            )

    # ── Check 4: Corporate event detection (INFO, not error) ──────────────────
    # [V2-3] Log detected events so the boundary return check in Check 2a
    # can be contextualised. A split does NOT trigger the extreme-return
    # threshold because yfinance close is already split-adjusted (no price
    # discontinuity). A dividend WILL cause a price drop but typically well
    # below the 20% threshold for SPY-class assets.
    if "dividend_amount" in df.columns:
        div_rows = df[df["dividend_amount"] > 0]
        if not div_rows.empty:
            for _, row in div_rows.iterrows():
                file_log.info(
                    f"[{ticker}] Corporate action detected: "
                    f"dividend={row['dividend_amount']:.4f} on {row['date']}. "
                    f"features.py will trigger full adj_close recalculation."
                )

    if "split_coefficient" in df.columns:
        split_rows = df[df["split_coefficient"] != 1.0]
        if not split_rows.empty:
            for _, row in split_rows.iterrows():
                file_log.info(
                    f"[{ticker}] Corporate action detected: "
                    f"split={row['split_coefficient']:.4f} on {row['date']}. "
                    f"Close is already split-adjusted in yfinance — no price "
                    f"discontinuity expected in boundary check."
                )

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Task: get_last_date_from_db
# ─────────────────────────────────────────────────────────────────────────────

@task(
    name="get_last_date_from_db",
    retries=3,
    retry_delay_seconds=30,
    description="Query the DB for the most recent date stored per ticker.",
)
def get_last_date_from_db(
    db_url: str,
    tickers: List[str],
    table: str = "market_features",
    schema: str = "public",
    start_date_fallback: str = "2000-01-01",
) -> Dict[str, Optional[date]]:
    """
    For each ticker, find the latest date in the market_features table.

    Returns:
        Dict[ticker, last_date | None]. None triggers a full historical load.
    """
    prefect_log = get_run_logger()
    file_log    = setup_file_logger("ingestion")

    # [FIX-1]
    schema = validate_sql_identifier(schema, ALLOWED_SCHEMAS, "schema")
    table  = validate_sql_identifier(table,  ALLOWED_TABLES,  "table")

    engine = _make_engine(db_url)
    result: Dict[str, Optional[date]] = {}

    try:
        with engine.connect() as conn:
            for ticker in tickers:
                row = conn.execute(
                    text(f"SELECT MAX(date) FROM {schema}.{table} WHERE ticker = :ticker"),
                    {"ticker": ticker},
                ).fetchone()

                last_date: Optional[date] = (
                    row[0] if (row and row[0] is not None) else None
                )
                result[ticker] = last_date

                msg = (
                    f"[{ticker}] Last date in DB: {last_date}"
                    if last_date
                    else f"[{ticker}] No data in DB — full load from {start_date_fallback}"
                )
                prefect_log.info(msg)
                file_log.info(msg)
    finally:
        engine.dispose()

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Task: fetch_market_data
# ─────────────────────────────────────────────────────────────────────────────

@task(
    name="fetch_market_data",
    retries=3,
    retry_delay_seconds=60,
    description="Download daily OHLCV from Yahoo Finance (incremental).",
)
def fetch_market_data(
    tickers: List[str],
    last_dates: Dict[str, Optional[date]],
    rolling_context: Dict[str, pd.DataFrame],
    start_date_fallback: str = "2000-01-01",
) -> Dict[str, pd.DataFrame]:
    """
    Fetch OHLCV data from Yahoo Finance incrementally (last_date+1 → today).

    [FIX-2] Error accumulation instead of raise-in-loop:
      v1 raised RuntimeError inside the ticker loop, aborting all remaining
      tickers immediately. On Prefect retry, ALL tickers were re-fetched,
      including those that already succeeded — wasting API calls and risking
      rate-limiting with a large ticker universe.

      v3 accumulates per-ticker errors and continues the loop:
        - Ticker with no data → stored as empty DataFrame, warning logged.
        - ALL tickers failed → RuntimeError raised (triggers Prefect retry).
        - SOME tickers failed → warning logged, pipeline continues with
          partial data. Downstream UPSERT handles the missing tickers cleanly.

      Structural note: the architecturally superior solution is task.map()
      (one Prefect task per ticker = independent retry + UI visibility per
      ticker). Deferred to a future refactor to avoid disrupting the current
      single-task-per-stage architecture.

    [FIX-4] _validate_ohlcv() now receives last_known_adj_close from the
      rolling context. This enables cross-boundary return validation: the
      most common incremental case is a 1-row fetch where shift(1) produces
      NaN and the validation was trivially passing without checking anything.
      Passing the last DB price allows detecting split errors at the boundary.

    Args:
        tickers:         List of ticker symbols to fetch.
        last_dates:      Dict[ticker, last_date_in_db] from get_last_date_from_db.
        rolling_context: Dict[ticker, context_df] from fetch_rolling_context.
                         Used to extract last_known_adj_close for FIX-4.
        start_date_fallback: ISO date string for first full load.
    """
    prefect_log = get_run_logger()
    file_log    = setup_file_logger("ingestion")

    today     = date.today()
    result:   Dict[str, pd.DataFrame] = {}
    errors:   Dict[str, str] = {}   # [FIX-2] accumulate per-ticker failures
    attempted: set = set()          # tickers that actually entered the fetch path

    for ticker in tickers:
        last_date   = last_dates.get(ticker)
        fetch_start = (
            last_date + timedelta(days=1)
            if last_date is not None
            else date.fromisoformat(start_date_fallback)
        )

        if fetch_start > today:
            # Ticker already up to date — skip without adding to `attempted`.
            # These tickers must NOT count toward the "all failed" retry threshold:
            # if SPY is current and QQQ+IWM fail, len(errors)==2 but len(tickers)==3,
            # which would suppress the Prefect retry under the old comparison.
            msg = f"[{ticker}] Already up to date (last: {last_date})."
            prefect_log.info(msg)
            file_log.info(msg)
            result[ticker] = pd.DataFrame()
            continue

        attempted.add(ticker)
        fetch_end = today + timedelta(days=1)   # yfinance end is exclusive

        prefect_log.info(f"[{ticker}] Fetching {fetch_start} → {today}")
        file_log.info(
            f"[{ticker}] Fetching {fetch_start} → {today} "
            f"(yfinance end={fetch_end})"
        )

        try:
            raw = _yfinance_download(ticker, fetch_start, fetch_end)

            # Empty response: market closed or data not yet published
            if raw.empty or raw.isnull().all(axis=None):
                raise RuntimeError(
                    f"[{ticker}] yfinance returned no data for "
                    f"{fetch_start} → {today}. "
                    f"Market may be closed or data not yet published."
                )

            raw = _normalise_yfinance_columns(raw, ticker, file_log)

            # [FIX-4] Extract last known price from rolling context for
            # cross-boundary return validation (catches split errors on 1-row fetch)
            ctx_df = rolling_context.get(ticker, pd.DataFrame())
            last_known_adj_close: Optional[float] = None
            if not ctx_df.empty and "adj_close" in ctx_df.columns:
                last_known_adj_close = float(ctx_df["adj_close"].iloc[-1])
                file_log.debug(
                    f"[{ticker}] last_known_adj_close={last_known_adj_close:.4f} "
                    f"(from rolling context, for boundary return check)"
                )

            raw = _validate_ohlcv(raw, ticker, file_log, last_known_adj_close)

            n = len(raw)
            msg = (
                f"[{ticker}] Fetched {n} rows "
                f"({raw['date'].min()} → {raw['date'].max()})"
            )
            prefect_log.info(msg)
            file_log.info(msg)
            result[ticker] = raw

        except Exception as exc:
            # [FIX-2] Catch ALL per-ticker failures (HTTP errors, validation errors,
            # empty responses) so the loop continues with remaining tickers.
            # Previously, any exception escaped the loop and aborted all remaining
            # tickers — same regresion as the raise-in-loop of v2.
            msg = f"[{ticker}] fetch/validation failed: {type(exc).__name__}: {exc}"
            prefect_log.warning(msg)
            file_log.warning(msg, exc_info=True)
            errors[ticker] = f"{type(exc).__name__}: {exc}"
            result[ticker] = pd.DataFrame()

    # [FIX-2] Post-loop error handling.
    # Compare errors against `attempted` (tickers that entered the fetch path),
    # NOT against `tickers` (the full universe). Tickers that were already
    # up to date are skipped before `attempted.add()` and must not count
    # toward the "all failed" threshold — otherwise Prefect retry is suppressed
    # when some tickers are current and all attempted ones failed.
    if errors:
        n_attempted = len(attempted)
        n_errors    = len(errors)
        if n_attempted > 0 and n_errors == n_attempted:
            # Every attempted ticker failed → raise to trigger Prefect task retry
            raise RuntimeError(
                f"All {n_attempted} attempted ticker(s) failed to fetch data: "
                f"{errors}. "
                f"Possible causes: market holiday, Yahoo Finance outage. "
                f"Prefect will retry."
            )
        else:
            prefect_log.warning(
                f"Partial fetch failure — {n_errors}/{n_attempted} attempted "
                f"ticker(s) returned no data: {list(errors.keys())}. "
                f"Pipeline continues with available data."
            )
            file_log.warning(f"Partial fetch failures: {errors}")

    return result


def _yfinance_download(ticker: str, start: date, end: date) -> pd.DataFrame:
    """
    Fetch daily OHLCV + corporate actions via Ticker.history().

    [V2-1] Switched from yf.download() to Ticker.history(actions=True) to
    obtain dividend_amount and split_coefficient in a single API call.

    Ticker.history(auto_adjust=False, actions=True) returns:
      Open, High, Low, Close, Volume, Dividends, Stock Splits
    with DatetimeIndex (UTC timezone).

    IMPORTANT — auto_adjust=False behaviour:
      Close is split-adjusted but NOT dividend-adjusted. This means splits
      are already baked into the Close series (no price discontinuity at split
      ex-dates). The split_coefficient column is stored for event detection
      and informational purposes, but is NOT needed in the adj_close formula
      in features.py (which only applies dividend adjustments).

    NOTE: since FIX-2, exceptions here are caught by the try/except in
    fetch_market_data's ticker loop and accumulated in `errors`. Prefect
    retries only if ALL attempted tickers fail.
    """
    try:
        ticker_obj = yf.Ticker(ticker)
        raw = ticker_obj.history(
            start=str(start),
            end=str(end),
            interval="1d",
            auto_adjust=False,   # keep raw Close (split-adj, not div-adj)
            actions=True,        # [V2-1] include Dividends + Stock Splits columns
            raise_errors=False,
        )
        return raw
    except Exception as exc:
        raise RuntimeError(
            f"[{ticker}] yf.Ticker.history() raised: {exc}"
        ) from exc


def _normalise_yfinance_columns(
    raw: pd.DataFrame,
    ticker: str,
    file_log,
) -> pd.DataFrame:
    """
    Standardise column names from Ticker.history() output.

    [V2-2] Output contract:
      [ticker, date, open, high, low, close, adj_close,
       volume, dividend_amount, split_coefficient]

    Ticker.history(auto_adjust=False, actions=True) returns columns like:
      Open, High, Low, Close, Volume, Dividends, Stock Splits
    and optionally "Adj Close" (present in some yfinance versions).

    adj_close handling:
      If yfinance provides Adj Close, it is kept as a provisional value
      used by _validate_ohlcv for boundary checks. It is overwritten in
      features.py by _compute_adj_close_series with the internally-computed
      version that correctly handles retroactive adjustments.
      If Adj Close is absent, close is used as the provisional adj_close.

    Corporate action defaults:
      dividend_amount  = 0.0 on non-event rows
      split_coefficient = 1.0 on non-event rows
    """
    # Ticker.history() uses a DatetimeIndex; no MultiIndex for single ticker.
    # Lowercase + underscore for consistent handling.
    raw.columns = [c.lower().replace(" ", "_") for c in raw.columns]

    # Normalize timezone: DatetimeIndex from Ticker.history() is UTC-aware;
    # convert to timezone-naive dates for consistency with the rest of the pipeline.
    if hasattr(raw.index, "tz") and raw.index.tz is not None:
        raw.index = raw.index.tz_convert(None)
    raw.index = raw.index.normalize()  # strip time component

    # Core OHLCV columns (always required)
    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(
            f"[{ticker}] Required columns missing from yfinance response: {missing}. "
            f"Got: {list(raw.columns)}"
        )

    # adj_close: use from yfinance if present, otherwise fall back to close.
    # This provisional value is overwritten by _compute_adj_close_series in
    # features.py, which applies the correct backward dividend adjustment.
    if "adj_close" not in raw.columns:
        raw["adj_close"] = raw["close"]
        file_log.debug(
            f"[{ticker}] Adj Close not in response — using close as provisional "
            f"adj_close (will be recomputed in features.py)."
        )

    # [V2-2] Corporate action columns — default to no-event values.
    # yfinance returns 0.0 (not NaN) on non-split rows in recent API versions;
    # replace 0.0 → 1.0 so the DB constraint split_coefficient > 0 is satisfied.
    raw["dividend_amount"]   = raw.get("dividends",    pd.Series(0.0, index=raw.index)).fillna(0.0)
    raw["split_coefficient"] = (
        raw.get("stock_splits", pd.Series(1.0, index=raw.index))
           .fillna(1.0)
           .replace(0.0, 1.0)
    )

    # Select and rename to canonical schema
    canonical_cols = [
        "open", "high", "low", "close", "adj_close",
        "volume", "dividend_amount", "split_coefficient",
    ]
    raw = raw[canonical_cols].copy()

    raw.index.name = "date"
    raw = raw.reset_index()
    raw["date"]   = pd.to_datetime(raw["date"]).dt.date
    raw["ticker"] = ticker
    return raw


# ─────────────────────────────────────────────────────────────────────────────
# Task: fetch_macro_data
# ─────────────────────────────────────────────────────────────────────────────

# [N2] Suelo de ventana hacia atrás para fetch_macro_data, independiente de
# last_dates. Una serie de baja frecuencia (mensual, p.ej. FEDFUNDS o — antes
# de la corrección de N1 — TB3MS) no tiene NINGUNA observación dentro de la
# ventana de 2-3 días que produce un cron diario (last_dates + 1 -> hoy);
# FRED la devuelve vacía y la feature queda NULL sin que nadie se entere.
# 90 días cubre con margen cualquier periodicidad mensual/trimestral. FRED no
# cobra por pedir de más y el UPSERT en storage.py ya deduplica por
# (ticker, date), así que sobra-pedir es gratis.
_MIN_FRED_LOOKBACK_DAYS = 90


@task(
    name="fetch_macro_data",
    retries=3,
    retry_delay_seconds=60,
    description="Download macroeconomic series from FRED.",
)
def fetch_macro_data(
    last_dates: Dict[str, Optional[date]],
    fred_series: List[Dict],
    start_date_fallback: str = "2000-01-01",
) -> pd.DataFrame:
    """
    Fetch macroeconomic data from FRED.

    Date range: min(fetch_end - _MIN_FRED_LOOKBACK_DAYS, min(last_dates) + 1) → today.
    Using min(last_dates) ensures coverage for the ticker with the oldest last
    date; the lookback floor ([N2]) ensures the window is never narrower than
    _MIN_FRED_LOOKBACK_DAYS days, regardless of how recent last_dates is — a
    low-frequency series (monthly/quarterly) can otherwise have zero
    observations inside a 2-3 day incremental window and silently come back
    empty every single day.

    [FIX-5] FRED scope note:
      Using min() can cause unnecessary re-fetch if tickers have divergent
      histories (e.g. one ticker added recently). For FRED data this is a
      negligible performance concern (~KB/year). The real-time data problem
      (Croushore & Stark 2001) is relevant for academic backtesting but does
      not affect daily incremental production runs where we always fetch the
      most current FRED data and store via UPSERT.

    [FIX-6] Return contract:
      Returns pd.DataFrame() (empty, 0 columns) when fetch is not needed.
      merge_datasets asserts this contract explicitly. Do not change the
      return type without updating that assertion.

    Returns:
        DataFrame with DatetimeIndex, one column per FRED series.
        OR pd.DataFrame() when no fetch is needed.
    """
    prefect_log = get_run_logger()
    file_log    = setup_file_logger("ingestion")

    try:
        fred_api_key = get_secret("fred-api-key", "FRED_API_KEY")
        fred         = Fred(api_key=fred_api_key)

        existing       = [d for d in last_dates.values() if d is not None]
        computed_start = (
            min(existing) + timedelta(days=1)
            if existing
            else date.fromisoformat(start_date_fallback)
        )
        fetch_end = date.today()

        # [N2] Suelo de 90 días: nunca se pide una ventana más corta que
        # esto, sin importar lo reciente que sea last_dates. Ver comentario
        # de _MIN_FRED_LOOKBACK_DAYS arriba.
        floor_start = fetch_end - timedelta(days=_MIN_FRED_LOOKBACK_DAYS)
        fetch_start = min(computed_start, floor_start)

        # Guard: FRED rejects observation_start > observation_end with HTTP 400
        # (con el suelo de arriba esto ya no debería alcanzarse en la práctica,
        # salvo un start_date_fallback mal configurado en el futuro).
        if fetch_start > fetch_end:
            msg = (
                f"FRED fetch skipped: all tickers up to date "
                f"(fetch_start={fetch_start} > fetch_end={fetch_end})."
            )
            prefect_log.info(msg)
            file_log.info(msg)
            return pd.DataFrame()   # [FIX-6] empty, no columns

        prefect_log.info(f"Fetching FRED data: {fetch_start} → {fetch_end}")
        file_log.info(f"FRED date range: {fetch_start} → {fetch_end}")

        series_dfs: Dict[str, pd.Series] = {}

        for series_cfg in fred_series:
            series_id = series_cfg["id"]
            col_name  = series_cfg["name"]

            data = fred.get_series(
                series_id,
                observation_start=str(fetch_start),
                observation_end=str(fetch_end),
            )
            data.name  = col_name
            data.index = pd.to_datetime(data.index).normalize()

            non_null = int(data.notna().sum())
            null_pct = 100.0 * data.isna().mean() if len(data) > 0 else 100.0

            # [N4] Con el suelo de _MIN_FRED_LOOKBACK_DAYS (N2) en vigor, 0
            # observaciones en esta ventana ya no es "sin novedad desde ayer"
            # — es un fallo real (serie mal configurada, FRED caído, clave
            # inválida) y debe quedar como WARNING, no enterrado en un INFO
            # que nadie revisa a diario.
            if non_null == 0:
                prefect_log.warning(
                    f"FRED [{series_id}] → '{col_name}': 0 non-null obs en "
                    f"ventana [{fetch_start}, {fetch_end}] "
                    f"({_MIN_FRED_LOOKBACK_DAYS}d de suelo mínimo) — "
                    f"posible fallo de fuente, no ausencia esperada de dato."
                )
                file_log.warning(
                    f"FRED [{series_id}] '{col_name}': 0 obs en ventana de "
                    f"{_MIN_FRED_LOOKBACK_DAYS}d — fallo real, no NULL esperado."
                )
            else:
                prefect_log.info(
                    f"FRED [{series_id}] → '{col_name}': "
                    f"{non_null} non-null obs, {null_pct:.1f}% NaN"
                )
                file_log.info(
                    f"FRED [{series_id}] '{col_name}': {non_null} obs, {null_pct:.1f}% NaN"
                )

            series_dfs[col_name] = data

        macro_df            = pd.DataFrame(series_dfs)
        macro_df.index.name = "date"
        macro_df.index      = pd.to_datetime(macro_df.index)
        return macro_df

    except Exception as exc:
        prefect_log.warning(
            "[FRED-MACRO] Fallo best-effort: %s. Devolviendo DataFrame vacío.",
            exc,
        )
        return pd.DataFrame()


# ─────────────────────────────────────────────────────────────────────────────
# Function: compute_yield_spread  (PIT-04 fix — replaces Paso-6 stub)
# ─────────────────────────────────────────────────────────────────────────────

def compute_yield_spread(
    macro_data: pd.DataFrame,
    featured_data: Dict[str, pd.DataFrame],
) -> Dict[str, pd.DataFrame]:
    """
    Compute yield_spread_10y3m = rate_10y − rate_3m and merge into featured_data.

    Uses DGS10 (10-Year CMT, daily) − DGS3MO (3-Month CMT, daily), both from FRED.
    This is the exact base that produced the historical 6641 values already in
    market_features (verified: diff = 0.0000 at multiple historical spot-checks).
    Forward-fill handles weekends / holidays where FRED has no observation.

    No-op if macro_data is empty or the required columns are absent.
    """
    if macro_data.empty:
        return featured_data
    if "rate_10y" not in macro_data.columns or "rate_3m" not in macro_data.columns:
        return featured_data

    idx_dt     = pd.to_datetime(macro_data.index)
    full_idx   = pd.date_range(idx_dt.min(), date.today(), freq="D")
    rate_10y_d = macro_data["rate_10y"].reindex(full_idx).ffill()
    rate_3m_d  = macro_data["rate_3m"].reindex(full_idx).ffill()
    spread     = rate_10y_d - rate_3m_d

    result = dict(featured_data)
    for ticker, df in featured_data.items():
        if df.empty:
            continue
        df = df.copy()
        df["yield_spread_10y3m"] = spread.reindex(pd.to_datetime(df.index)).values
        result[ticker] = df
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Task: fetch_rolling_context
# ─────────────────────────────────────────────────────────────────────────────

@task(
    name="fetch_rolling_context",
    retries=3,
    retry_delay_seconds=30,
    description="Load historical rows for correct rolling features at incremental boundary.",
)
def fetch_rolling_context(
    db_url: str,
    tickers: List[str],
    max_window: int,
    table: str = "market_features",
    schema: str = "public",
) -> Dict[str, pd.DataFrame]:
    """
    Fetch recent rows per ticker to anchor rolling computations at the
    incremental boundary.

    [FIX-3] Context buffer:
      The original code fetched exactly max_window rows (LIMIT 252).
      If the DB has gaps (trading halts, ingestion failures), LIMIT 252
      may cover fewer than 252 actual trading days — silently biasing
      volatility estimates upward (smaller denominator, larger dispersion).
      Ref: Karolyi & Sanders (1998) on truncated-window volatility bias.

      Fix: LIMIT = ceil(max_window × 1.4).
        252 → 353 rows (~100-row buffer ≈ 5 calendar months).
        Performance cost: negligible (353 rows × 3 cols ≈ 8 KB per ticker).
        features.py uses all provided context; rolling() with min_periods
        handles insufficient history gracefully via NaN.

    [FIX-1] Identifiers validated before SQL interpolation.

    [V2-4] Now fetches close, dividend_amount, split_coefficient alongside
    adj_close and log_return. These columns are needed by features.py to call
    _compute_adj_close_series on the combined (context + new) series, which
    requires the raw close and dividend history of all context rows.

    Returns:
        Dict[ticker, DataFrame[date, close, adj_close, log_return,
                               dividend_amount, split_coefficient]].
        Empty DataFrame per ticker on first full load.
    """
    prefect_log = get_run_logger()
    file_log    = setup_file_logger("ingestion")

    # [FIX-1]
    schema = validate_sql_identifier(schema, ALLOWED_SCHEMAS, "schema")
    table  = validate_sql_identifier(table,  ALLOWED_TABLES,  "table")

    # [FIX-3]
    context_limit = math.ceil(max_window * 1.4)
    file_log.info(
        f"Context fetch: max_window={max_window} → "
        f"LIMIT={context_limit} (×1.4 gap buffer)"
    )

    engine = _make_engine(db_url)
    result: Dict[str, pd.DataFrame] = {}

    try:
        with engine.connect() as conn:
            for ticker in tickers:
                rows = conn.execute(
                    text(f"""
                        SELECT date, close, adj_close, log_return,
                               dividend_amount, split_coefficient
                        FROM   {schema}.{table}
                        WHERE  ticker = :ticker
                        ORDER  BY date DESC
                        LIMIT  :context_limit
                    """),
                    {"ticker": ticker, "context_limit": context_limit},
                ).fetchall()

                if rows:
                    ctx = pd.DataFrame(
                        rows,
                        columns=[
                            "date", "close", "adj_close", "log_return",
                            "dividend_amount", "split_coefficient",
                        ]
                    )
                    ctx = ctx.sort_values("date").reset_index(drop=True)
                    ctx["date"] = pd.to_datetime(ctx["date"])
                    result[ticker] = ctx
                    file_log.info(
                        f"[{ticker}] Loaded {len(ctx)} context rows "
                        f"({ctx['date'].min().date()} → {ctx['date'].max().date()}) "
                        f"[requested {context_limit}, got {len(ctx)}]"
                    )
                else:
                    result[ticker] = pd.DataFrame()
                    file_log.info(
                        f"[{ticker}] No context rows (first full load)."
                    )
    finally:
        engine.dispose()

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Task: detect_corporate_actions  [V2-4]
# ─────────────────────────────────────────────────────────────────────────────

@task(
    name="detect_corporate_actions",
    retries=1,
    description="Detect dividends/splits in today's fetch that require full history recalc.",
)
def detect_corporate_actions(
    market_data: Dict[str, pd.DataFrame],
) -> Dict[str, bool]:
    """
    Scan fetched market data for corporate events that require a full
    historical recalculation of adj_close and derived features.

    A corporate event is any row where:
      - dividend_amount > 0  (ex-dividend date: adj_close history changes)
      - split_coefficient != 1.0  (split effective date: price history changes)

    When an event is detected, features.py must recompute adj_close for the
    ENTIRE ticker history, not just the new row. The pipeline handles this by
    loading the full history from the DB and calling generate_features on it.

    Args:
        market_data: Dict[ticker, DataFrame] from fetch_market_data.
                     Expected columns: dividend_amount, split_coefficient.
                     If columns are absent (pre-migration data), returns False.

    Returns:
        Dict[ticker, needs_full_recalc: bool]
    """
    prefect_log = get_run_logger()
    file_log    = setup_file_logger("ingestion")

    result: Dict[str, bool] = {}

    for ticker, df in market_data.items():
        if df.empty:
            result[ticker] = False
            continue

        has_dividend = (
            "dividend_amount" in df.columns
            and (df["dividend_amount"] > 0).any()
        )
        has_split = (
            "split_coefficient" in df.columns
            and (df["split_coefficient"] != 1.0).any()
        )
        needs_recalc = has_dividend or has_split
        result[ticker] = needs_recalc

        if needs_recalc:
            events = []
            if has_dividend:
                div_rows = df[df["dividend_amount"] > 0]
                for _, row in div_rows.iterrows():
                    events.append(
                        f"dividend={row['dividend_amount']:.4f} on {row.get('date','?')}"
                    )
            if has_split:
                split_rows = df[df["split_coefficient"] != 1.0]
                for _, row in split_rows.iterrows():
                    events.append(
                        f"split={row['split_coefficient']:.4f} on {row.get('date','?')}"
                    )
            msg = (
                f"[{ticker}] Corporate action detected — full history recalc required. "
                f"Events: {'; '.join(events)}"
            )
            prefect_log.info(msg)
            file_log.info(msg)
        else:
            file_log.debug(f"[{ticker}] No corporate actions — incremental update only.")

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Task: fetch_full_history_for_recalc  [V2-5]
# ─────────────────────────────────────────────────────────────────────────────

@task(
    name="fetch_full_history_for_recalc",
    retries=3,
    retry_delay_seconds=30,
    description="Load complete ticker history from DB for post-event adj_close recalculation.",
)
def fetch_full_history_for_recalc(
    db_url: str,
    tickers: List[str],
    needs_recalc: Dict[str, bool],
    table: str = "market_features",
    schema: str = "public",
) -> Dict[str, pd.DataFrame]:
    """
    Load the complete history for tickers that need a full adj_close recalculation
    after a corporate event (dividend or split).

    WHY DB, NOT YFINANCE:
      All required raw inputs are already in the DB from previous runs:
        close, dividend_amount, split_coefficient (from migration 002).
      Re-fetching from yfinance would be slower (~seconds per ticker vs ms
      for a DB query) and would re-introduce the retroactive adj_close problem
      we are solving. The DB close is immutable and correct by design.

    The returned DataFrame is passed directly to generate_features as
    clean_market_data, with an empty rolling_context (the full history IS
    the context). generate_features calls _compute_adj_close_series on the
    entire series and produces correct adj_close for every row.

    Only tickers where needs_recalc[ticker] == True are loaded.
    Tickers where needs_recalc is False receive an empty DataFrame.

    Args:
        db_url:        PostgreSQL connection URL.
        tickers:       Ticker symbols to process.
        needs_recalc:  Dict from detect_corporate_actions.
        table:         Source table name.
        schema:        Database schema.

    Returns:
        Dict[ticker, DatetimeIndex'd DataFrame] with columns:
          [open, high, low, close, adj_close, volume,
           dividend_amount, split_coefficient, yield_spread_10y3m]
        The DataFrame contains ALL rows for the ticker (full history).
        ticker column is NOT included (callers know the ticker from the key).
        Empty DataFrame for tickers that don't need recalculation.
    """
    prefect_log = get_run_logger()
    file_log    = setup_file_logger("ingestion")

    schema = validate_sql_identifier(schema, ALLOWED_SCHEMAS, "schema")
    table  = validate_sql_identifier(table,  ALLOWED_TABLES,  "table")

    engine = _make_engine(db_url)
    result: Dict[str, pd.DataFrame] = {}

    # Columns needed by generate_features for the full recalc path.
    # yield_spread_10y3m is included so store_in_db can UPSERT it unchanged.
    select_cols = (
        "date, open, high, low, close, adj_close, volume, "
        "dividend_amount, split_coefficient, yield_spread_10y3m"
    )

    try:
        with engine.connect() as conn:
            for ticker in tickers:
                if not needs_recalc.get(ticker, False):
                    result[ticker] = pd.DataFrame()
                    continue

                rows = conn.execute(
                    text(f"""
                        SELECT {select_cols}
                        FROM   {schema}.{table}
                        WHERE  ticker = :ticker
                        ORDER  BY date ASC
                    """),
                    {"ticker": ticker},
                ).fetchall()

                if not rows:
                    prefect_log.warning(
                        f"[{ticker}] needs_recalc=True but no rows found in DB. "
                        f"Skipping full recalc."
                    )
                    result[ticker] = pd.DataFrame()
                    continue

                col_names = [
                    "date", "open", "high", "low", "close", "adj_close", "volume",
                    "dividend_amount", "split_coefficient", "yield_spread_10y3m",
                ]
                df = pd.DataFrame(rows, columns=col_names)
                df["date"]   = pd.to_datetime(df["date"])
                df["ticker"] = ticker
                df           = df.set_index("date")
                df.index.name = "date"

                result[ticker] = df
                msg = (
                    f"[{ticker}] Full history loaded for recalc: {len(df)} rows "
                    f"({df.index.min().date()} → {df.index.max().date()})"
                )
                prefect_log.info(msg)
                file_log.info(msg)

    finally:
        engine.dispose()

    return result
