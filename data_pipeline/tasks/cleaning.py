"""
cleaning.py — Data cleaning task.

Design principles:
  1. No global statistics: no mean/std-based imputation that would introduce
     look-ahead bias. Every transformation uses only local or forward values.

  2. Conservative gap filling: forward-fill is capped at 1 trading day.
     Longer gaps indicate genuine missing data and must be investigated
     manually. Silently filling multi-day gaps would introduce survivorship
     bias (the ticker was still trading when it wasn't).

  3. Type safety: explicit dtype enforcement prevents silent float→object
     coercions in downstream numpy operations.

  4. Output contract: all downstream tasks receive a date-indexed DataFrame
     with a DatetimeIndex, float64 prices, and int64 volume.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from prefect import get_run_logger, task

from data_pipeline.tasks.utils import setup_file_logger


@task(
    name="clean_data",
    retries=1,
    description="Normalise dtypes, sort, and conservatively fill minor gaps.",
)
def clean_data(
    market_data: Dict[str, pd.DataFrame],
    validation_report: Dict[str, dict],
) -> Dict[str, pd.DataFrame]:
    """
    Clean raw market data for each ticker.

    Operations (in order):
      1. Skip tickers flagged as "skipped" in the validation report.
      2. Sort ascending by date.
      3. Convert 'date' column to DatetimeIndex.
      4. Forward-fill OHLCV for at most 1 row (minor tick gaps only).
         Post-ffill OHLC consistency check: warns if ffill introduced
         physically impossible relationships (e.g. high < open).
      5. Drop rows where adj_close is still NaN after fill (irrecoverable).
         NOTE: in normal pipeline execution this step is unreachable because
         validate_raw_data raises a CRITICAL ValidationError upstream if
         adj_close contains any NaN. It is retained as a defence-in-depth
         guard for direct calls to clean_data outside the standard flow.
      6. Enforce float64 for price columns, int64 for volume.
         Volume coercion warnings are logged before substituting 0 for any
         non-numeric values, to distinguish data errors from genuine trading halts.

    Step numbers in the docstring match the ── Step N: comments in the code body.

    Args:
        market_data: Dict[ticker, raw DataFrame] from fetch_market_data.
        validation_report: Structured dict from validate_raw_data.

    Returns:
        Dict[ticker, cleaned DataFrame] with DatetimeIndex on 'date'.
    """
    prefect_log = get_run_logger()
    file_log    = setup_file_logger("cleaning")

    cleaned: Dict[str, pd.DataFrame] = {}

    for ticker, df in market_data.items():

        # ── Pass-through for empty / skipped tickers ───────────────────────────
        report_entry = validation_report.get(ticker, {})
        if df.empty or report_entry.get("status") == "skipped":
            cleaned[ticker] = df
            file_log.info(f"[{ticker}] Cleaning skipped (empty or already up to date).")
            continue

        n_raw = len(df)
        df    = df.copy()

        # ── Step 1: Sort ascending by date ─────────────────────────────────────
        df = df.sort_values("date").reset_index(drop=True)

        # ── Step 2: Convert date column → DatetimeIndex ────────────────────────
        df["date"] = pd.to_datetime(df["date"])
        df          = df.set_index("date")
        df.index.name = "date"

        # ── Step 3: Forward-fill OHLCV (max 1 day) ────────────────────────────
        # Rationale: a single NaN in open/high/low/close/volume sometimes appears
        # for ETFs on market-holiday-adjacent dates in yfinance. One-day ffill is
        # the maximum we allow without manual investigation.
        price_vol_cols = ["open", "high", "low", "close", "adj_close", "volume"]
        pre_nans  = df[price_vol_cols].isna().sum().sum()
        df[price_vol_cols] = df[price_vol_cols].ffill(limit=1)
        post_nans = df[price_vol_cols].isna().sum().sum()
        filled    = int(pre_nans - post_nans)

        if filled > 0:
            file_log.info(
                f"[{ticker}] Forward-filled {filled} NaN value(s) in OHLCV (limit=1 day)."
            )

            # [P2] Post-ffill OHLC consistency check.
            # ffill fills columns independently: if high is NaN on day T but
            # open and close are not, high gets day T-1's value, which may be
            # lower than day T's open or close — a physically impossible state.
            # _validate_ohlcv already ran on the pre-cleaning data; this check
            # catches inconsistencies INTRODUCED by ffill itself.
            if all(c in df.columns for c in ["open", "high", "low", "close"]):
                max_oc = df[["open", "close"]].max(axis=1)
                min_oc = df[["open", "close"]].min(axis=1)
                bad_h  = int((df["high"] < max_oc - 1e-4).sum())
                bad_l  = int((df["low"]  > min_oc + 1e-4).sum())
                if bad_h > 0 or bad_l > 0:
                    msg = (
                        f"[{ticker}] ⚠ OHLC inconsistency introduced by ffill: "
                        f"{bad_h} row(s) with high < max(open,close), "
                        f"{bad_l} row(s) with low > min(open,close). "
                        f"The affected high/low values were inherited from the prior "
                        f"day via ffill and do not reflect actual trading. "
                        f"Downstream models using high/low should treat these "
                        f"rows with caution."
                    )
                    prefect_log.warning(msg)
                    file_log.warning(msg)

        # ── Step 4: Drop rows where adj_close is irrecoverably NaN ────────────
        # NOTE: in the standard pipeline this block is unreachable. validate_raw_data
        # raises ValidationError (CRITICAL) on any NaN in adj_close before this task
        # executes. This guard is retained for defence-in-depth: if clean_data is
        # called directly (testing, backfill scripts) the behaviour is still correct.
        n_before_drop = len(df)
        df = df.dropna(subset=["adj_close"])
        n_dropped = n_before_drop - len(df)
        if n_dropped > 0:
            prefect_log.warning(
                f"[{ticker}] Dropped {n_dropped} row(s) with NaN adj_close "
                f"(could not be forward-filled). "
                f"In normal pipeline execution this should never happen — "
                f"validate_raw_data should have raised CRITICAL upstream."
            )
            file_log.warning(
                f"[{ticker}] Dropped {n_dropped} irrecoverable NaN adj_close rows."
            )

        # ── Step 5: Enforce dtypes ─────────────────────────────────────────────
        for col in ["open", "high", "low", "close", "adj_close"]:
            if col in df.columns:
                df[col] = df[col].astype(np.float64)

        if "volume" in df.columns:
            # [P3] Coerce volume to int64. pd.to_numeric(..., errors="coerce")
            # silently converts non-numeric values to NaN; fillna(0) then replaces
            # those NaN with 0. A volume of 0 is indistinguishable from a genuine
            # trading halt unless the substitution is logged explicitly here.
            # Note: validate_raw_data runs BEFORE clean_data, so coercion warnings
            # here indicate a value that appeared numeric to the validator but failed
            # int conversion — a yfinance quirk, not a validation gap.
            # Boolean mask approach: counts positions where the original value
            # was non-null but became NaN after coercion. This is unambiguous
            # regardless of the source dtype (float64, object, Int64, etc.).
            # Arithmetic subtraction of .isna().sum() counts can be negative
            # or wrong if the original series uses nullable integer dtypes.
            original_nulls = df["volume"].isna()
            coerced_vol    = pd.to_numeric(df["volume"], errors="coerce")
            n_coerced      = int((coerced_vol.isna() & ~original_nulls).sum())
            if n_coerced > 0:
                prefect_log.warning(
                    f"[{ticker}] {n_coerced} non-numeric volume value(s) coerced "
                    f"to 0. These are indistinguishable from trading halts in the DB. "
                    f"Verify source data for affected rows."
                )
                file_log.warning(
                    f"[{ticker}] {n_coerced} volume value(s) coerced to 0 "
                    f"(non-numeric → NaN → 0)."
                )
            df["volume"] = coerced_vol.fillna(0).astype(np.int64)

        n_clean = len(df)
        msg = (
            f"[{ticker}] Clean: {n_raw} raw rows → {n_clean} clean rows "
            f"({n_raw - n_clean} dropped)"
        )
        prefect_log.info(msg)
        file_log.info(msg)

        cleaned[ticker] = df

    return cleaned
