#!/usr/bin/env python3
"""
scripts/backfill_adj_close_v2.py
─────────────────────────────────
Backfill dividend_amount and split_coefficient for all existing rows in
market_features after applying migration 002_adj_close_v2.sql.

WHEN TO RUN:
  Once, immediately after applying 002_adj_close_v2.sql.
  Without this backfill, the new columns default to 0 and 1.0, which means
  _compute_adj_close_series will produce adj_close == close for all
  historical rows, losing the dividend adjustment for the full history.

WHAT IT DOES:
  For each ticker in the DB:
    1. Fetches the complete dividend history from yfinance (Ticker.dividends).
    2. Fetches the complete split history from yfinance (Ticker.splits).
    3. UPSERTs dividend_amount and split_coefficient for matching dates.
    4. Leaves rows with no corporate event unchanged (they already have
       the correct defaults: 0 and 1.0).

COST:
  One yfinance Ticker object per ticker (no rate limiting).
  For SPY: ~2 seconds, ~100 event rows out of ~6,600 total rows updated.

USAGE:
  cd ~/TFG/version_final
  source venv/bin/activate

  # Dry run — shows what would be updated without writing to DB
  python scripts/backfill_adj_close_v2.py --dry-run

  # Live run — writes to DB
  python scripts/backfill_adj_close_v2.py

  # Single ticker
  python scripts/backfill_adj_close_v2.py --ticker SPY

AFTER RUNNING:
  Re-run the pipeline with validate_new_only: false to recompute adj_close
  and all derived features using the correct corporate action history:
    python -m data_pipeline.flows.daily_pipeline

  Or use --full-recalc flag (if implemented in daily_pipeline CLI).
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from sqlalchemy import create_engine, text

# ── Path setup: allow running from project root ────────────────────────────────
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from data_pipeline.tasks.utils import load_config, get_secret


# ─────────────────────────────────────────────────────────────────────────────
# Fetch corporate events from yfinance
# ─────────────────────────────────────────────────────────────────────────────

def fetch_events(ticker: str) -> pd.DataFrame:
    """
    Fetch complete dividend and split history for a ticker.

    Returns a DataFrame indexed by date with columns:
      dividend_amount   : cash dividend (0.0 on non-event dates)
      split_coefficient : split ratio (1.0 on non-event dates)

    Only dates with actual events are returned (sparse — not one row per day).
    """
    obj = yf.Ticker(ticker)

    # Dividends: pd.Series with DatetimeIndex, values in USD per share
    divs = obj.dividends
    if divs is not None and not divs.empty:
        divs.index = pd.to_datetime(divs.index).normalize()
        if hasattr(divs.index, 'tz') and divs.index.tz is not None:
            divs.index = divs.index.tz_convert(None)
        divs = divs.rename("dividend_amount")
    else:
        divs = pd.Series(dtype=float, name="dividend_amount")

    # Splits: pd.Series with DatetimeIndex, values are split ratios
    splits = obj.splits
    if splits is not None and not splits.empty:
        splits.index = pd.to_datetime(splits.index).normalize()
        if hasattr(splits.index, 'tz') and splits.index.tz is not None:
            splits.index = splits.index.tz_convert(None)
        # yfinance splits: 0 means no split on that date (filter out)
        splits = splits[splits != 0].rename("split_coefficient")
    else:
        splits = pd.Series(dtype=float, name="split_coefficient")

    # Combine into a single DataFrame (outer join — some dates may have only one)
    df = pd.DataFrame({"dividend_amount": divs, "split_coefficient": splits})
    df["dividend_amount"]   = df["dividend_amount"].fillna(0.0)
    df["split_coefficient"] = df["split_coefficient"].fillna(1.0)
    df.index.name = "date"

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Backfill
# ─────────────────────────────────────────────────────────────────────────────

def backfill_ticker(
    ticker: str,
    engine,
    schema: str,
    table: str,
    dry_run: bool = False,
) -> dict:
    """
    Fetch corporate events for ticker and UPSERT into market_features.

    Returns a summary dict: {ticker, n_dividends, n_splits, n_updated, dry_run}
    """
    print(f"\n[{ticker}] Fetching corporate action history from yfinance...")
    events = fetch_events(ticker)

    if events.empty:
        print(f"[{ticker}] No corporate events found.")
        return {"ticker": ticker, "n_dividends": 0, "n_splits": 0, "n_updated": 0}

    n_divs   = int((events["dividend_amount"] > 0).sum())
    n_splits = int((events["split_coefficient"] != 1.0).sum())
    print(f"[{ticker}] Found {n_divs} dividend dates, {n_splits} split dates.")

    if dry_run:
        print(f"[{ticker}] DRY RUN — no DB writes.")
        if n_divs > 0:
            print(f"  Dividends:")
            for dt, row in events[events["dividend_amount"] > 0].iterrows():
                print(f"    {dt.date()}: ${row['dividend_amount']:.4f}")
        if n_splits > 0:
            print(f"  Splits:")
            for dt, row in events[events["split_coefficient"] != 1.0].iterrows():
                print(f"    {dt.date()}: {row['split_coefficient']:.4f}x")
        return {
            "ticker": ticker,
            "n_dividends": n_divs,
            "n_splits": n_splits,
            "n_updated": 0,
            "dry_run": True,
        }

    # Build update records — only for dates that exist in market_features
    update_sql = text(f"""
        UPDATE {schema}.{table}
        SET
            dividend_amount   = :dividend_amount,
            split_coefficient = :split_coefficient,
            updated_at        = NOW()
        WHERE ticker = :ticker
          AND date   = :event_date
    """)

    n_updated = 0
    with engine.begin() as conn:
        for event_date, row in events.iterrows():
            result = conn.execute(
                update_sql,
                {
                    "ticker":           ticker,
                    "event_date":       event_date.date(),
                    "dividend_amount":  float(row["dividend_amount"]),
                    "split_coefficient": float(row["split_coefficient"]),
                },
            )
            if result.rowcount > 0:
                n_updated += result.rowcount

    print(f"[{ticker}] Updated {n_updated} rows in {schema}.{table}.")
    return {
        "ticker": ticker,
        "n_dividends": n_divs,
        "n_splits": n_splits,
        "n_updated": n_updated,
        "dry_run": False,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backfill dividend_amount and split_coefficient in market_features."
    )
    parser.add_argument(
        "--ticker",
        default=None,
        help="Single ticker to backfill (default: all tickers in settings.yaml).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be updated without writing to the DB.",
    )
    args = parser.parse_args()

    config  = load_config()
    tickers = [args.ticker] if args.ticker else config["pipeline"]["tickers"]
    schema  = config["database"]["schema"]
    table   = config["database"]["table_name"]

    db_url  = get_secret("db-connection-string", "DATABASE_URL")
    engine  = create_engine(db_url, pool_pre_ping=True)

    print("=" * 60)
    print(f"adj_close v2 backfill — {'DRY RUN' if args.dry_run else 'LIVE'}")
    print(f"Tickers: {tickers}")
    print(f"Table  : {schema}.{table}")
    print("=" * 60)

    summaries = []
    for ticker in tickers:
        try:
            s = backfill_ticker(ticker, engine, schema, table, dry_run=args.dry_run)
            summaries.append(s)
        except Exception as exc:
            print(f"[{ticker}] ERROR: {exc}")
            summaries.append({"ticker": ticker, "error": str(exc)})

    engine.dispose()

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for s in summaries:
        if "error" in s:
            print(f"  {s['ticker']}: ERROR — {s['error']}")
        else:
            dr = " (DRY RUN)" if s.get("dry_run") else ""
            print(
                f"  {s['ticker']}: "
                f"{s['n_dividends']} dividend dates, "
                f"{s['n_splits']} split dates, "
                f"{s['n_updated']} rows updated{dr}"
            )

    if not args.dry_run:
        print("\nNext step: re-run the pipeline to recompute adj_close.")
        print("  Set validate_new_only: false in settings.yaml, then:")
        print("  python -m data_pipeline.flows.daily_pipeline")


if __name__ == "__main__":
    main()
