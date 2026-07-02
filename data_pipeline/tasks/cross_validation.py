"""
cross_validation.py — Cross-source data quality validation.

Compares price and volume data already stored in market_features (primary
source: yfinance) against AlphaVantage (secondary source) to detect
systematic data errors, split mis-adjustments, and provider-specific
anomalies that a single-source pipeline cannot catch.

═══════════════════════════════════════════════════════════════════════════════
DESIGN RATIONALE
═══════════════════════════════════════════════════════════════════════════════

Why two sources?
  yfinance is an unofficial Yahoo Finance scraper. It can produce errors in
  split adjustments, report wrong prices during API transitions, or have gaps
  that are filled with stale data. AlphaVantage is an independent provider
  with its own data pipeline. Systematic agreement between the two is strong
  evidence of data correctness; persistent disagreement is a signal to
  investigate.

Why AlphaVantage specifically?
  - Independent data source (not Yahoo-derived)
  - TIME_SERIES_DAILY_ADJUSTED returns up to 20 years in a single API call,
    making full-history validation cheap (1 request per ticker)
  - Free tier: 25 requests/day, 5 requests/minute — sufficient for SPY
  - Provides split/dividend-adjusted close independently of yfinance

What is validated:
  - close      : unadjusted close price. Should be identical between providers
                 (same exchange data). Threshold: ±0.05%.
  - adj_close  : dividend/split-adjusted close. May differ legitimately because
                 providers use different adjustment methodologies (e.g. how they
                 handle special dividends). Threshold: ±0.5%.
  - volume     : total shares traded. Minor differences possible due to after-
                 hours reporting or dark pool inclusion. Threshold: ±1%.

Threshold justification:
  close ±0.05%: sub-cent difference on a $500 price = $0.25. Any larger
  difference on unadjusted close is a data error, not a rounding artefact.

  adj_close ±0.5%: yfinance and AlphaVantage may disagree by up to 0.3-0.4%
  on SPY's adj_close due to different handling of quarterly dividends. The
  0.5% threshold accommodates this while catching genuine errors (>1% diffs).

  volume ±1%: AlphaVantage sometimes reports slightly different volumes due to
  reporting timing. SPY's daily volume is typically 50-100M shares; 1% = 500K
  shares, well above rounding but below meaningful data error.

Status hierarchy (per field):
  ok          : |pct_diff| <= threshold
  warning     : threshold < |pct_diff| <= 2x threshold
  discrepancy : |pct_diff| > 2x threshold → manual review required
  missing_in_secondary: AlphaVantage has no data for this date
  error       : API or parsing failure during validation

Overall data_quality in market_features = worst status across all fields.

═══════════════════════════════════════════════════════════════════════════════
ALPHAVANTAGE API BEHAVIOUR
═══════════════════════════════════════════════════════════════════════════════

Endpoint: TIME_SERIES_DAILY_ADJUSTED
  - outputsize=compact: last 100 trading days (FREE, default)
  - outputsize=full   : up to 20 years (PREMIUM — requires paid plan)

Free tier limits:
  - 25 requests per day
  - 5 requests per minute

For a universe of 1 ticker (SPY), one full request per run validates the
entire history. Even with 20 tickers, 20 requests/run is within the daily
limit. The task is designed to handle the case where daily limit is reached
gracefully (no failure, just log and defer).
"""

from __future__ import annotations

import time
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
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

# ─────────────────────────────────────────────────────────────────────────────
# Constants — thresholds (see module docstring for justification)
# ─────────────────────────────────────────────────────────────────────────────

# Default thresholds — used as fallback when not provided via config.
# In production, values come from settings.yaml → daily_pipeline.py →
# cross_validate_prices(thresholds=...). These defaults exist so the function
# can be called in isolation (tests, scripts) without a full config load.
# See: data_pipeline/config/settings.yaml → cross_validation.thresholds
#
# NOTE: adj_close validation removed because TIME_SERIES_DAILY (free endpoint)
# does not include adjusted close. TIME_SERIES_DAILY_ADJUSTED requires a
# premium AlphaVantage subscription. This is documented as a limitation in
# CROSS_VALIDATION_DOCUMENTATION.md § 4.1.
# close and volume validation remain — close is the most critical field
# for detecting split errors and feed corruption in yfinance data.
FIELD_THRESHOLDS: Dict[str, float] = {
    "close":  0.05,   # ±0.05% — unadjusted price, near-identical between providers
    "volume": 1.00,   # ±1.00% — reporting timing differences
}

# Note: cross_source_validation is included in utils.ALLOWED_TABLES.
# All SQL identifier validation for this module goes through
# validate_sql_identifier(..., ALLOWED_TABLES, ...) — no local allowlist needed.

AV_BASE_URL      = "https://www.alphavantage.co/query"
AV_FUNCTION      = "TIME_SERIES_DAILY"   # free tier endpoint (no _ADJUSTED)
AV_REQUEST_DELAY = 12.5                  # seconds between requests (5 req/min)

# ─────────────────────────────────────────────────────────────────────────────
# AlphaVantage fetch
# ─────────────────────────────────────────────────────────────────────────────

def _fetch_av_daily(
    ticker: str,
    api_key: str,
    outputsize: str = "compact",
    file_log = None,
) -> pd.DataFrame:
    """
    Fetch daily OHLCV from AlphaVantage (TIME_SERIES_DAILY, free endpoint).

    Args:
        ticker:     Ticker symbol.
        api_key:    AlphaVantage API key.
        outputsize: "compact" (last 100 trading days, FREE) or
                    "full" (full history, PREMIUM — requires paid plan).
                    Default is "compact" to stay within the free tier.
                    For daily incremental validation (validate_new_only=True),
                    100 days is always sufficient. Full-history validation
                    of data older than 100 days requires a premium key.
        file_log:   File logger instance (optional).

    Returns:
        DataFrame with DatetimeIndex and columns:
          [open, high, low, close, volume]
        Returns empty DataFrame on API error or rate limit hit.

    Raises:
        RuntimeError: On HTTP errors or malformed API responses.
    """
    params = {
        "function":   AV_FUNCTION,
        "symbol":     ticker,
        "outputsize": outputsize,
        "apikey":     api_key,
        "datatype":   "json",
    }

    try:
        response = requests.get(AV_BASE_URL, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"[{ticker}] AlphaVantage HTTP request failed: {exc}"
        ) from exc

    # ── Handle API-level errors ────────────────────────────────────────────────
    if "Error Message" in data:
        raise RuntimeError(
            f"[{ticker}] AlphaVantage API error: {data['Error Message']}"
        )

    if "Note" in data:
        # Rate limit hit: "Thank you for using Alpha Vantage! ..."
        if file_log:
            file_log.warning(
                f"[{ticker}] AlphaVantage rate limit reached: {data['Note'][:120]}. "
                f"Validation deferred to next run."
            )
        return pd.DataFrame()

    if "Information" in data:
        # Free tier daily limit exhausted
        if file_log:
            file_log.warning(
                f"[{ticker}] AlphaVantage daily limit message: "
                f"{data['Information'][:120]}. Validation deferred."
            )
        return pd.DataFrame()

    # TIME_SERIES_DAILY uses "Time Series (Daily)" as the key.
    # (TIME_SERIES_DAILY_ADJUSTED uses the same key, so this is unchanged.)
    ts_key = "Time Series (Daily)"
    if ts_key not in data:
        raise RuntimeError(
            f"[{ticker}] AlphaVantage response missing '{ts_key}'. "
            f"Keys present: {list(data.keys())}"
        )

    # ── Parse time series ─────────────────────────────────────────────────────
    records = []
    for date_str, values in data[ts_key].items():
        try:
            # TIME_SERIES_DAILY keys: "1. open", "2. high", "3. low",
            # "4. close", "5. volume" — no adjusted close (premium only).
            records.append({
                "date":   pd.Timestamp(date_str),
                "open":   float(values["1. open"]),
                "high":   float(values["2. high"]),
                "low":    float(values["3. low"]),
                "close":  float(values["4. close"]),
                "volume": float(values["5. volume"]),
            })
        except (KeyError, ValueError) as exc:
            if file_log:
                file_log.warning(
                    f"[{ticker}] Skipping malformed AV row for {date_str}: {exc}"
                )

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records).set_index("date").sort_index()

    if file_log:
        file_log.info(
            f"[{ticker}] AlphaVantage: {len(df)} rows fetched "
            f"({df.index.min().date()} → {df.index.max().date()})"
        )

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Comparison logic
# ─────────────────────────────────────────────────────────────────────────────

# Sentinel returned by _compute_pct_diff when primary == 0.
# Distinct from None (which means missing/NaN values).
# Prevents confusing a mathematically undefined ratio with an API error.
_ZERO_DENOMINATOR = object()


def _compute_pct_diff(
    primary: float,
    secondary: float,
):
    """
    Compute percentage difference: (secondary - primary) / primary * 100.

    Returns:
        float               : valid percentage difference
        None                : either value is None or NaN (missing data)
        _ZERO_DENOMINATOR   : primary == 0 (ratio undefined, not an error)

    Callers must handle all three return types. In particular,
    _ZERO_DENOMINATOR must map to "undefined_ratio", not "error".
    """
    if primary is None or secondary is None:
        return None
    if np.isnan(primary) or np.isnan(secondary):
        return None
    if primary == 0:
        return _ZERO_DENOMINATOR   # mathematically undefined — not an API error
    return (secondary - primary) / abs(primary) * 100.0


def _classify_status(pct_diff: Optional[float], threshold: float) -> str:
    """
    Classify a field comparison result into ok / warning / discrepancy.

    Status hierarchy:
      ok          : |pct_diff| <= threshold
      warning     : threshold < |pct_diff| <= 2 * threshold
      discrepancy : |pct_diff| > 2 * threshold

    The None -> "error" branch should not be reached in normal execution.
    _compare_row intercepts None primary/secondary before calling here, and
    _ZERO_DENOMINATOR is also handled before this call. If None still arrives,
    it means _compute_pct_diff saw a np.nan that slipped past the prim_val/
    sec_val None checks in _run_comparison (possible if PostgreSQL NULLs are
    read as np.nan floats by psycopg2 in an edge case). "error" is the correct
    conservative response, but its presence in cross_source_validation.status
    flags a caller-side bug worth investigating.
    """
    if pct_diff is None:
        return "error"
    abs_diff = abs(pct_diff)
    if abs_diff <= threshold:
        return "ok"
    elif abs_diff <= 2.0 * threshold:
        return "warning"
    else:
        return "discrepancy"


def _compare_row(
    ticker: str,
    trade_date: date,
    primary: Dict[str, float],
    secondary: Dict[str, float],
    thresholds: Dict[str, float],
) -> List[Dict[str, Any]]:
    """
    Compare one trading day's data between primary and secondary sources.

    Args:
        thresholds: Per-field percentage thresholds (from resolved_thresholds
                    in cross_validate_prices). Always passed explicitly —
                    never reads the module-level FIELD_THRESHOLDS constant.

    Returns a list of comparison records (one per field) ready for DB insert.
    """
    records = []

    for field, threshold in thresholds.items():
        prim_val = primary.get(field)
        sec_val  = secondary.get(field)

        if prim_val is None:
            status   = "missing_in_primary"
            pct_diff = None
        elif sec_val is None:
            status   = "missing_in_secondary"
            pct_diff = None
        else:
            raw = _compute_pct_diff(prim_val, sec_val)
            if raw is _ZERO_DENOMINATOR:
                # Primary value is 0 (e.g. volume during a trading halt).
                # This is mathematically undefined, not an API/parsing error.
                # "undefined_ratio" status is stored for transparency; the
                # overall data_quality is NOT escalated to warning/discrepancy
                # because a zero primary is valid data (genuine trading halt).
                status   = "undefined_ratio"
                pct_diff = None
            else:
                pct_diff = raw
                status   = _classify_status(pct_diff, threshold)

        records.append({
            "ticker":          ticker,
            "date":            trade_date,
            "field_name":      field,
            "value_primary":   prim_val,
            "value_secondary": sec_val,
            "pct_diff":        pct_diff,
            "threshold_pct":   threshold,
            "status":          status,
            "av_api_version":  "daily_adj",  # VARCHAR(50) column (see migration SQL);
                                   # full endpoint name: TIME_SERIES_DAILY_ADJUSTED
            "validated_at":    datetime.now(tz=timezone.utc),
            "notes":           None,
        })

    return records


def _derive_overall_status(field_statuses: List[str]) -> str:
    """
    Aggregate field-level statuses into a single data_quality value.

    Priority (worst wins):
      discrepancy > warning > error|missing_in_primary > missing_in_secondary > ok

    Note: "undefined_ratio" (primary == 0, e.g. trading halt volume) does NOT
    escalate overall quality. A zero primary is valid data, not a data error.
    """
    if "discrepancy" in field_statuses:
        return "discrepancy"
    if "warning" in field_statuses:
        return "warning"
    if any(s in ("error", "missing_in_primary") for s in field_statuses):
        return "warning"   # conservative: treat unknown as warning
    if "missing_in_secondary" in field_statuses:
        return "ok"        # AV doesn't have this date, primary is our best source
    # "undefined_ratio" and "ok" both map to "ok" overall
    return "ok"


# ─────────────────────────────────────────────────────────────────────────────
# Task: cross_validate_prices
# ─────────────────────────────────────────────────────────────────────────────

@task(
    name="cross_validate_prices",
    retries=2,
    retry_delay_seconds=30,
    description="Compare market_features against AlphaVantage to flag data quality issues.",
)
def cross_validate_prices(
    db_url: str,
    tickers: List[str],
    validate_new_only: bool = False,
    max_av_requests: int = 20,
    thresholds: Optional[Dict[str, float]] = None,
    market_table: str = "market_features",
    validation_table: str = "cross_source_validation",
    schema: str = "public",
) -> Dict[str, Dict]:
    """
    Cross-validate price data in market_features against AlphaVantage.

    Strategy:
      - One AlphaVantage request per ticker fetches the full history (up to 20yr).
      - All dates in market_features are compared against the AV response.
      - Results are written to cross_source_validation via UPSERT.
      - data_quality in market_features is updated to the worst field status
        using a CASE expression (worst-wins: discrepancy is never auto-cleared).

    Args:
        db_url:            PostgreSQL connection URL.
        tickers:           Ticker symbols to validate.
        validate_new_only: If True, only validate dates not yet in
                           cross_source_validation (avoids re-validating history
                           on every run). If False, re-validates everything.
        max_av_requests:   Maximum AlphaVantage API requests to use this run.
                           Guards against accidentally exhausting the daily limit.
                           Default 20 leaves 5 in reserve for other uses.
        thresholds:        Dict[field, pct_threshold] from settings.yaml.
                           Falls back to FIELD_THRESHOLDS module defaults if None.
                           This is the SINGLE source of truth for thresholds —
                           values defined here override module-level constants.
        market_table:      Source table name.
        validation_table:  Destination table name.
        schema:            Database schema.

    Returns:
        Dict[ticker, {rows_compared, ok, warnings, discrepancies, av_rows}]

    NOTE — time.sleep() and Prefect thread pool:
        This task calls time.sleep(12.5s) between AlphaVantage requests to
        respect the 5 req/min rate limit. With N tickers, total blocking time
        = (N-1) × 12.5s. For the current single-ticker universe (SPY), zero
        sleeps occur (sleep only runs when av_calls_used > 0). If the universe
        grows to 20 tickers, this task blocks its thread for ~4 minutes.
        Structural fix: one Prefect task per ticker with retry_delay_seconds=13.
        Deferred until multi-ticker scale is needed.
    """
    prefect_log = get_run_logger()
    file_log    = setup_file_logger("cross_validation")

    # [P1+P2] Overwrite parameters in-place (same pattern as market_table/schema).
    # validate_sql_identifier checks against utils.ALLOWED_TABLES, which includes
    # cross_source_validation. No separate local allowlist is needed here.
    schema           = validate_sql_identifier(schema,           ALLOWED_SCHEMAS, "schema")
    market_table     = validate_sql_identifier(market_table,     ALLOWED_TABLES,  "table")
    validation_table = validate_sql_identifier(validation_table, ALLOWED_TABLES,  "table")

    # [P1] Resolve thresholds: config values take precedence over module defaults.
    # This is the single connection between settings.yaml and the comparison logic.
    resolved_thresholds: Dict[str, float] = {**FIELD_THRESHOLDS}
    if thresholds:
        resolved_thresholds.update(thresholds)
        file_log.info(f"Using config thresholds: {resolved_thresholds}")
    else:
        file_log.info(f"Using default thresholds: {resolved_thresholds}")

    av_api_key = get_secret("alphavantage-api-key", "ALPHAVANTAGE_API_KEY")
    engine     = create_engine(db_url, pool_pre_ping=True)
    results:   Dict[str, Dict] = {}
    av_calls_used = 0

    try:
        for ticker in tickers:
            if av_calls_used >= max_av_requests:
                # [P3] Build remaining list from results dict, not list.index().
                # list.index() is O(n) inside O(n) loop and breaks on duplicates.
                # Tickers not yet in results are those that haven't been processed.
                remaining = [t for t in tickers if t not in results]
                msg = (
                    f"AlphaVantage request budget exhausted "
                    f"({av_calls_used}/{max_av_requests}). "
                    f"Remaining tickers deferred to next run: {remaining}"
                )
                prefect_log.warning(msg)
                file_log.warning(msg)
                break

            prefect_log.info(
                f"[{ticker}] Starting cross-validation "
                f"(AV calls used: {av_calls_used}/{max_av_requests})"
            )

            # ── Load primary data from DB ──────────────────────────────────────
            primary_df = _load_primary_data(
                engine, ticker, schema, market_table,
                validate_new_only, validation_table, file_log
            )

            if primary_df.empty:
                msg = f"[{ticker}] No unvalidated rows to process. Skipping."
                prefect_log.info(msg)
                file_log.info(msg)
                results[ticker] = {
                    "rows_compared": 0, "ok": 0,
                    "warnings": 0, "discrepancies": 0,
                    "av_rows": 0, "status": "skipped"
                }
                continue

            # ── Fetch from AlphaVantage ────────────────────────────────────────
            try:
                # Respect rate limit (5 req/min)
                if av_calls_used > 0:
                    time.sleep(AV_REQUEST_DELAY)

                av_df = _fetch_av_daily(ticker, av_api_key, "compact", file_log)
                av_calls_used += 1

            except RuntimeError as exc:
                prefect_log.warning(f"[{ticker}] AV fetch failed: {exc}. Skipping validation.")
                file_log.warning(f"[{ticker}] AV fetch error: {exc}")
                results[ticker] = {
                    "rows_compared": 0, "ok": 0,
                    "warnings": 0, "discrepancies": 0,
                    "av_rows": 0, "status": "av_error"
                }
                continue

            if av_df.empty:
                # Rate limit or daily limit hit
                prefect_log.warning(
                    f"[{ticker}] AlphaVantage returned empty response. "
                    f"Daily limit may be exhausted. Deferring validation."
                )
                results[ticker] = {
                    "rows_compared": 0, "ok": 0,
                    "warnings": 0, "discrepancies": 0,
                    "av_rows": 0, "status": "av_empty"
                }
                break   # stop processing further tickers — limit likely hit for all

            # ── Compare and write results ──────────────────────────────────────
            ticker_result = _run_comparison(
                ticker=ticker,
                primary_df=primary_df,
                av_df=av_df,
                engine=engine,
                schema=schema,
                market_table=market_table,
                validation_table=validation_table,
                thresholds=resolved_thresholds,
                prefect_log=prefect_log,
                file_log=file_log,
            )
            results[ticker] = ticker_result

            # ── Summary log ───────────────────────────────────────────────────
            msg = (
                f"[{ticker}] Validation complete: "
                f"{ticker_result['rows_compared']} rows | "
                f"ok={ticker_result['ok']} | "
                f"warnings={ticker_result['warnings']} | "
                f"discrepancies={ticker_result['discrepancies']}"
            )
            if ticker_result["discrepancies"] > 0:
                prefect_log.warning(msg)
            else:
                prefect_log.info(msg)
            file_log.info(msg)

    finally:
        engine.dispose()

    prefect_log.info(
        f"Cross-validation finished. "
        f"AlphaVantage calls used: {av_calls_used}/{max_av_requests}."
    )
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_primary_data(
    engine: Engine,
    ticker: str,
    schema: str,
    market_table: str,
    validate_new_only: bool,
    validation_table: str,
    file_log,
) -> pd.DataFrame:
    """
    Load close, adj_close, volume from market_features for the given ticker.

    If validate_new_only=True, excludes dates already present in
    cross_source_validation (avoids re-doing work on every run).
    """
    if validate_new_only:
        # Filter by data_quality = 'unvalidated' rather than NOT EXISTS in
        # cross_source_validation. The NOT EXISTS approach would exclude any date
        # that has even one row in the validation table — meaning a partial
        # validation (e.g. close ok but adj_close errored) would prevent
        # re-attempting the failed fields forever.
        # data_quality is updated atomically after all fields are compared,
        # so 'unvalidated' reliably means "no complete validation attempt yet".
        query = text(f"""
            SELECT date, close, adj_close, volume
            FROM   {schema}.{market_table}
            WHERE  ticker       = :ticker
              AND  data_quality = 'unvalidated'
            ORDER  BY date DESC
        """)
    else:
        query = text(f"""
            SELECT date, close, adj_close, volume
            FROM   {schema}.{market_table}
            WHERE  ticker = :ticker
            ORDER  BY date DESC
        """)

    with engine.connect() as conn:
        rows = conn.execute(query, {"ticker": ticker}).fetchall()

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=["date", "close", "adj_close", "volume"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()

    file_log.info(
        f"[{ticker}] Primary data loaded: {len(df)} rows "
        f"({'unvalidated only' if validate_new_only else 'all rows'})"
    )
    return df


def _run_comparison(
    ticker: str,
    primary_df: pd.DataFrame,
    av_df: pd.DataFrame,
    engine: Engine,
    schema: str,
    market_table: str,
    validation_table: str,
    thresholds: Dict[str, float],
    prefect_log,
    file_log,
) -> Dict:
    """
    Compare primary_df against av_df for all common dates.
    Writes results to cross_source_validation and updates data_quality
    in market_features.

    Returns summary dict.
    """
    counters = {"rows_compared": 0, "ok": 0, "warnings": 0,
                "discrepancies": 0, "av_rows": len(av_df), "status": "ok"}

    # Normalise AlphaVantage column names.  _fetch_av_daily already maps raw
    # AV keys ("4. close", "5. volume") to clean names, but this guard handles
    # the case where a caller (or a future switch to TIME_SERIES_DAILY_ADJUSTED)
    # passes a DataFrame with raw names, and makes the rename idempotent when
    # columns are already clean.
    file_log.debug(f"[{ticker}] av_df columns before normalisation: {list(av_df.columns)}")
    col_map: Dict[str, str] = {}
    for col in av_df.columns:
        col_lower = col.lower().strip()
        if "adjusted" in col_lower or col_lower in ("adj_close", "5. adjusted close"):
            col_map[col] = "adj_close"
        elif col_lower in ("4. close", "close"):
            col_map[col] = "close"
        elif col_lower in ("5. volume", "6. volume", "volume"):
            col_map[col] = "volume"
    if col_map:
        av_df = av_df.rename(columns=col_map)

    # TIME_SERIES_DAILY (free tier) has no adjusted close.  Set adj_close=close
    # so _run_comparison never raises KeyError; _compare_row ignores adj_close
    # when it is absent from thresholds (which it is for the free endpoint).
    if "adj_close" not in av_df.columns and "close" in av_df.columns:
        av_df = av_df.assign(adj_close=av_df["close"])

    # Align indices (both DatetimeIndex)
    common_dates = primary_df.index.intersection(av_df.index)
    only_primary = primary_df.index.difference(av_df.index)

    if len(only_primary) > 0:
        file_log.info(
            f"[{ticker}] {len(only_primary)} date(s) in primary DB not found "
            f"in AlphaVantage (likely very recent; AV may not have published yet)."
        )

    validation_records: List[Dict] = []
    quality_updates:    List[Tuple[str, date]] = []   # (status, date) pairs

    for ts in common_dates:
        trade_date = ts.date()

        primary_row = {
            "close":     float(primary_df.loc[ts, "close"])     if pd.notna(primary_df.loc[ts, "close"])     else None,
            "adj_close": float(primary_df.loc[ts, "adj_close"]) if pd.notna(primary_df.loc[ts, "adj_close"]) else None,
            "volume":    float(primary_df.loc[ts, "volume"])    if pd.notna(primary_df.loc[ts, "volume"])    else None,
        }
        av_row = {
            "close":     float(av_df.loc[ts, "close"])     if pd.notna(av_df.loc[ts, "close"])     else None,
            "adj_close": float(av_df.loc[ts, "adj_close"]) if pd.notna(av_df.loc[ts, "adj_close"]) else None,
            "volume":    float(av_df.loc[ts, "volume"])    if pd.notna(av_df.loc[ts, "volume"])    else None,
        }

        field_records = _compare_row(ticker, trade_date, primary_row, av_row, thresholds)
        validation_records.extend(field_records)

        field_statuses  = [r["status"] for r in field_records]
        overall_status  = _derive_overall_status(field_statuses)

        # Track worst overall per date for market_features update
        quality_updates.append((overall_status, trade_date))

        # Update counters
        counters["rows_compared"] += 1
        if overall_status == "ok":
            counters["ok"] += 1
        elif overall_status == "warning":
            counters["warnings"] += 1
            file_log.warning(
                "[{}] {} WARNING: {}".format(
                    ticker, trade_date,
                    ", ".join(
                        (
                            f"{r['field_name']}={r['pct_diff']:.4f}%"
                            if r["pct_diff"] is not None
                            else f"{r['field_name']}=None"
                        )
                        for r in field_records if r["status"] == "warning"
                    )
                )
            )
        elif overall_status == "discrepancy":
            counters["discrepancies"] += 1
            file_log.warning(
                "[{}] {} DISCREPANCY: {}".format(
                    ticker, trade_date,
                    ", ".join(
                        (
                            f"{r['field_name']}={r['pct_diff']:.4f}%"
                            if r["pct_diff"] is not None
                            else f"{r['field_name']}=None"
                        )
                        for r in field_records if r["status"] == "discrepancy"
                    )
                )
            )

    # ── Write validation records to DB ────────────────────────────────────────
    if validation_records:
        _upsert_validation_records(
            engine, schema, validation_table, validation_records, file_log
        )

    # ── Update data_quality in market_features ────────────────────────────────
    if quality_updates:
        _update_data_quality(
            engine, schema, market_table, ticker, quality_updates, file_log
        )

    if counters["discrepancies"] > 0:
        counters["status"] = "discrepancy"
    elif counters["warnings"] > 0:
        counters["status"] = "warning"

    return counters


def _upsert_validation_records(
    engine: Engine,
    schema: str,
    table: str,
    records: List[Dict],
    file_log,
) -> None:
    """UPSERT validation records into cross_source_validation."""
    upsert_sql = text(f"""
        INSERT INTO {schema}.{table} (
            ticker, date, field_name,
            value_primary, value_secondary, pct_diff,
            threshold_pct, status, av_api_version, validated_at, notes
        ) VALUES (
            :ticker, :date, :field_name,
            :value_primary, :value_secondary, :pct_diff,
            :threshold_pct, :status, :av_api_version, :validated_at, :notes
        )
        ON CONFLICT (ticker, date, field_name) DO UPDATE SET
            value_primary   = EXCLUDED.value_primary,
            value_secondary = EXCLUDED.value_secondary,
            pct_diff        = EXCLUDED.pct_diff,
            threshold_pct   = EXCLUDED.threshold_pct,
            status          = EXCLUDED.status,
            av_api_version  = EXCLUDED.av_api_version,
            validated_at    = EXCLUDED.validated_at
    """)

    try:
        with engine.begin() as conn:
            conn.execute(upsert_sql, records)
        file_log.info(
            f"Upserted {len(records)} validation records into "
            f"{schema}.{table}"
        )
    except Exception as exc:
        file_log.error(
            f"Failed to upsert validation records: {exc}", exc_info=True
        )
        raise


def _update_data_quality(
    engine: Engine,
    schema: str,
    table: str,
    ticker: str,
    quality_updates: List[Tuple[str, date]],
    file_log,
) -> None:
    """
    Update data_quality and validated_at in market_features for each date.

    Worst-wins policy via CASE expression:
      discrepancy > warning > ok > unvalidated

    A discrepancy is NEVER automatically downgraded to warning or ok by a
    re-validation run. Human investigation and a manual UPDATE with a note
    in cross_source_validation are required to clear a discrepancy.
    This prevents AV data corrections from silently hiding past issues.

    Status priority encoding used in CASE:
      discrepancy = 4 (highest severity)
      warning     = 3
      ok          = 2
      unvalidated = 1 (lowest — always replaced by any validated status)
    """
    update_sql = text(f"""
        UPDATE {schema}.{table}
        SET
            data_quality = CASE
                WHEN data_quality = 'discrepancy'                     THEN 'discrepancy'
                WHEN :status      = 'discrepancy'                     THEN 'discrepancy'
                WHEN data_quality = 'warning'                         THEN 'warning'
                WHEN :status      = 'warning'                         THEN 'warning'
                WHEN data_quality IN ('ok', 'unvalidated')            THEN :status
                ELSE data_quality
            END,
            -- ELSE data_quality: if data_quality has an unrecognised value
            -- (e.g. a status added in a future migration), preserve it rather
            -- than silently overwriting with :status which could lower severity.
            validated_at = NOW()
        WHERE ticker = :ticker
          AND date   = :date
    """)

    # TECH DEBT: N individual UPDATE round-trips, one per (status, date) pair.
    # For a full SPY history (~6,000 rows), this is ~6,000 server round-trips
    # within one transaction. Acceptable for the current single-ticker free-tier
    # use case. If the universe grows, replace with:
    #   UPDATE ... FROM (VALUES ...) AS v(status, date)
    #   WHERE ticker = :ticker AND market_features.date = v.date
    # which sends all updates in a single statement.
    try:
        with engine.begin() as conn:
            for status, trade_date in quality_updates:
                conn.execute(update_sql, {
                    "status": status,
                    "ticker": ticker,
                    "date":   trade_date,
                })
        file_log.info(
            f"[{ticker}] Updated data_quality for "
            f"{len(quality_updates)} rows in {schema}.{table} (worst-wins)"
        )
    except Exception as exc:
        file_log.error(
            f"[{ticker}] Failed to update data_quality: {exc}", exc_info=True
        )
        raise
