"""
features.py — Feature engineering task.

═══════════════════════════════════════════════════════════════════════════════
TEMPORAL CORRECTNESS GUARANTEE (No Data Leakage)
═══════════════════════════════════════════════════════════════════════════════

All features represent information available at END OF TRADING DAY t.
No future prices, volatilities, or returns are used in any computation.

  Feature             | Formula                              | Leakage-safe?
  ─────────────────── | ──────────────────────────────────── | ─────────────
  daily_return_t      | adj_close_t / adj_close_{t-1} - 1   | ✓ (uses t and t-1)
  log_return_t        | ln(adj_close_t / adj_close_{t-1})   | ✓
  vol_Nd_t            | std(log_return_{t-N+1} ... t)        | ✓ (rolling on past)
  momentum_Nd_t       | adj_close_t / adj_close_{t-N} - 1   | ✓ (uses t and t-N)

Responsibility split:
  DATA PIPELINE (this file): store features as-of day t.
  ML LAYER: apply lag(feature, 1) when predicting return_{t+1}.

═══════════════════════════════════════════════════════════════════════════════
INCREMENTAL BOUNDARY CORRECTNESS
═══════════════════════════════════════════════════════════════════════════════

Without context rows, vol_252d on the FIRST new row would be computed from
exactly 1 observation → NaN or meaningless result.

Solution: fetch_rolling_context loads the last max_window rows from the DB.
This task prepends them, computes rolling features on the combined series,
then STRIPS the context rows from the output before returning.

Only NEW rows flow into the DB. Context rows are computation-only.

═══════════════════════════════════════════════════════════════════════════════
ADJ_CLOSE v2: COMPUTED FROM IMMUTABLE INPUTS
═══════════════════════════════════════════════════════════════════════════════

Previous behaviour (v1): adj_close was fetched directly from yfinance and
stored. Since yfinance retroactively adjusts adj_close after every corporate
event (dividend or split), the stored values became stale.

v2 behaviour: adj_close is computed here from three immutable inputs:
  close             : raw closing price (never retroactively changed)
  dividend_amount   : cash dividend on ex-date (stored per row)
  split_coefficient : split ratio on effective date (stored per row)

The computation is done by _compute_adj_close_series(), a pure function
that implements backward-adjusted pricing (prices anchored to today's basis).

On NORMAL days (no corporate event): adj_close ≈ yfinance adj_close.
On CORPORATE EVENT days: the daily_pipeline detects the event, loads the
full history from DB, and calls generate_features on the entire series.
This rewrites adj_close + all derived features for all rows via UPSERT.

DEFERRED v1 note: "Structural fix: store raw close + adjustment factor
separately and recompute adj_close in the features layer." → IMPLEMENTED.

═══════════════════════════════════════════════════════════════════════════════
min_periods policy
═══════════════════════════════════════════════════════════════════════════════

  min_periods = max(1, floor(window * min_periods_fraction))

  For window=252, fraction=0.5 → min_periods=126.
  A vol_252d computed on 126 observations is mathematically valid but
  represents a 6-month window, not 12. The ML layer MUST filter rows where
  the feature is NULL or where insufficient history exists for the task.
  Consider adding a 'history_days' column to market_features for this purpose.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from prefect import get_run_logger, task

from data_pipeline.tasks.utils import setup_file_logger


# ─────────────────────────────────────────────────────────────────────────────
# _compute_adj_close_series — pure function, independently testable
# ─────────────────────────────────────────────────────────────────────────────

def _compute_adj_close_series(combined_df: pd.DataFrame) -> pd.Series:
    """
    Compute backward-adjusted closing price from raw close + corporate events.

    This is a PURE FUNCTION with no side effects. It can be tested in isolation
    (see tests/test_adj_close.py) and called in two contexts:
      1. Normal daily run: combined_df = context (353 rows) + 1 new row.
      2. Full recalculation: combined_df = entire history (~6,600 rows).

    ═══════════════════════════════════════════════════════════════════════════
    FORMULA — Backward adjustment
    ═══════════════════════════════════════════════════════════════════════════

    adj_close[t] = close[t] × cum_factor[t]

    where cum_factor is computed as a backward cumulative product:

      daily_factor[t] = (close[t] - dividend[t]) / close[t]

    Interpretation of each factor:
      Dividend factor: reduces pre-dividend prices to exclude the dividend value.
        If dividend=0, factor=1.0 (no adjustment).

    NOTE — splits are NOT adjusted here:
      yfinance with auto_adjust=False returns Close already split-adjusted.
      Yahoo Finance applies the split factor internally before delivering data.
      split_coefficient is stored in the DB for event detection and audit
      purposes (detect_corporate_actions uses it to trigger recalculations),
      but it must NOT appear in the daily_factor formula. Dividing by
      split_coefficient would double-adjust: pre-split prices would be halved
      a second time, producing prices at half their correct value.

    The SHIFT trick (shift daily_factor one period forward):
      Events at date t (ex-dividend, split) already affect close[t]:
        - Ex-div close already excludes the dividend
        - Split close is already the post-split price
      Therefore the adjustment should apply to dates BEFORE t, not t itself.
      Shifting daily_factor forward by one day achieves this: the factor at
      date t "belongs" to prices at t-1 and earlier.

    Normalization: cum_factor / cum_factor[-1]
      Anchors adj_close to today (last date). adj_close[-1] = close[-1].
      All prior dates are adjusted relative to today's basis.

    ═══════════════════════════════════════════════════════════════════════════
    APPROXIMATION NOTE
    ═══════════════════════════════════════════════════════════════════════════
    The dividend factor uses close[t] (ex-date closing price, already
    ex-dividend) as the denominator. The exact yfinance formula uses the
    previous day's close. The difference is small:
      yfinance: factor = (close[t-1] - div) / close[t-1]
      this fn:  factor = (close[t]   - div) / close[t]
    For SPY quarterly dividends (~$1.50 on ~$500), the error is ~0.0003%.

    Args:
        combined_df: DataFrame with DatetimeIndex and columns:
                       close, dividend_amount, split_coefficient
                     All three columns are required.

    Returns:
        pd.Series named 'adj_close' with the same DatetimeIndex.

    Raises:
        KeyError:  if required columns are missing.
        ValueError: if close contains zeros or negatives.
    """
    required = {"close", "dividend_amount", "split_coefficient"}
    missing  = required - set(combined_df.columns)
    if missing:
        raise KeyError(
            f"_compute_adj_close_series: missing required columns: {sorted(missing)}. "
            f"Got: {combined_df.columns.tolist()}"
        )
    if len(combined_df) == 0:
        return pd.Series(dtype=np.float64, name="adj_close")

    close = combined_df["close"].astype(np.float64)
    div   = combined_df["dividend_amount"].astype(np.float64).fillna(0.0)
    split = combined_df["split_coefficient"].astype(np.float64).fillna(1.0)

    # Guard: close must be positive
    if (close <= 0).any():
        bad = close[close <= 0].index.tolist()[:5]
        raise ValueError(
            f"_compute_adj_close_series: non-positive close values at: {bad}"
        )

    # Per-period adjustment factor — DIVIDEND ONLY.
    # yfinance with auto_adjust=False already delivers Close split-adjusted
    # (Yahoo Finance applies the split internally). Dividing again by
    # split_coefficient would double-adjust: pre-split prices halved twice.
    # split_coefficient is stored for event detection only (detect_corporate_actions),
    # NOT for price adjustment here.
    daily_factor = (close - div) / close

    # Shift one period forward: events at t should affect t-1 and earlier,
    # not t itself (close[t] is already the post-event price).
    daily_factor_shifted = daily_factor.shift(-1).fillna(1.0)

    # Backward cumulative product: cum_factor[t] = product of all shifted
    # factors for dates t+1, t+2, ...
    cum_factor = daily_factor_shifted[::-1].cumprod()[::-1]

    # Normalize so last date has cum_factor = 1.0 (adj_close[-1] = close[-1])
    last_val = cum_factor.iloc[-1]
    if last_val == 0.0:
        last_val = 1.0  # guard — shouldn't happen with valid close > 0
    cum_factor = cum_factor / last_val

    return (close * cum_factor).rename("adj_close")


# ─────────────────────────────────────────────────────────────────────────────
# generate_features — Prefect task
# ─────────────────────────────────────────────────────────────────────────────

@task(
    name="generate_features",
    retries=1,
    description="Compute adj_close v2, returns, rolling volatility, momentum, and technical indicators.",
)
def generate_features(
    clean_market_data: Dict[str, pd.DataFrame],
    rolling_context: Dict[str, pd.DataFrame],
    windows: List[int],
    min_periods_fraction: float = 0.5,
) -> Dict[str, pd.DataFrame]:
    """
    Generate all time-series features for each ticker.

    v2 change: adj_close is now COMPUTED from (close, dividend_amount,
    split_coefficient) using _compute_adj_close_series(), rather than taken
    from the yfinance adj_close column. This makes the pipeline robust to
    yfinance's retroactive adjustment of adj_close after corporate events.

    For the full-history recalculation path (corporate events):
      clean_market_data = full history from DB (all rows treated as "new")
      rolling_context   = {} (empty — full history is already in clean_market_data)
      The function computes adj_close for all rows and returns them all.
      store_in_db UPSERTs the entire series.

    Args:
        clean_market_data: Dict[ticker, date-indexed DataFrame] from clean_data.
            Required columns: close, dividend_amount, split_coefficient.
            Optional but stored: adj_close (will be overwritten by computed value).
        rolling_context:   Dict[ticker, context DataFrame] from fetch_rolling_context.
            Required columns: close, dividend_amount, split_coefficient, adj_close.
        windows:           List of rolling window sizes in trading days.
        min_periods_fraction: Fraction of window required for non-null output.

    Returns:
        Dict[ticker, DataFrame] with original columns + feature columns.
        Only non-context rows are returned (context rows computation-only).
    """
    prefect_log = get_run_logger()
    file_log    = setup_file_logger("features")

    result: Dict[str, pd.DataFrame] = {}
    sorted_windows = sorted(windows)

    for ticker, df in clean_market_data.items():

        if df.empty:
            result[ticker] = df
            file_log.info(f"[{ticker}] Feature generation skipped (empty DataFrame).")
            continue

        ctx_df    = rolling_context.get(ticker, pd.DataFrame())
        new_index = df.index  # DatetimeIndex of rows to write to DB

        # ── STEP 1: Build combined DataFrame for adj_close computation ────────
        # v2: combine context + new data as a DataFrame with close/div/split,
        # then call _compute_adj_close_series to get the correct adj_close.
        # v1 used the stored adj_close from context; v2 recomputes from scratch.
        event_cols = ["close", "dividend_amount", "split_coefficient"]

        if not ctx_df.empty:
            ctx_for_calc = _build_context_df(ctx_df, ticker, file_log)
            new_for_calc = _extract_event_cols(df, ticker, file_log)

            combined_df = (
                pd.concat([ctx_for_calc, new_for_calc])
                .sort_index()
            )
            combined_df = combined_df[~combined_df.index.duplicated(keep="last")]

            n_ctx = len(ctx_for_calc)
            file_log.info(
                f"[{ticker}] Combined series: {n_ctx} context rows + "
                f"{len(new_for_calc)} new rows = {len(combined_df)} total"
            )
        else:
            combined_df = _extract_event_cols(df, ticker, file_log)
            file_log.info(
                f"[{ticker}] No context rows (first load or full recalc). "
                f"Early rolling features will have NaN for first {max(windows)} rows."
            )

        # ── STEP 2: Compute adj_close from close + corporate events ───────────
        combined_adj = _compute_adj_close_series(combined_df)

        # Store computed adj_close back into df (overwrites yfinance adj_close)
        df = df.copy()
        df["adj_close"] = combined_adj.reindex(df.index)

        # ── STEP 3: Compute log_return on combined adj_close series ───────────
        # Use the FULL combined series so the first new row's return is computed
        # relative to the last context row. Pattern: compute → reindex.
        combined_log_ret = np.log(combined_adj / combined_adj.shift(1))
        combined_pct_ret = combined_adj.pct_change(fill_method=None)

        df["log_return"]   = combined_log_ret.reindex(df.index)
        df["daily_return"] = combined_pct_ret.reindex(df.index)

        # First row of first full load → NaN for both returns (correct, no prior price).

        # ── STEP 4: Rolling features on combined series ───────────────────────
        for window in sorted_windows:
            min_periods = max(1, int(window * min_periods_fraction))

            # Annualized rolling volatility (Christoffersen 2003 convention).
            # sqrt(252) assumes NYSE/NASDAQ calendar. See module docstring for
            # scope note on non-US markets.
            rolling_vol = (
                combined_log_ret.rolling(window=window, min_periods=min_periods)
                .std()
                * np.sqrt(252)
            )

            # N-day price return (momentum).
            rolling_mom = combined_adj.pct_change(periods=window, fill_method=None)

            df[f"vol_{window}d"]      = rolling_vol.reindex(df.index)
            df[f"momentum_{window}d"] = rolling_mom.reindex(df.index)

            file_log.debug(
                f"[{ticker}] window={window}d | "
                f"vol non-null: {int(df[f'vol_{window}d'].notna().sum())}/{len(df)} | "
                f"mom non-null: {int(df[f'momentum_{window}d'].notna().sum())}/{len(df)}"
            )

        # ── STEP 5: Technical indicators (momentum, trend, volatility signals) ─

        # ── 5a. Momentum aliases (calendar-friendly names for ML) ─────────────
        for _period, _label in [(21, "1m"), (63, "3m"), (126, "6m"), (252, "12m")]:
            df[f"mom_{_label}"] = combined_adj.pct_change(periods=_period, fill_method=None).reindex(df.index)

        # mom_accel: short-term minus long-term momentum (positive = accelerating)
        _mom_3m_s  = combined_adj.pct_change(periods=63, fill_method=None)
        _mom_12m_s = combined_adj.pct_change(periods=252, fill_method=None)
        df["mom_accel"] = (_mom_3m_s - _mom_12m_s).reindex(df.index)

        # ── 5b. MACD histogram normalized by price: (EMA12 - EMA26) / adj_close ─
        _ema12 = combined_adj.ewm(span=12, adjust=False).mean()
        _ema26 = combined_adj.ewm(span=26, adjust=False).mean()
        df["macd_histogram"] = ((_ema12 - _ema26) / combined_adj).reindex(df.index)

        # ── 5c. RSI 14 — Wilder's EWM smoothing (com = n-1 = 13) ─────────────
        _delta    = combined_adj.diff()
        _avg_gain = _delta.clip(lower=0.0).ewm(com=13, adjust=False, min_periods=14).mean()
        _avg_loss = (-_delta).clip(lower=0.0).ewm(com=13, adjust=False, min_periods=14).mean()
        _rs       = _avg_gain / _avg_loss.replace(0.0, np.nan)
        df["rsi_14"] = (100.0 - 100.0 / (1.0 + _rs)).reindex(df.index)

        # ── 5d. Bull/Bear regime and SMA distances ────────────────────────────
        _mp50  = max(1, int(50  * min_periods_fraction))
        _mp200 = max(1, int(200 * min_periods_fraction))
        _sma50  = combined_adj.rolling(window=50,  min_periods=_mp50).mean()
        _sma200 = combined_adj.rolling(window=200, min_periods=_mp200).mean()

        df["is_bull_regime"] = (combined_adj > _sma200).astype(float).reindex(df.index)
        df["dist_sma50"]     = ((combined_adj - _sma50)  / _sma50).reindex(df.index)
        df["dist_sma200"]    = ((combined_adj - _sma200) / _sma200).reindex(df.index)

        # ── 5e. Distance from 252d rolling high and 63d max drawdown ─────────
        _mp252 = max(1, int(252 * min_periods_fraction))
        _mp63  = max(1, int(63  * min_periods_fraction))

        _roll_high_252 = combined_adj.rolling(window=252, min_periods=_mp252).max()
        df["dist_to_rolling_high"] = (
            (combined_adj - _roll_high_252) / _roll_high_252
        ).reindex(df.index)

        _roll_min_63 = combined_adj.rolling(window=63, min_periods=_mp63).min()
        _roll_max_63 = combined_adj.rolling(window=63, min_periods=_mp63).max()
        df["rolling_drawdown_3m"] = (
            (_roll_min_63 / _roll_max_63.replace(0.0, np.nan)) - 1.0
        ).reindex(df.index)

        # ── 5f. Bollinger Bands position (20d, 2σ), clipped to [0, 1] ─────────
        _mp20  = max(1, int(20 * min_periods_fraction))
        _sma20 = combined_adj.rolling(window=20, min_periods=_mp20).mean()
        _std20 = combined_adj.rolling(window=20, min_periods=_mp20).std()
        _bb_lower = _sma20 - 2.0 * _std20
        _bb_upper = _sma20 + 2.0 * _std20
        _bb_width = (_bb_upper - _bb_lower).clip(lower=1e-10)
        df["bb_position"] = (
            ((combined_adj - _bb_lower) / _bb_width).clip(lower=0.0, upper=1.0)
        ).reindex(df.index)

        # ── 5g. Volatility regime features ───────────────────────────────────
        _mp21_vol = max(1, int(21 * min_periods_fraction))
        _combined_vol_21d = (
            combined_log_ret
            .rolling(window=21, min_periods=_mp21_vol)
            .std()
            * np.sqrt(252)
        )

        _v_mean_252 = _combined_vol_21d.rolling(window=252, min_periods=_mp252).mean()
        _v_std_252  = _combined_vol_21d.rolling(window=252, min_periods=_mp252).std()
        df["vol_zscore"] = (
            (_combined_vol_21d - _v_mean_252) / _v_std_252.replace(0.0, np.nan)
        ).reindex(df.index)

        _v_mean_126 = _combined_vol_21d.rolling(window=126, min_periods=_mp63).mean()
        df["vol_ratio_6m"] = (
            _combined_vol_21d / _v_mean_126.replace(0.0, np.nan)
        ).reindex(df.index)

        df["vol_change_21d"] = (
            _combined_vol_21d.pct_change(periods=21, fill_method=None)
        ).reindex(df.index)

        # ── STEP 5h. Seasonal features (DatetimeIndex only, no external data) ─
        _m = pd.Series(df.index.month, index=df.index, dtype=float)
        df["is_january"]        = (_m == 1).astype(float)
        df["is_december"]       = (_m == 12).astype(float)
        df["is_may_to_october"] = _m.isin(range(5, 11)).astype(float)
        df["month_of_year"]     = _m
        # prev_day_was_down: 1.0 if the PRIOR trading day's return was negative.
        # Uses combined_pct_ret so the context day's return is correctly captured
        # for the first new row (shift(1) on context → no lookahead).
        df["prev_day_was_down"] = (
            (combined_pct_ret < 0).astype(float).shift(1).reindex(df.index)
        )

        # ── STEP 5i. Pre-computed classification target (ML target only) ──────
        # target_direction[t] = 1 if log_return[t+1] > 0, else 0.
        # Uses combined_log_ret.shift(-1) so the context/new boundary is
        # handled correctly.  NaN for the last row of each batch (no t+1 yet).
        # IMPORTANT: never include this column in feature_cols — it encodes
        # future information and would cause lookahead bias if used as a feature.
        _next_lr = combined_log_ret.shift(-1).reindex(df.index)
        df["target_direction"] = pd.Series(
            np.where(_next_lr.isna(), np.nan, (_next_lr > 0).astype(float)),
            index=df.index,
            dtype=float,
        )

        # ── STEP 6: Integrity check — no context row leakage ─────────────────
        # RuntimeError instead of assert: -O flag disables assert in production.
        leaked = df.index[~df.index.isin(new_index)]
        if not leaked.empty:
            raise RuntimeError(
                f"[{ticker}] BUG: context rows leaked into feature output. "
                f"Unexpected index values: {leaked.tolist()}"
            )

        # ── STEP 7: Output contract — required columns present ────────────────
        for required_col in ("daily_return", "log_return", "adj_close"):
            if required_col not in df.columns:
                raise RuntimeError(
                    f"[{ticker}] generate_features did not produce '{required_col}'. "
                    f"Available columns: {df.columns.tolist()}"
                )

        n_rows      = len(df)
        nan_stats   = df[[f"vol_{w}d" for w in sorted_windows]].isna().sum()
        null_report = {f"vol_{w}d": int(nan_stats[f"vol_{w}d"]) for w in sorted_windows}

        _new_tech_cols = [
            "mom_1m", "mom_3m", "mom_6m", "mom_12m", "mom_accel",
            "macd_histogram", "rsi_14", "is_bull_regime",
            "dist_sma50", "dist_sma200", "dist_to_rolling_high",
            "rolling_drawdown_3m", "bb_position",
            "vol_zscore", "vol_ratio_6m", "vol_change_21d",
        ]
        tech_null_report = {
            c: int(df[c].isna().sum()) for c in _new_tech_cols if c in df.columns
        }

        prefect_log.info(
            f"[{ticker}] Features generated: {n_rows} rows | "
            f"NaN counts (vol): {null_report} | "
            f"NaN counts (tech): {tech_null_report}"
        )
        file_log.info(
            f"[{ticker}] adj_close range: "
            f"{df['adj_close'].min():.2f} – {df['adj_close'].max():.2f}"
        )

        result[ticker] = df

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _extract_event_cols(
    df: pd.DataFrame,
    ticker: str,
    file_log,
) -> pd.DataFrame:
    """
    Extract [close, dividend_amount, split_coefficient] from a market DataFrame.

    Fills missing dividend_amount with 0 and split_coefficient with 1.0.
    Used to build the combined_df passed to _compute_adj_close_series.
    """
    result = pd.DataFrame(index=df.index)
    result["close"] = df["close"].astype(np.float64)

    if "dividend_amount" in df.columns:
        result["dividend_amount"] = df["dividend_amount"].astype(np.float64).fillna(0.0)
    else:
        result["dividend_amount"] = 0.0
        file_log.debug(f"[{ticker}] dividend_amount not in df, defaulting to 0.")

    if "split_coefficient" in df.columns:
        result["split_coefficient"] = df["split_coefficient"].astype(np.float64).fillna(1.0)
    else:
        result["split_coefficient"] = 1.0
        file_log.debug(f"[{ticker}] split_coefficient not in df, defaulting to 1.")

    return result


def _build_context_df(
    ctx_df: pd.DataFrame,
    ticker: str,
    file_log,
) -> pd.DataFrame:
    """
    Build a DatetimeIndex'd DataFrame with [close, dividend_amount, split_coefficient]
    from the context DataFrame returned by fetch_rolling_context.

    Handles both formats:
      - 'date' as a column (fetch_rolling_context v2 output)
      - DatetimeIndex already set

    Falls back to adj_close-only context (v1 schema) if close is missing:
    in this case, all dividend/split factors default to 0/1, which means
    adj_close will equal close for context rows. Run the backfill script
    (scripts/backfill_adj_close_v2.py) to populate correct historical values.
    """
    ctx = ctx_df.copy()

    if "date" in ctx.columns:
        ctx["date"] = pd.to_datetime(ctx["date"])
        ctx = ctx.set_index("date")

    if not isinstance(ctx.index, pd.DatetimeIndex):
        ctx.index = pd.to_datetime(ctx.index)

    # v1 contexts only have adj_close; treat adj_close as close as fallback
    if "close" not in ctx.columns:
        if "adj_close" in ctx.columns:
            file_log.warning(
                f"[{ticker}] Context missing 'close' column — using adj_close as "
                f"fallback. Run scripts/backfill_adj_close_v2.py for correct values."
            )
            ctx["close"] = ctx["adj_close"]
        else:
            raise KeyError(
                f"[{ticker}] Context is missing both 'close' and 'adj_close'. "
                f"Got: {ctx.columns.tolist()}"
            )

    result = pd.DataFrame(index=ctx.index)
    result["close"] = ctx["close"].astype(np.float64)
    result["dividend_amount"]   = ctx.get("dividend_amount", pd.Series(0.0, index=ctx.index)).astype(np.float64).fillna(0.0)
    result["split_coefficient"] = ctx.get("split_coefficient", pd.Series(1.0, index=ctx.index)).astype(np.float64).fillna(1.0)

    return result


def _build_context_series(
    ctx_df: pd.DataFrame,
    ticker: str,
    file_log,
) -> pd.Series:
    """
    Backward-compatibility wrapper.
    Returns adj_close Series from context. Used only if called externally.
    Internal code uses _build_context_df instead.
    """
    ctx_event_df = _build_context_df(ctx_df, ticker, file_log)
    return _compute_adj_close_series(ctx_event_df)
