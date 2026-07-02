"""
tests/test_macro_features.py
==============================
Unit tests for macro_features.py (PARTES A, B, C) and the seasonal
features added to features.py (PARTE C via STEP 5h).

All tests run without a database or live network:
  - Prefect tasks are called via .fn() with mocked get_run_logger and
    setup_file_logger.
  - External HTTP calls (FRED, Yahoo Finance) are patched with synthetic data.
  - VIX DB context is patched to return a synthetic historical Series.

Coverage:
  1. Seasonal columns produced by generate_features (PARTE C).
  2. Seasonal value ranges and semantics.
  3. compute_vix_features with mocked DB context — column presence, ranges.
  4. compute_vix_features graceful skip when vix_close absent.
  5. compute_macro_features with mocked FRED + yfinance — column presence.
  6. compute_macro_features graceful NULL when sources unavailable.
  7. storage.py all_cols contains every new column.

Run with:
  cd ~/TFG/version_final
  python -m pytest data_pipeline/tests/test_macro_features.py -v
"""

from __future__ import annotations

import os
import sys
from datetime import date, timedelta
from typing import Dict
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_pipeline.tasks.features import generate_features
from data_pipeline.tasks.macro_features import (
    compute_macro_features,
    compute_vix_features,
)
from data_pipeline.tasks.storage import (
    all_cols,
    macro_cols,
    seasonal_cols,
    vix_feature_cols,
)


# ─── Constants ────────────────────────────────────────────────────────────────

SEASONAL_COLS = ["is_january", "is_december", "is_may_to_october",
                 "month_of_year", "prev_day_was_down"]

VIX_FEATURE_COLS = ["vix_level", "vix_above_20", "vix_above_30",
                    "vix_ratio_6m", "vix_change_21d"]

MACRO_COLS = ["fed_funds_rate", "fed_funds_change_21d", "fed_raising_cycle",
              "tlt_return_21d", "gld_close_norm"]


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _mock_logger() -> MagicMock:
    return MagicMock()


def _make_featured_df(n: int = 60, seed: int = 1,
                      start: str = "2023-01-03") -> pd.DataFrame:
    """Minimal featured DataFrame — as returned by generate_features."""
    rng   = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n, freq="B")
    close = 400.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    ret   = np.concatenate([[np.nan], np.diff(np.log(close))])
    df = pd.DataFrame({
        "close":             close,
        "adj_close":         close,
        "daily_return":      ret,
        "log_return":        ret,
        "vol_21d":           rng.uniform(0.1, 0.3, n),
        "momentum_21d":      rng.uniform(-0.05, 0.05, n),
    }, index=dates)
    return df


def _make_vix_series(n: int = 200, seed: int = 2) -> pd.Series:
    """Synthetic VIX-like series (range ~ 10–50)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-04-01", periods=n, freq="B")
    vix = np.clip(20.0 + rng.normal(0, 5, n).cumsum() * 0.02, 10, 80)
    return pd.Series(vix, index=dates, name="vix_close", dtype=float)


def _call_generate_features(df: pd.DataFrame, ticker: str = "SPY") -> pd.DataFrame:
    """Call generate_features without Prefect runtime."""
    mock_log = _mock_logger()
    with (
        patch("data_pipeline.tasks.features.get_run_logger", return_value=mock_log),
        patch("data_pipeline.tasks.features.setup_file_logger", return_value=mock_log),
    ):
        result = generate_features.fn(
            clean_market_data={ticker: df},
            rolling_context={},
            windows=[5, 10, 21, 63, 126, 252],
        )
    return result[ticker]


def _call_compute_vix_features(
    featured_data: Dict[str, pd.DataFrame],
    vix_ctx_series: pd.Series,
    db_url: str = "postgresql://mock",
) -> Dict[str, pd.DataFrame]:
    """Call compute_vix_features with mocked DB context."""
    mock_log = _mock_logger()

    def fake_fetch_ctx(db_url, tickers, n_rows=300):
        return {t: vix_ctx_series for t in tickers}

    with (
        patch("data_pipeline.tasks.macro_features.get_run_logger", return_value=mock_log),
        patch("data_pipeline.tasks.macro_features.setup_file_logger", return_value=mock_log),
        patch("data_pipeline.tasks.macro_features._fetch_vix_context",
              side_effect=fake_fetch_ctx),
    ):
        return compute_vix_features.fn(featured_data=featured_data, db_url=db_url)


def _call_compute_macro_features(
    featured_data: Dict[str, pd.DataFrame],
    fedfunds_series: pd.Series | None,
    tlt_close: pd.Series | None,
    gld_close: pd.Series | None,
) -> Dict[str, pd.DataFrame]:
    """Call compute_macro_features with mocked external data."""
    mock_log = _mock_logger()

    with (
        patch("data_pipeline.tasks.macro_features.get_run_logger", return_value=mock_log),
        patch("data_pipeline.tasks.macro_features.setup_file_logger", return_value=mock_log),
        patch("data_pipeline.tasks.macro_features._fetch_fedfunds",
              return_value=fedfunds_series),
        patch("data_pipeline.tasks.macro_features._fetch_aux_close",
              side_effect=lambda ticker: tlt_close if ticker == "TLT" else gld_close),
    ):
        return compute_macro_features.fn(featured_data=featured_data)


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def featured_spy() -> pd.DataFrame:
    """SPY DataFrame with all generate_features columns (incl. seasonal)."""
    rng   = np.random.default_rng(99)
    n     = 300
    dates = pd.date_range("2022-07-01", periods=n, freq="B")
    close = 400.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    df = pd.DataFrame({
        "close":             close,
        "open":              close * 0.999,
        "high":              close * 1.005,
        "low":               close * 0.995,
        "volume":            1_000_000,
        "adj_close":         close,
        "dividend_amount":   0.0,
        "split_coefficient": 1.0,
        "yield_spread_10y3m": rng.normal(0.3, 0.4, n),
    }, index=dates)
    return _call_generate_features(df)


pytestmark = pytest.mark.slow

# ═══════════════════════════════════════════════════════════════════════════════
# PARTE C — Seasonal features (from generate_features / features.py)
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("col", SEASONAL_COLS)
def test_seasonal_column_exists(featured_spy: pd.DataFrame, col: str) -> None:
    """generate_features produces every seasonal column."""
    assert col in featured_spy.columns, (
        f"Seasonal column '{col}' missing. Available: {sorted(featured_spy.columns)}"
    )


@pytest.mark.parametrize("col", ["is_january", "is_december", "is_may_to_october",
                                  "prev_day_was_down"])
def test_seasonal_binary_columns_are_zero_or_one(
    featured_spy: pd.DataFrame, col: str
) -> None:
    """Binary seasonal features contain only 0.0, 1.0, or NaN."""
    valid = featured_spy[col].dropna()
    unexpected = valid[~valid.isin([0.0, 1.0])]
    assert unexpected.empty, (
        f"'{col}' contains non-binary values: {unexpected.unique()[:5]}"
    )


def test_month_of_year_range(featured_spy: pd.DataFrame) -> None:
    """month_of_year is an integer in [1, 12]."""
    valid = featured_spy["month_of_year"].dropna()
    assert (valid >= 1).all() and (valid <= 12).all(), (
        f"month_of_year out of [1,12]: min={valid.min()}, max={valid.max()}"
    )
    # Must be whole numbers
    assert (valid == valid.astype(int)).all(), "month_of_year must be integer-valued"


def test_is_january_fires_only_in_january() -> None:
    """is_january = 1 on exactly the January rows and 0 on all others."""
    dates = pd.date_range("2023-12-01", "2024-02-28", freq="B")
    n  = len(dates)
    rng = np.random.default_rng(7)
    close = 400.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    df = pd.DataFrame({
        "close": close, "open": close, "high": close, "low": close,
        "volume": 1e6, "adj_close": close,
        "dividend_amount": 0.0, "split_coefficient": 1.0,
        "yield_spread_10y3m": 0.3,
    }, index=dates)
    result = _call_generate_features(df)

    jan_mask    = result.index.month == 1
    non_jan_mask = ~jan_mask
    assert (result.loc[jan_mask,     "is_january"] == 1.0).all()
    assert (result.loc[non_jan_mask, "is_january"] == 0.0).all()


def test_is_may_to_october_correct_window() -> None:
    """is_may_to_october = 1 for months 5-10 and 0 for months 1-4, 11-12."""
    dates = pd.date_range("2023-01-03", "2023-12-29", freq="B")
    n = len(dates)
    rng = np.random.default_rng(5)
    close = 400.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    df = pd.DataFrame({
        "close": close, "open": close, "high": close, "low": close,
        "volume": 1e6, "adj_close": close,
        "dividend_amount": 0.0, "split_coefficient": 1.0,
        "yield_spread_10y3m": 0.3,
    }, index=dates)
    result = _call_generate_features(df)

    in_window  = result.index.month.isin(range(5, 11))
    out_window = ~in_window
    assert (result.loc[in_window,  "is_may_to_october"] == 1.0).all()
    assert (result.loc[out_window, "is_may_to_october"] == 0.0).all()


def test_prev_day_was_down_logic() -> None:
    """
    prev_day_was_down at row t equals 1 iff daily_return at row t-1 was < 0.
    The first row is NaN (no prior day).
    """
    dates = pd.date_range("2023-03-01", periods=10, freq="B")
    # Alternating up/down prices
    close = np.array([100, 101, 100, 102, 101, 103, 102, 104, 103, 105], dtype=float)
    df = pd.DataFrame({
        "close": close, "open": close, "high": close, "low": close,
        "volume": 1e6, "adj_close": close,
        "dividend_amount": 0.0, "split_coefficient": 1.0,
        "yield_spread_10y3m": 0.3,
    }, index=dates)
    result = _call_generate_features(df)

    # Row 0: NaN (no context)
    assert pd.isna(result["prev_day_was_down"].iloc[0])

    # Rows 1-9: check against sign of previous daily_return
    for i in range(1, len(result)):
        prior_ret = result["daily_return"].iloc[i - 1]
        expected  = 1.0 if (pd.notna(prior_ret) and prior_ret < 0) else 0.0
        actual    = result["prev_day_was_down"].iloc[i]
        if pd.notna(actual):
            assert actual == expected, (
                f"Row {i}: prev_day_was_down={actual}, "
                f"expected={expected} (prior_return={prior_ret:.6f})"
            )


# ═══════════════════════════════════════════════════════════════════════════════
# PARTE A — VIX features (compute_vix_features)
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def vix_featured_data(featured_spy: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """featured_data with vix_close merged in + VIX features computed."""
    df_with_vix = featured_spy.copy()
    rng = np.random.default_rng(10)
    n   = len(df_with_vix)
    df_with_vix["vix_close"] = np.clip(
        20.0 + rng.normal(0, 4, n).cumsum() * 0.05, 10, 70
    )
    ctx_vix = _make_vix_series(n=200, seed=10)
    return _call_compute_vix_features({"SPY": df_with_vix}, ctx_vix)


@pytest.mark.parametrize("col", VIX_FEATURE_COLS)
def test_vix_feature_column_exists(
    vix_featured_data: Dict[str, pd.DataFrame], col: str
) -> None:
    """compute_vix_features produces every expected VIX feature column."""
    assert col in vix_featured_data["SPY"].columns, (
        f"VIX feature '{col}' missing."
    )


def test_vix_level_equals_vix_close(vix_featured_data: Dict[str, pd.DataFrame]) -> None:
    """vix_level must equal vix_close for all non-null rows."""
    df    = vix_featured_data["SPY"]
    mask  = df["vix_level"].notna() & df["vix_close"].notna()
    np.testing.assert_allclose(
        df.loc[mask, "vix_level"].values,
        df.loc[mask, "vix_close"].values,
        rtol=1e-8,
        err_msg="vix_level != vix_close",
    )


def test_vix_above_20_is_binary(vix_featured_data: Dict[str, pd.DataFrame]) -> None:
    """vix_above_20 contains only 0.0 and 1.0 (or NaN)."""
    valid = vix_featured_data["SPY"]["vix_above_20"].dropna()
    assert set(valid.unique()).issubset({0.0, 1.0}), (
        f"vix_above_20 non-binary: {valid.unique()}"
    )


def test_vix_above_30_is_binary(vix_featured_data: Dict[str, pd.DataFrame]) -> None:
    """vix_above_30 contains only 0.0 and 1.0 (or NaN)."""
    valid = vix_featured_data["SPY"]["vix_above_30"].dropna()
    assert set(valid.unique()).issubset({0.0, 1.0}), (
        f"vix_above_30 non-binary: {valid.unique()}"
    )


def test_vix_above_30_subset_of_above_20(
    vix_featured_data: Dict[str, pd.DataFrame],
) -> None:
    """If VIX > 30 then VIX > 20 must also hold (above_30 ⊆ above_20)."""
    df   = vix_featured_data["SPY"]
    mask = df["vix_above_30"].notna() & df["vix_above_20"].notna()
    above_30_rows = df.loc[mask & (df["vix_above_30"] == 1.0), "vix_above_20"]
    assert (above_30_rows == 1.0).all(), (
        "vix_above_20 must be 1 whenever vix_above_30 is 1"
    )


def test_vix_ratio_6m_positive(vix_featured_data: Dict[str, pd.DataFrame]) -> None:
    """vix_ratio_6m must be positive (ratio of two positive quantities)."""
    valid = vix_featured_data["SPY"]["vix_ratio_6m"].dropna()
    assert (valid > 0).all(), (
        f"vix_ratio_6m contains non-positive values: min={valid.min():.4f}"
    )


def test_vix_features_skip_when_vix_close_absent(featured_spy: pd.DataFrame) -> None:
    """compute_vix_features is a no-op when vix_close is not in the DataFrame."""
    result = _call_compute_vix_features({"SPY": featured_spy}, pd.Series(dtype=float))
    for col in VIX_FEATURE_COLS:
        assert col not in result["SPY"].columns, (
            f"'{col}' should not be added when vix_close is absent"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# PARTE B — Macro features (compute_macro_features)
# ═══════════════════════════════════════════════════════════════════════════════

def _synthetic_fedfunds(n_months: int = 60) -> pd.Series:
    dates = pd.date_range("2019-01-01", periods=n_months, freq="MS")
    rates = np.clip(5.0 + np.cumsum(np.random.default_rng(3).normal(0, 0.05, n_months)),
                    0.05, 5.5)
    return pd.Series(rates, index=dates, name="fed_funds_rate")


def _synthetic_price_series(ticker: str, n: int = 350) -> pd.Series:
    rng   = np.random.default_rng(hash(ticker) % 2**32)
    dates = pd.date_range("2023-01-03", periods=n, freq="B")
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.008, n)))
    return pd.Series(close, index=dates, name=ticker)


@pytest.fixture(scope="module")
def macro_featured_data(featured_spy: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """featured_data with all macro features computed (mocked sources)."""
    fedfunds = _synthetic_fedfunds(n_months=70)
    tlt      = _synthetic_price_series("TLT", 350)
    gld      = _synthetic_price_series("GLD", 350)
    return _call_compute_macro_features(
        {"SPY": featured_spy}, fedfunds, tlt, gld
    )


@pytest.mark.parametrize("col", MACRO_COLS)
def test_macro_column_exists(
    macro_featured_data: Dict[str, pd.DataFrame], col: str
) -> None:
    """compute_macro_features produces every expected macro column."""
    assert col in macro_featured_data["SPY"].columns, (
        f"Macro column '{col}' missing."
    )


def test_fed_funds_rate_positive(macro_featured_data: Dict[str, pd.DataFrame]) -> None:
    """fed_funds_rate must be positive (rate can't be negative in our synthetic data)."""
    valid = pd.to_numeric(macro_featured_data["SPY"]["fed_funds_rate"], errors="coerce").dropna()
    assert (valid > 0).all(), (
        f"fed_funds_rate contains non-positive values: min={valid.min():.4f}"
    )


def test_fed_raising_cycle_binary(macro_featured_data: Dict[str, pd.DataFrame]) -> None:
    """fed_raising_cycle contains only 0.0 and 1.0 (or NaN)."""
    valid = pd.to_numeric(
        macro_featured_data["SPY"]["fed_raising_cycle"], errors="coerce"
    ).dropna()
    assert set(valid.unique()).issubset({0.0, 1.0}), (
        f"fed_raising_cycle non-binary: {valid.unique()}"
    )


def test_gld_close_norm_has_reasonable_range(
    macro_featured_data: Dict[str, pd.DataFrame],
) -> None:
    """gld_close_norm (z-score) should mostly be in [-5, 5] for synthetic data."""
    valid = pd.to_numeric(
        macro_featured_data["SPY"]["gld_close_norm"], errors="coerce"
    ).dropna()
    if len(valid) > 0:
        extreme = valid[valid.abs() > 10]
        assert len(extreme) == 0, (
            f"gld_close_norm has {len(extreme)} values with |z| > 10"
        )


def test_macro_features_null_when_sources_unavailable(
    featured_spy: pd.DataFrame,
) -> None:
    """When all external sources fail, macro columns are NULL (no exception raised)."""
    result = _call_compute_macro_features(
        featured_data={"SPY": featured_spy},
        fedfunds_series=None,
        tlt_close=pd.Series(dtype=float, name="TLT"),
        gld_close=pd.Series(dtype=float, name="GLD"),
    )
    df = result["SPY"]
    for col in MACRO_COLS:
        assert col in df.columns, f"Column '{col}' must exist even when source unavailable"
        # All values should be None/NaN when source unavailable
        non_null = pd.to_numeric(df[col], errors="coerce").notna().sum()
        assert non_null == 0, (
            f"'{col}' has {non_null} non-null values but source was unavailable"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# storage.py all_cols completeness
# ═══════════════════════════════════════════════════════════════════════════════

def test_all_cols_contains_vix_feature_cols() -> None:
    """storage.all_cols includes all VIX feature columns."""
    for col in vix_feature_cols:
        assert col in all_cols, f"'{col}' missing from storage.all_cols"


def test_all_cols_contains_macro_cols() -> None:
    """storage.all_cols includes all macro feature columns."""
    for col in macro_cols:
        assert col in all_cols, f"'{col}' missing from storage.all_cols"


def test_all_cols_contains_seasonal_cols() -> None:
    """storage.all_cols includes all seasonal feature columns."""
    for col in seasonal_cols:
        assert col in all_cols, f"'{col}' missing from storage.all_cols"


def test_all_cols_total_count() -> None:
    """storage.all_cols has the expected total column count.

    Breakdown:
      13 base  (ticker, date, OHLCV, adj_close, vol, div, split, yield, returns)
       1 target_direction (migration 007, classification target only)
       4 sentiment (vix_close, vix_sentiment, news_sentiment_score, news_article_count)
       6 vol_cols  (vol_5d … vol_252d)
       6 mom_cols  (momentum_5d … momentum_252d)
      16 tech_cols (migration 005)
       5 vix_feature_cols (PARTE A)
       5 macro_cols        (PARTE B)
       5 seasonal_cols     (PARTE C)
       2 advanced_sentiment_cols (epu_normalized, fear_greed_proxy) (migration 014)
       3 lm_sentiment_cols (news_lm_pos_ratio, news_lm_neg_ratio, news_lm_polarity) (migration 017)
      ──────────────────────
      66 total
    """
    assert len(all_cols) == 66, (
        f"Expected 66 columns in all_cols, got {len(all_cols)}. "
        f"Check storage.py for missing or extra columns."
    )
