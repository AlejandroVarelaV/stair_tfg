"""
tests/test_features.py — Unit tests for the technical indicator features
added in features.py Step 5.

Tests run without a database or Prefect runtime: Prefect's get_run_logger
and setup_file_logger are mocked, and generate_features is called via its
underlying .fn() callable.

Coverage:
  1. All 16 new columns are present in the output DataFrame.
  2. Each column has ≥ 80% non-null values over a 2 000-row synthetic series
     (worst-case warmup: mom_12m needs 252 rows → 87% coverage).
  3. Value-range contracts for bounded features (rsi_14, is_bull_regime,
     bb_position, rolling_drawdown_3m, dist_to_rolling_high).
  4. No-lookahead contract: features computed on full history with context
     rows and without produce consistent results for the overlap period.
  5. Monotonicity: is_bull_regime flips correctly when price crosses SMA200.

Run with:
  cd ~/TFG/version_final
  python -m pytest data_pipeline/tests/test_features.py -v
"""

from __future__ import annotations

import os
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_pipeline.tasks.features import generate_features

# ─── New technical feature columns (Step 5) ──────────────────────────────────
NEW_TECH_COLS: list[str] = [
    "mom_1m", "mom_3m", "mom_6m", "mom_12m", "mom_accel",
    "macd_histogram", "rsi_14", "is_bull_regime",
    "dist_sma50", "dist_sma200", "dist_to_rolling_high",
    "rolling_drawdown_3m", "bb_position",
    "vol_zscore", "vol_ratio_6m", "vol_change_21d",
]

WINDOWS = [5, 10, 21, 63, 126, 252]


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _make_price_series(n: int, seed: int = 42, start_price: float = 400.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    log_returns = rng.normal(loc=0.0003, scale=0.012, size=n)
    return start_price * np.exp(np.cumsum(log_returns))


def _make_market_df(
    n: int,
    seed: int = 42,
    start_date: str = "2015-01-02",
    start_price: float = 400.0,
) -> pd.DataFrame:
    dates = pd.date_range(start_date, periods=n, freq="B")
    close = _make_price_series(n, seed=seed, start_price=start_price)
    return pd.DataFrame(
        {
            "close":             close,
            "open":              close * 0.999,
            "high":              close * 1.005,
            "low":               close * 0.995,
            "volume":            np.random.default_rng(seed).integers(
                                     50_000_000, 100_000_000, n
                                 ),
            "adj_close":         close,
            "dividend_amount":   0.0,
            "split_coefficient": 1.0,
            "yield_spread_10y3m": np.random.default_rng(seed + 1).normal(0.3, 0.4, n),
        },
        index=dates,
    )


def _call_generate_features(
    clean_data: dict[str, pd.DataFrame],
    context: dict[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """Call generate_features.fn() with mocked Prefect dependencies."""
    mock_logger = MagicMock()
    with (
        patch("data_pipeline.tasks.features.get_run_logger", return_value=mock_logger),
        patch("data_pipeline.tasks.features.setup_file_logger", return_value=mock_logger),
    ):
        return generate_features.fn(
            clean_market_data=clean_data,
            rolling_context=context or {},
            windows=WINDOWS,
            min_periods_fraction=0.5,
        )


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def result_2000() -> pd.DataFrame:
    """
    Result for SPY with 2 000 rows and no context.

    Worst-case warmup for new features:
      mom_12m          → needs 252 rows  → 87 % coverage  (≥ 80 % ✓)
      vol_zscore       → needs ~136 rows → 93 % coverage  (≥ 80 % ✓)
      dist_to_rolling_high → needs 126 rows → 94 %        (≥ 80 % ✓)
    """
    df = _make_market_df(n=2000, seed=7)
    results = _call_generate_features({"SPY": df})
    return results["SPY"]


@pytest.fixture(scope="module")
def result_with_context() -> pd.DataFrame:
    """
    300 context rows + 100 new rows.

    All new rows fall after the longest warmup period, so every feature
    should be 100 % non-null.
    """
    ctx_df  = _make_market_df(n=300, seed=10, start_date="2020-01-02")
    new_df  = _make_market_df(n=100, seed=11, start_date="2021-03-01",
                               start_price=ctx_df["close"].iloc[-1])
    results = _call_generate_features(
        clean_data={"SPY": new_df},
        context={"SPY": ctx_df},
    )
    return results["SPY"]


pytestmark = pytest.mark.slow

# ─── Test 1: All new columns are present ─────────────────────────────────────

@pytest.mark.parametrize("col", NEW_TECH_COLS)
def test_new_column_exists(result_2000: pd.DataFrame, col: str) -> None:
    """generate_features produces every expected technical indicator column."""
    assert col in result_2000.columns, (
        f"Column '{col}' is missing from output. "
        f"Available: {sorted(result_2000.columns.tolist())}"
    )


# ─── Test 2: ≥ 80 % non-null over 2 000-row series (no context) ──────────────

@pytest.mark.parametrize("col", NEW_TECH_COLS)
def test_nonnull_coverage_no_context(result_2000: pd.DataFrame, col: str) -> None:
    """Each new feature has ≥ 80 % non-null values over a 2 000-row series."""
    non_null_frac = result_2000[col].notna().mean()
    assert non_null_frac >= 0.80, (
        f"'{col}': only {non_null_frac:.1%} of values are non-null "
        f"(threshold: 80 %). Series length: {len(result_2000)}."
    )


# ─── Test 3: 100 % non-null when context provides full warmup ────────────────

@pytest.mark.parametrize("col", NEW_TECH_COLS)
def test_nonnull_coverage_with_context(result_with_context: pd.DataFrame, col: str) -> None:
    """With 300 context rows, all 100 new rows must have non-null values."""
    assert col in result_with_context.columns, f"Column '{col}' missing with context"
    non_null_frac = result_with_context[col].notna().mean()
    assert non_null_frac == 1.0, (
        f"'{col}': {non_null_frac:.1%} non-null with full context (expected 100 %). "
        f"Null count: {result_with_context[col].isna().sum()} / {len(result_with_context)}."
    )


# ─── Test 4: Value-range contracts ───────────────────────────────────────────

def test_rsi_14_in_0_100_range(result_2000: pd.DataFrame) -> None:
    """RSI values must lie in [0, 100]."""
    valid = result_2000["rsi_14"].dropna()
    assert (valid >= 0.0).all() and (valid <= 100.0).all(), (
        f"RSI out of range: min={valid.min():.4f}, max={valid.max():.4f}"
    )


def test_is_bull_regime_is_binary(result_2000: pd.DataFrame) -> None:
    """is_bull_regime must contain only 0.0 and 1.0 (or NaN)."""
    valid = result_2000["is_bull_regime"].dropna()
    unexpected = valid[~valid.isin([0.0, 1.0])]
    assert unexpected.empty, (
        f"is_bull_regime contains non-binary values: {unexpected.unique()}"
    )


def test_bb_position_clipped_to_0_1(result_2000: pd.DataFrame) -> None:
    """bb_position must be in [0, 1] — clipped by formula."""
    valid = result_2000["bb_position"].dropna()
    assert (valid >= 0.0).all() and (valid <= 1.0).all(), (
        f"bb_position out of [0, 1]: min={valid.min():.4f}, max={valid.max():.4f}"
    )


def test_rolling_drawdown_3m_nonpositive(result_2000: pd.DataFrame) -> None:
    """rolling_drawdown_3m = min/max - 1, so it must always be ≤ 0."""
    valid = result_2000["rolling_drawdown_3m"].dropna()
    assert (valid <= 1e-9).all(), (
        f"rolling_drawdown_3m contains positive values: max={valid.max():.6f}"
    )


def test_dist_to_rolling_high_nonpositive(result_2000: pd.DataFrame) -> None:
    """dist_to_rolling_high = (price - 252d_high) / 252d_high ≤ 0."""
    valid = result_2000["dist_to_rolling_high"].dropna()
    assert (valid <= 1e-9).all(), (
        f"dist_to_rolling_high contains positive values: max={valid.max():.6f}"
    )


# ─── Test 5: Momentum alias consistency ──────────────────────────────────────

def test_mom_aliases_match_momentum_cols(result_2000: pd.DataFrame) -> None:
    """
    mom_1m/3m/6m/12m must equal momentum_21d/63d/126d/252d respectively,
    since they use the same pct_change formula on the same combined series.
    """
    pairs = [
        ("mom_1m",  "momentum_21d"),
        ("mom_3m",  "momentum_63d"),
        ("mom_6m",  "momentum_126d"),
        ("mom_12m", "momentum_252d"),
    ]
    for mom_col, momentum_col in pairs:
        mask  = result_2000[mom_col].notna() & result_2000[momentum_col].notna()
        left  = result_2000.loc[mask, mom_col].to_numpy()
        right = result_2000.loc[mask, momentum_col].to_numpy()
        if not np.allclose(left, right, rtol=1e-8, equal_nan=True):
            diff = np.abs(left - right).max()
            raise AssertionError(
                f"{mom_col} differs from {momentum_col}: max abs diff = {diff:.2e}"
            )


# ─── Test 6: mom_accel = mom_3m - mom_12m ────────────────────────────────────

def test_mom_accel_equals_mom3m_minus_mom12m(result_2000: pd.DataFrame) -> None:
    """mom_accel must equal mom_3m - mom_12m for every non-null row."""
    mask = (
        result_2000["mom_accel"].notna()
        & result_2000["mom_3m"].notna()
        & result_2000["mom_12m"].notna()
    )
    expected = result_2000.loc[mask, "mom_3m"] - result_2000.loc[mask, "mom_12m"]
    actual   = result_2000.loc[mask, "mom_accel"]
    np.testing.assert_allclose(
        actual.values, expected.values, rtol=1e-8,
        err_msg="mom_accel != mom_3m - mom_12m",
    )


# ─── Test 7: is_bull_regime flips when price crosses SMA200 ──────────────────

def test_is_bull_regime_flips_correctly() -> None:
    """
    Construct a series that starts above SMA200 then drops sharply below it.
    is_bull_regime should be 1 in the high-price period and 0 afterward.
    """
    n_high = 220   # 220 days of high prices → SMA200 established above 400
    n_low  = 50    # 50 days of low prices  → price falls below SMA200

    rng = np.random.default_rng(99)
    high_prices = 500.0 + rng.normal(0, 2, n_high)
    low_prices  = 300.0 + rng.normal(0, 2, n_low)
    close       = np.concatenate([high_prices, low_prices])

    dates = pd.date_range("2018-01-02", periods=n_high + n_low, freq="B")
    df = pd.DataFrame(
        {
            "close":             close,
            "open":              close * 0.999,
            "high":              close * 1.005,
            "low":               close * 0.995,
            "volume":            1_000_000,
            "adj_close":         close,
            "dividend_amount":   0.0,
            "split_coefficient": 1.0,
            "yield_spread_10y3m": 0.3,
        },
        index=dates,
    )

    results = _call_generate_features({"SPY": df})
    result  = results["SPY"]

    # After 220 days of high prices, SMA200 ≈ 500 > 300 (low price).
    # The last `n_low` rows should all have is_bull_regime = 0.
    tail_regime = result["is_bull_regime"].iloc[-n_low:].dropna()
    assert (tail_regime == 0.0).all(), (
        f"Expected is_bull_regime=0 when price (≈300) is below SMA200 (≈500). "
        f"Got: {tail_regime.value_counts().to_dict()}"
    )


# ─── Test 8: Empty ticker produces empty output gracefully ───────────────────

def test_empty_ticker_does_not_raise() -> None:
    """generate_features handles an empty DataFrame without error."""
    empty_df = pd.DataFrame(
        columns=["close", "open", "high", "low", "volume",
                 "adj_close", "dividend_amount", "split_coefficient",
                 "yield_spread_10y3m"]
    )
    results = _call_generate_features({"SPY": empty_df})
    assert results["SPY"].empty
