"""
tests/test_adj_close.py — Unit tests for _compute_adj_close_series.

Tests the pure function in isolation with synthetic data for:
  1. No corporate actions (adj_close == close)
  2. Single ordinary dividend
  3. Single 2-for-1 split
  4. Dividend + split in the same series
  5. Edge cases: single-row series, zero dividend, split=1.0

Run with:
  cd ~/TFG/version_final
  python -m pytest tests/test_adj_close.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data_pipeline.tasks.features import _compute_adj_close_series


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_df(
    close: list[float],
    dividends: list[float],
    splits: list[float],
    n_days: int = None,
) -> pd.DataFrame:
    """Build a synthetic DataFrame matching _compute_adj_close_series input."""
    n = n_days or len(close)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame(
        {
            "close":             close,
            "dividend_amount":   dividends,
            "split_coefficient": splits,
        },
        index=dates,
    )


def _rel_err(a: pd.Series, b: pd.Series) -> float:
    """Maximum absolute relative error between two Series."""
    return float(((a - b).abs() / b.abs()).max())


# ─────────────────────────────────────────────────────────────────────────────
# Test 1: No corporate actions — adj_close must equal close
# ─────────────────────────────────────────────────────────────────────────────

pytestmark = pytest.mark.slow

def test_no_events_adj_equals_close():
    """
    Without any dividends or splits, every adjustment factor is 1.0.
    cum_factor is uniformly 1.0, so adj_close = close exactly.
    """
    close = [100.0, 101.0, 102.0, 103.0, 104.0]
    df    = _make_df(close, [0.0]*5, [1.0]*5)
    result = _compute_adj_close_series(df)

    pd.testing.assert_series_equal(
        result.rename(None),
        pd.Series(close, index=df.index),
        check_names=False,
        rtol=1e-6,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 2: Single ordinary dividend
# ─────────────────────────────────────────────────────────────────────────────

def test_single_dividend():
    """
    5-day series. Dividend of 2.0 paid on day 3 (index 2).

    Expected behaviour (backward adjustment):
      - Day 3 onwards: adj_close = close (most recent anchor)
      - Days 0-1: adj_close = close * factor, where factor < 1.0

    The dividend factor on day 2 is: (close[2] - div[2]) / close[2]
    Shifted one period forward, it applies to days 0-1.

    Normalization anchors the last day: adj_close[-1] = close[-1].
    """
    close    = [100.0, 100.0, 100.0, 100.0, 100.0]
    divs     = [0.0,   0.0,   2.0,   0.0,   0.0  ]
    splits   = [1.0]*5

    df     = _make_df(close, divs, splits)
    result = _compute_adj_close_series(df)

    # Last day anchor: adj_close[-1] == close[-1]
    assert abs(result.iloc[-1] - close[-1]) < 1e-6, (
        f"Last day adj_close should equal close. Got {result.iloc[-1]}"
    )

    # Days before the dividend should have LOWER adj_close than close
    # because the dividend payment inflates the pre-ex-date price.
    assert result.iloc[0] < close[0], (
        f"Pre-dividend adj_close should be < close. "
        f"Got adj={result.iloc[0]:.4f}, close={close[0]}"
    )
    assert result.iloc[1] < close[1], (
        f"Pre-dividend adj_close[1] should be < close[1]."
    )

    # Days on and after ex-date have no adjustment
    assert abs(result.iloc[2] - close[2]) < 1e-6
    assert abs(result.iloc[3] - close[3]) < 1e-6
    assert abs(result.iloc[4] - close[4]) < 1e-6

    # The adjustment factor magnitude: (100-2)/100 = 0.98 applied to days 0-1
    expected_factor = (100.0 - 2.0) / 100.0   # 0.98
    assert abs(result.iloc[0] - close[0] * expected_factor) < 1e-4, (
        f"Expected adj_close[0] ≈ {close[0] * expected_factor:.4f}, "
        f"got {result.iloc[0]:.4f}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 3: Single 2-for-1 split
# ─────────────────────────────────────────────────────────────────────────────

def test_single_split_2for1():
    """
    5-day series. 2-for-1 split on day 2 (split_coefficient=2.0).

    KEY BEHAVIOUR: yfinance with auto_adjust=False returns Close ALREADY
    split-adjusted. A 2:1 split does not create a price discontinuity in
    the Close series — prices are uniformly on the post-split scale.

    Therefore _compute_adj_close_series does NOT apply the split factor:
      - split_coefficient is stored for EVENT DETECTION only.
      - The formula uses only (close - dividend) / close.
      - With no dividends, daily_factor = 1.0 everywhere.
      - cum_factor = 1.0 everywhere.
      - adj_close = close exactly.

    This test verifies that split_coefficient does NOT cause a price
    adjustment (which would be a double-adjustment bug).
    """
    close  = [100.0, 100.0, 100.0, 100.0, 100.0]
    divs   = [0.0]*5
    splits = [1.0, 1.0, 2.0, 1.0, 1.0]  # split on day 2

    df     = _make_df(close, divs, splits)
    result = _compute_adj_close_series(df)

    # No dividends → daily_factor = 1.0 everywhere → adj_close = close.
    # split_coefficient is IGNORED by the formula (yfinance already applied it).
    # split_coefficient must NOT shift adj_close away from close.
    # If this assertion fails, the formula is double-adjusting for splits.
    pd.testing.assert_series_equal(
        result.rename(None),
        pd.Series(close, index=df.index),
        check_names=False,
        rtol=1e-6,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 4: Dividend + split in the same series
# ─────────────────────────────────────────────────────────────────────────────

def test_dividend_and_split_combined():
    """
    8-day series:
      - Dividend of 1.0 on day 2
      - 2-for-1 split on day 5 (split_coefficient=2.0)

    KEY: split_coefficient is NOT applied in the formula (yfinance already
    delivers split-adjusted Close). Only the dividend adjusts pre-event prices.

    With close=100 everywhere (uniform, split already in prices):
      - Days after div (including div date): adj_close = close = 100
      - Days before div (0 and 1): adj_close = close * div_factor
        div_factor = (100 - 1) / 100 = 0.99
      - split_coefficient has NO effect on adj_close
    """
    close  = [100.0]*8
    divs   = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    splits = [1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0]

    df     = _make_df(close, divs, splits)
    result = _compute_adj_close_series(df)

    # Anchor: last day equals close
    assert result.iloc[-1] == pytest.approx(close[-1], rel=1e-6)

    # split_coefficient is IGNORED — only dividend adjusts prices
    div_factor = (100.0 - 1.0) / 100.0  # 0.99 (no split_factor)

    assert result.iloc[0] == pytest.approx(
        close[0] * div_factor, rel=1e-4
    ), (
        f"Pre-dividend adj_close[0] wrong: {result.iloc[0]:.4f}. "
        f"Expected {close[0] * div_factor:.4f} (dividend-only, no split)."
    )
    assert result.iloc[1] == pytest.approx(close[1] * div_factor, rel=1e-4)

    # Days on/after dividend (including split date): adj_close = close
    for i in range(2, 8):
        assert result.iloc[i] == pytest.approx(close[i], rel=1e-6), (
            f"Post-dividend adj_close[{i}] should equal close."
        )

    assert (result > 0).all(), "adj_close must be positive everywhere"


# ─────────────────────────────────────────────────────────────────────────────
# Test 5: Single-row series
# ─────────────────────────────────────────────────────────────────────────────

def test_single_row():
    """
    Edge case: a 1-row DataFrame. adj_close must equal close (no prior event).
    """
    df = _make_df([500.0], [0.0], [1.0], n_days=1)
    result = _compute_adj_close_series(df)

    assert len(result) == 1
    assert result.iloc[0] == pytest.approx(500.0, rel=1e-6)


# ─────────────────────────────────────────────────────────────────────────────
# Test 6: Empty DataFrame
# ─────────────────────────────────────────────────────────────────────────────

def test_empty_dataframe():
    """Empty input must return empty Series without raising."""
    df     = pd.DataFrame(columns=["close", "dividend_amount", "split_coefficient"])
    result = _compute_adj_close_series(df)

    assert isinstance(result, pd.Series)
    assert len(result) == 0


# ─────────────────────────────────────────────────────────────────────────────
# Test 7: Missing required column raises KeyError
# ─────────────────────────────────────────────────────────────────────────────

def test_missing_column_raises():
    """If close is missing, function must raise KeyError immediately."""
    df = pd.DataFrame(
        {"dividend_amount": [0.0], "split_coefficient": [1.0]},
        index=pd.date_range("2020-01-01", periods=1),
    )
    with pytest.raises(KeyError, match="close"):
        _compute_adj_close_series(df)


# ─────────────────────────────────────────────────────────────────────────────
# Test 8: Non-positive close raises ValueError
# ─────────────────────────────────────────────────────────────────────────────

def test_nonpositive_close_raises():
    """Zero or negative close price must raise ValueError."""
    df = _make_df([100.0, 0.0, 100.0], [0.0]*3, [1.0]*3)
    with pytest.raises(ValueError, match="non-positive"):
        _compute_adj_close_series(df)


# ─────────────────────────────────────────────────────────────────────────────
# Test 9: Idempotency — calling twice with same inputs gives same result
# ─────────────────────────────────────────────────────────────────────────────

def test_idempotent():
    """
    _compute_adj_close_series is a pure function: same inputs, same output.
    Calling it twice on the same DataFrame must produce identical results.
    """
    close  = [100.0, 101.0, 99.0, 103.0, 102.0]
    divs   = [0.0,   1.5,   0.0,  0.0,   0.0  ]
    splits = [1.0]*5

    df = _make_df(close, divs, splits)
    r1 = _compute_adj_close_series(df)
    r2 = _compute_adj_close_series(df)

    pd.testing.assert_series_equal(r1, r2)


# ─────────────────────────────────────────────────────────────────────────────
# Test 10: Realistic SPY-like values — smoke test
# ─────────────────────────────────────────────────────────────────────────────

def test_realistic_spy_values():
    """
    Smoke test with SPY-like prices and a typical quarterly dividend.

    SPY quarterly dividend ≈ $1.50 on a $500 price (~0.3% yield per quarter).
    The adjustment factor ≈ (500 - 1.5) / 500 = 0.997.
    Pre-dividend prices should be 0.3% lower than close.
    """
    n      = 10
    close  = [500.0 + i * 0.5 for i in range(n)]
    divs   = [0.0]*n
    splits = [1.0]*n

    # Dividend on day 5
    divs[5] = 1.50

    df     = _make_df(close, divs, splits)
    result = _compute_adj_close_series(df)

    # Last row: adj_close == close
    assert result.iloc[-1] == pytest.approx(close[-1], rel=1e-6)

    # Pre-dividend rows: adj_close < close (discount applied)
    for i in range(5):
        assert result.iloc[i] < close[i], (
            f"Pre-dividend adj_close[{i}]={result.iloc[i]:.4f} "
            f"should be < close={close[i]:.4f}"
        )

    # Post-dividend rows (including ex-date): adj_close == close
    for i in range(5, n):
        assert result.iloc[i] == pytest.approx(close[i], rel=1e-6), (
            f"Post-dividend adj_close[{i}] should equal close"
        )

    # Adjustment magnitude: roughly 1.5/500 = 0.3% per pre-div row
    factor = (close[5] - 1.5) / close[5]
    assert result.iloc[0] == pytest.approx(close[0] * factor, rel=1e-4)
