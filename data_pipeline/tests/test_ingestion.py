"""
data_pipeline/tests/test_ingestion.py
========================================
Tests for data_pipeline/tasks/ingestion.py — fetch_macro_data window logic.

[N2] Minimum-lookback-window regression test: fetch_macro_data must never
request a window narrower than _MIN_FRED_LOOKBACK_DAYS, regardless of how
recent last_dates is. A low-frequency (monthly) series has zero observations
inside a 2-3 day incremental window and silently comes back empty forever —
this is exactly the yield_spread_10y3m/TB3MS bug from the diagnosis, and the
same shape of bug for any future low-frequency series in fred_series.

No live network calls: fredapi.Fred is patched with a fake that mimics real
FRED behavior — get_series only returns observations that actually fall
inside [observation_start, observation_end].
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, List, Optional
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from data_pipeline.tasks.ingestion import fetch_macro_data, _MIN_FRED_LOOKBACK_DAYS


class _FakeFredMonthly:
    """Mimics fredapi.Fred for a single monthly series with one observation
    per calendar month, dated the 1st of each month — same shape as
    FEDFUNDS/TB3MS. get_series only returns rows inside the requested
    [observation_start, observation_end], exactly like the real FRED API."""

    def __init__(self, full_series: pd.Series):
        self._full_series = full_series
        self.calls: List[Dict] = []

    def get_series(self, series_id, observation_start=None, observation_end=None):
        self.calls.append(
            {
                "series_id": series_id,
                "observation_start": observation_start,
                "observation_end": observation_end,
            }
        )
        start = pd.Timestamp(observation_start)
        end = pd.Timestamp(observation_end)
        mask = (self._full_series.index >= start) & (self._full_series.index <= end)
        return self._full_series[mask].copy()


def _monthly_series(months_back: int = 24) -> pd.Series:
    today = pd.Timestamp(date.today())
    month_starts = pd.date_range(end=today, periods=months_back, freq="MS")
    return pd.Series(3.5, index=month_starts, name="rate_3m")


@pytest.fixture
def mock_get_run_logger():
    with patch("data_pipeline.tasks.ingestion.get_run_logger", return_value=MagicMock()):
        yield


@pytest.fixture
def mock_get_secret():
    with patch("data_pipeline.tasks.ingestion.get_secret", return_value="fake-key"):
        yield


class TestMinimumLookbackWindow:
    """[N2] fetch_macro_data debe garantizar un suelo de ventana hacia atrás,
    independientemente de lo reciente que sea last_dates."""

    def test_narrow_last_dates_still_reaches_monthly_observation(
        self, mock_get_run_logger, mock_get_secret
    ):
        """last_dates = ayer -> ventana 'natural' de un único día (hoy).
        Una serie mensual no tiene ninguna observación en un rango de 1 día
        salvo coincidencia exacta con el día de publicación — sin el suelo
        de N2 esto vendría vacío casi siempre."""
        fake_series = _monthly_series()
        fake_fred = _FakeFredMonthly(fake_series)

        last_dates = {"SPY": date.today() - timedelta(days=1)}

        with patch("data_pipeline.tasks.ingestion.Fred", return_value=fake_fred):
            result = fetch_macro_data.fn(
                last_dates=last_dates,
                fred_series=[{"id": "TB3MS", "name": "rate_3m"}],
            )

        assert not result.empty, (
            "fetch_macro_data devolvió vacío con last_dates reciente — "
            "el suelo de ventana mínima (N2) no se está aplicando."
        )
        assert result["rate_3m"].notna().any(), (
            "La ventana solicitada no alcanzó ninguna observación mensual."
        )

    def test_observation_start_never_narrower_than_floor(
        self, mock_get_run_logger, mock_get_secret
    ):
        fake_series = _monthly_series()
        fake_fred = _FakeFredMonthly(fake_series)

        last_dates = {"SPY": date.today() - timedelta(days=1)}

        with patch("data_pipeline.tasks.ingestion.Fred", return_value=fake_fred):
            fetch_macro_data.fn(
                last_dates=last_dates,
                fred_series=[{"id": "TB3MS", "name": "rate_3m"}],
            )

        assert fake_fred.calls, "get_series nunca se llamó."
        requested_start = date.fromisoformat(fake_fred.calls[0]["observation_start"])
        floor = date.today() - timedelta(days=_MIN_FRED_LOOKBACK_DAYS)
        assert requested_start <= floor, (
            f"observation_start={requested_start} es más reciente que el "
            f"suelo esperado {floor} (_MIN_FRED_LOOKBACK_DAYS="
            f"{_MIN_FRED_LOOKBACK_DAYS})."
        )

    def test_wide_last_dates_gap_is_not_shrunk(
        self, mock_get_run_logger, mock_get_secret
    ):
        """Si last_dates ya implica una ventana MÁS ANCHA que el suelo
        (p.ej. un ticker nuevo sin histórico reciente), el suelo no debe
        recortarla — solo actúa como mínimo, nunca como máximo."""
        fake_series = _monthly_series()
        fake_fred = _FakeFredMonthly(fake_series)

        wide_last_date = date.today() - timedelta(days=_MIN_FRED_LOOKBACK_DAYS + 200)
        last_dates = {"SPY": wide_last_date}

        with patch("data_pipeline.tasks.ingestion.Fred", return_value=fake_fred):
            fetch_macro_data.fn(
                last_dates=last_dates,
                fred_series=[{"id": "TB3MS", "name": "rate_3m"}],
            )

        requested_start = date.fromisoformat(fake_fred.calls[0]["observation_start"])
        assert requested_start == wide_last_date + timedelta(days=1)
