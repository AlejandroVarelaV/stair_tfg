"""Tests unitarios para compute_statistical_tests."""

import numpy as np
import pandas as pd
import pytest

from data_pipeline.tasks.validation import compute_statistical_tests


def test_stationary_series_detected():
    """White noise es estacionario. ADF debe detectarlo."""
    rng = np.random.default_rng(42)
    series = pd.Series(rng.normal(0, 0.01, 500))
    result = compute_statistical_tests(series)
    assert result["adf"]["is_stationary"] is True
    assert result["n_observations"] == 500


def test_nonstationary_series_detected():
    """Random walk NO es estacionario."""
    rng = np.random.default_rng(42)
    walk = pd.Series(np.cumsum(rng.normal(0, 1, 500)))
    result = compute_statistical_tests(walk)
    assert result["adf"]["is_stationary"] is False


def test_outliers_detected():
    """Serie con outlier artificial debe detectarlo."""
    series = pd.Series([0.01] * 200 + [5.0] + [0.01] * 199)
    result = compute_statistical_tests(series)
    assert result["outliers"]["n_outliers"] >= 1


def test_financial_returns_not_normal():
    """
    Distribución t con df=3 tiene kurtosis exceso ≈ 6 (muy leptocúrtica).
    Representa fat tails típicos de retornos financieros.
    """
    rng = np.random.default_rng(42)
    series = pd.Series(rng.standard_t(df=3, size=500) * 0.01)
    result = compute_statistical_tests(series)
    assert result["descriptive"]["kurtosis_excess"] > 2


def test_short_series_raises():
    """Menos de 30 obs debe lanzar ValueError."""
    series = pd.Series([0.01] * 25)
    with pytest.raises(ValueError):
        compute_statistical_tests(series)


def test_return_structure():
    """El dict de retorno contiene todas las claves requeridas."""
    rng = np.random.default_rng(0)
    series = pd.Series(rng.normal(0, 0.01, 200))
    result = compute_statistical_tests(series, series_name="test_col")
    assert result["series_name"] == "test_col"
    for key in ("descriptive", "adf", "kpss", "stationarity_conclusion",
                "jarque_bera", "outliers"):
        assert key in result, f"Falta clave: {key}"
    assert "is_stationary" in result["adf"]
    assert "is_stationary" in result["kpss"]
    assert "is_normal" in result["jarque_bera"]
    assert "n_outliers" in result["outliers"]


def test_nan_dropped():
    """NaN se eliminan antes de calcular; n_observations refleja la serie limpia."""
    rng = np.random.default_rng(1)
    clean = rng.normal(0, 0.01, 100)
    series = pd.Series(np.concatenate([clean, [np.nan] * 20]))
    result = compute_statistical_tests(series)
    assert result["n_observations"] == 100


def test_descriptive_stats_correct():
    """Media y std correctas para una serie conocida."""
    rng = np.random.default_rng(7)
    data = rng.normal(0.001, 0.02, 300)
    series = pd.Series(data)
    result = compute_statistical_tests(series)
    assert abs(result["descriptive"]["mean"] - float(data.mean())) < 1e-10
    assert abs(result["descriptive"]["std"] - float(data.std(ddof=1))) < 1e-10
