"""
tests/test_metrics_sharpe.py
==============================
Tests del módulo data_pipeline/ml/metrics_sharpe.py (Fase 1, Prompt D).

Cubre:
  - Cálculo correcto del Sharpe para señal positiva consistente.
  - Varianza nula → retorna 0.0 (no NaN, no excepción).
  - Corrección de retornos solapados (horizon > 1).
  - Adaptador XGBoost feval → tupla ("sharpe", float).
  - Scorer sklearn compatible con cross_val_score.
  - Casos borde: observaciones insuficientes, NaNs, señal perfecta inversa.

Ejecutar:
  pytest tests/test_metrics_sharpe.py -v
"""

from __future__ import annotations

import os
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_pipeline.ml.metrics_sharpe import (
    _ANNUALIZATION_BY_GRANULARITY,
    make_sharpe_scorer,
    sharpe_from_predictions,
    sharpe_xgboost_feval,
)


# =========================================================================== #
# Helpers                                                                       #
# =========================================================================== #

def _make_positive_signal(n: int = 100, seed: int = 42) -> tuple:
    """Genera predicciones positivas y retornos positivos consistentes."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 0.002, n)
    y_true = 0.005 + noise           # retornos con deriva positiva
    y_pred = 0.004 + rng.normal(0, 0.001, n)  # predicciones positivas
    return y_true, y_pred


# =========================================================================== #
# Test 1 — Señal positiva consistente produce Sharpe > 0                       #
# =========================================================================== #

def test_sharpe_from_predictions_positive_signal():
    """Predicciones positivas con retornos positivos → Sharpe > 0."""
    y_true, y_pred = _make_positive_signal(n=120)
    result = sharpe_from_predictions(y_true, y_pred, horizon_days=1)
    assert isinstance(result, float)
    assert result > 0.0, f"Sharpe debería ser > 0, got {result}"


# =========================================================================== #
# Test 2 — Varianza nula devuelve 0.0, no NaN ni excepción                     #
# =========================================================================== #

def test_sharpe_zero_variance_returns_zero():
    """Si la posición es siempre cero, los retornos de la estrategia son
    todos 0 → varianza exactamente 0 → Sharpe = 0.0 (no NaN, no excepción)."""
    # y_pred = 0 → position = clip(0, -1, 1) = 0 → strategy_returns = 0 * y_true = 0
    y_true = np.ones(50) * 0.01
    y_pred = np.zeros(50)
    result = sharpe_from_predictions(y_true, y_pred, horizon_days=1)
    assert result == 0.0
    assert not np.isnan(result)


# =========================================================================== #
# Test 3 — Corrección de retornos solapados (horizon > 1)                      #
# =========================================================================== #

def test_sharpe_with_overlapping_horizons_corrected():
    """
    La corrección de solapamiento equivale a usar sqrt(252/h) en lugar de
    sqrt(252) para anualizar. Para los mismos retornos, horizon=5 da un Sharpe
    anualizado menor que horizon=1 porque hay menos períodos de 5 días/año
    (252/5=50.4 vs 252), penalizando correctamente la menor frecuencia de
    señales independientes.
    """
    rng = np.random.default_rng(7)
    n = 150
    y_true = 0.005 + rng.normal(0, 0.002, n)
    y_pred = 0.004 + rng.normal(0, 0.001, n)

    sharpe_h1 = sharpe_from_predictions(y_true, y_pred, horizon_days=1)
    sharpe_h5 = sharpe_from_predictions(y_true, y_pred, horizon_days=5)

    # sqrt(252/5) / sqrt(252) = 1/sqrt(5) ≈ 0.447 → h5 debería ser ~44.7% de h1
    expected_ratio = np.sqrt(1.0 / 5.0)
    actual_ratio = sharpe_h5 / sharpe_h1

    assert sharpe_h5 < sharpe_h1, (
        f"Sharpe con horizon=5 debe ser < horizon=1. h1={sharpe_h1:.4f}, h5={sharpe_h5:.4f}"
    )
    assert abs(actual_ratio - expected_ratio) < 0.001, (
        f"La ratio h5/h1 debería ser ~{expected_ratio:.4f}, got {actual_ratio:.4f}"
    )


# =========================================================================== #
# Test 4 — Adaptador XGBoost feval devuelve tupla correcta                     #
# =========================================================================== #

def test_sharpe_xgboost_feval_returns_correct_tuple():
    """sharpe_xgboost_feval(h) debe devolver ("sharpe", float) positivo."""
    rng = np.random.default_rng(3)
    n = 80
    preds  = 0.003 + rng.normal(0, 0.001, n)
    labels = 0.004 + rng.normal(0, 0.002, n)

    # Mock de DMatrix — solo necesita get_label()
    dtrain_mock = MagicMock()
    dtrain_mock.get_label.return_value = labels

    feval = sharpe_xgboost_feval(horizon_days=5)
    name, value = feval(preds, dtrain_mock)

    assert name == "sharpe", f"El nombre debe ser 'sharpe', got '{name}'"
    assert isinstance(value, float)
    assert np.isfinite(value)


def test_sharpe_xgboost_feval_different_horizons_return_different_values():
    """Distintos horizon_days producen distintos valores de Sharpe."""
    rng = np.random.default_rng(9)
    n = 80
    preds  = 0.003 + rng.normal(0, 0.001, n)
    labels = 0.005 + rng.normal(0, 0.002, n)

    dtrain_mock = MagicMock()
    dtrain_mock.get_label.return_value = labels

    _, v1  = sharpe_xgboost_feval(horizon_days=1)(preds, dtrain_mock)
    _, v21 = sharpe_xgboost_feval(horizon_days=21)(preds, dtrain_mock)

    assert v1 != v21, "Distintos horizontes deben producir distintos Sharpe"


# =========================================================================== #
# Test 5 — Scorer sklearn compatible con cross_val_score                        #
# =========================================================================== #

def test_sharpe_scorer_compatible_with_sklearn():
    """make_sharpe_scorer() debe funcionar con cross_val_score sin error."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import TimeSeriesSplit, cross_val_score

    rng = np.random.default_rng(11)
    n = 100
    X = rng.normal(0, 1, (n, 4))
    y = rng.normal(0.002, 0.01, n)

    scorer = make_sharpe_scorer(horizon_days=1)
    rf = RandomForestRegressor(n_estimators=10, random_state=42)
    tscv = TimeSeriesSplit(n_splits=3)

    scores = cross_val_score(rf, X, y, cv=tscv, scoring=scorer)

    assert len(scores) == 3
    assert all(np.isfinite(s) for s in scores), f"Scores con NaN/Inf: {scores}"


# =========================================================================== #
# Tests de casos borde                                                           #
# =========================================================================== #

def test_sharpe_insufficient_observations_returns_zero():
    """Con menos de 30 observaciones, sharpe_from_predictions devuelve 0.0."""
    y_true = np.ones(20) * 0.01
    y_pred = np.ones(20) * 0.01
    result = sharpe_from_predictions(y_true, y_pred, horizon_days=1)
    assert result == 0.0


def test_sharpe_with_nan_inputs_returns_zero():
    """NaNs en las entradas no deben propagar NaN al resultado."""
    rng = np.random.default_rng(5)
    n = 60
    y_true = rng.normal(0.003, 0.005, n).tolist()
    y_pred = rng.normal(0.002, 0.003, n).tolist()
    # Introducir NaNs
    y_true[5]  = float("nan")
    y_pred[10] = float("nan")
    result = sharpe_from_predictions(
        np.array(y_true), np.array(y_pred), horizon_days=1
    )
    assert np.isfinite(result), f"Resultado no finito: {result}"


def test_sharpe_perfectly_wrong_signal_is_negative():
    """Un modelo que predice perfectamente al revés produce Sharpe < 0."""
    rng = np.random.default_rng(13)
    n = 100
    y_true = 0.005 + rng.normal(0, 0.002, n)
    y_pred = -y_true  # predicciones exactamente opuestas

    result = sharpe_from_predictions(y_true, y_pred, horizon_days=1)
    assert result < 0.0, f"Señal invertida debería dar Sharpe < 0, got {result}"


def test_sharpe_scorer_is_greater_is_better():
    """El scorer sklearn debe tener greater_is_better=True."""
    scorer = make_sharpe_scorer(horizon_days=1)
    # sklearn expone el signo via _sign: +1 = greater_is_better
    assert scorer._sign == 1, "El scorer debe maximizar (sign=+1)"


# =========================================================================== #
# Tests de anualización por granularidad                                        #
# =========================================================================== #

def test_annualization_by_granularity_constants():
    """_ANNUALIZATION_BY_GRANULARITY debe tener los tres factores correctos."""
    assert set(_ANNUALIZATION_BY_GRANULARITY.keys()) == {"daily", "weekly", "monthly"}
    assert _ANNUALIZATION_BY_GRANULARITY["daily"]   == 252.0
    assert _ANNUALIZATION_BY_GRANULARITY["weekly"]  == 52.0
    assert _ANNUALIZATION_BY_GRANULARITY["monthly"] == 12.0


def test_annualization_factor_scales_sharpe_correctly():
    """
    Con annualization_factor=12 (monthly) vs 252 (daily), el Sharpe escala
    exactamente por sqrt(12/252). Esto verifica que el factor se honra en
    sharpe_from_predictions y no queda ignorado.
    """
    rng = np.random.default_rng(77)
    n = 120
    y_true = 0.005 + rng.normal(0, 0.002, n)
    y_pred = 0.004 + rng.normal(0, 0.001, n)

    # horizon=1 para que la corrección de solapamiento sea idéntica en ambos casos
    sharpe_daily   = sharpe_from_predictions(y_true, y_pred, horizon_days=1, annualization_factor=252.0)
    sharpe_monthly = sharpe_from_predictions(y_true, y_pred, horizon_days=1, annualization_factor=12.0)

    expected_ratio = np.sqrt(12.0 / 252.0)
    actual_ratio   = sharpe_monthly / sharpe_daily

    assert abs(actual_ratio - expected_ratio) < 1e-10, (
        f"Ratio monthly/daily debería ser sqrt(12/252)={expected_ratio:.6f}, got {actual_ratio:.6f}"
    )
