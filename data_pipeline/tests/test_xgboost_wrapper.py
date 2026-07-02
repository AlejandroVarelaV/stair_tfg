"""
tests/test_xgboost_wrapper.py
==============================
Tests de regresión para los wrappers XGBoostForecast y XGBoostClassifierModel
después de añadir reg_alpha, reg_lambda y gamma (P1 del Prompt D).

Verifican que los parámetros lleguen al booster subyacente, que get_params()
los exponga correctamente y que set_params() aplique validación de rangos.

También cubre P2: RandomForestForecast.get_params() incluye oob_score.

Ejecutar:
  pytest tests/test_xgboost_wrapper.py -v
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_pipeline.ml.models.random_forest import RandomForestForecast
from data_pipeline.ml.models.xgboost_clf import XGBoostClassifierModel
from data_pipeline.ml.models.xgboost_model import XGBoostForecast


# =========================================================================== #
# Fixtures                                                                      #
# =========================================================================== #

@pytest.fixture
def small_reg_data():
    """Dataset mínimo para entrenamiento de regresión (80 muestras)."""
    np.random.seed(0)
    n = 80
    X = pd.DataFrame(
        np.random.randn(n, 5),
        columns=[f"f{i}" for i in range(5)],
    )
    y = pd.Series(np.random.randn(n) * 0.01, name="ret")
    return X, y


@pytest.fixture
def small_clf_data():
    """Dataset mínimo para entrenamiento de clasificación (80 muestras)."""
    np.random.seed(1)
    n = 80
    X = pd.DataFrame(
        np.random.randn(n, 5),
        columns=[f"f{i}" for i in range(5)],
    )
    y = pd.Series((np.random.randn(n) > 0).astype(int), name="dir")
    return X, y


# =========================================================================== #
# P1 — XGBoostForecast                                                          #
# =========================================================================== #

pytestmark = pytest.mark.slow

class TestXGBoostForecastRegAlpha:

    def test_default_values_are_zero_one_zero(self):
        model = XGBoostForecast()
        assert model.reg_alpha  == 0.0
        assert model.reg_lambda == 1.0
        assert model.gamma      == 0.0

    def test_get_params_includes_all_three(self):
        model = XGBoostForecast(reg_alpha=0.1, reg_lambda=2.0, gamma=0.5)
        p = model.get_params()
        assert p["reg_alpha"]  == 0.1
        assert p["reg_lambda"] == 2.0
        assert p["gamma"]      == 0.5

    def test_set_params_updates_values(self):
        model = XGBoostForecast()
        model.set_params(reg_alpha=0.3, reg_lambda=0.5, gamma=0.2)
        assert model.reg_alpha  == 0.3
        assert model.reg_lambda == 0.5
        assert model.gamma      == 0.2

    def test_set_params_negative_reg_alpha_raises(self):
        model = XGBoostForecast()
        with pytest.raises(ValueError, match="reg_alpha"):
            model.set_params(reg_alpha=-0.1)

    def test_set_params_negative_reg_lambda_raises(self):
        model = XGBoostForecast()
        with pytest.raises(ValueError, match="reg_lambda"):
            model.set_params(reg_lambda=-1.0)

    def test_set_params_negative_gamma_raises(self):
        model = XGBoostForecast()
        with pytest.raises(ValueError, match="gamma"):
            model.set_params(gamma=-0.01)

    def test_params_reach_booster_after_fit(self, small_reg_data):
        """Los tres parámetros deben aparecer en el booster entrenado."""
        X, y = small_reg_data
        model = XGBoostForecast(reg_alpha=0.5, reg_lambda=2.5, gamma=0.3)
        model.fit(X, y)

        cfg = model._model.get_params()
        assert cfg["reg_alpha"]  == pytest.approx(0.5)
        assert cfg["reg_lambda"] == pytest.approx(2.5)
        assert cfg["gamma"]      == pytest.approx(0.3)

    def test_round_trip_via_get_set_params(self, small_reg_data):
        """get_params() → set_params() sobre una instancia nueva es idempotente."""
        X, y = small_reg_data
        original = XGBoostForecast(reg_alpha=0.7, reg_lambda=3.0, gamma=0.1)
        original.fit(X, y)

        clone = XGBoostForecast()
        clone.set_params(**original.get_params())
        clone.fit(X, y)

        assert clone.reg_alpha  == 0.7
        assert clone.reg_lambda == 3.0
        assert clone.gamma      == 0.1


# =========================================================================== #
# P1 — XGBoostClassifierModel                                                   #
# =========================================================================== #

class TestXGBoostClassifierModelRegAlpha:

    def test_default_values_are_zero_one_zero(self):
        model = XGBoostClassifierModel()
        assert model.reg_alpha  == 0.0
        assert model.reg_lambda == 1.0
        assert model.gamma      == 0.0

    def test_get_params_includes_all_three(self):
        model = XGBoostClassifierModel(reg_alpha=0.2, reg_lambda=1.5, gamma=0.4)
        p = model.get_params()
        assert p["reg_alpha"]  == 0.2
        assert p["reg_lambda"] == 1.5
        assert p["gamma"]      == 0.4

    def test_set_params_updates_values(self):
        model = XGBoostClassifierModel()
        model.set_params(reg_alpha=0.6, reg_lambda=0.8, gamma=0.05)
        assert model.reg_alpha  == 0.6
        assert model.reg_lambda == 0.8
        assert model.gamma      == 0.05

    def test_set_params_negative_gamma_raises(self):
        model = XGBoostClassifierModel()
        with pytest.raises(ValueError, match="gamma"):
            model.set_params(gamma=-1.0)

    def test_params_reach_booster_after_fit(self, small_clf_data):
        """Los tres parámetros deben aparecer en el booster del clasificador."""
        X, y = small_clf_data
        model = XGBoostClassifierModel(
            reg_alpha=0.4, reg_lambda=2.0, gamma=0.15,
            early_stopping_rounds=5,
        )
        model.fit(X, y)

        cfg = model._model.get_params()
        assert cfg["reg_alpha"]  == pytest.approx(0.4)
        assert cfg["reg_lambda"] == pytest.approx(2.0)
        assert cfg["gamma"]      == pytest.approx(0.15)

    def test_set_params_invalidates_fitted_model(self, small_clf_data):
        """Cualquier set_params() tras fit() debe poner _is_fitted=False."""
        X, y = small_clf_data
        model = XGBoostClassifierModel()
        model.fit(X, y)
        assert model._is_fitted is True

        model.set_params(reg_alpha=0.1)
        assert model._is_fitted is False


# =========================================================================== #
# P2 — RandomForestForecast.get_params() incluye oob_score                     #
# =========================================================================== #

class TestRandomForestGetParamsOobScore:

    def test_get_params_includes_oob_score_true(self):
        model = RandomForestForecast(oob_score=True)
        assert "oob_score" in model.get_params()
        assert model.get_params()["oob_score"] is True

    def test_get_params_includes_oob_score_false(self):
        model = RandomForestForecast(oob_score=False)
        assert model.get_params()["oob_score"] is False

    def test_round_trip_preserves_oob_score(self):
        """model_class(**model.get_params()) debe funcionar sin TypeError."""
        model = RandomForestForecast(oob_score=True)
        params = model.get_params()
        clone = RandomForestForecast(**params)
        assert clone.oob_score is True

    def test_set_params_oob_score_updates_value(self):
        model = RandomForestForecast(oob_score=True)
        model.set_params(oob_score=False)
        assert model.oob_score is False
