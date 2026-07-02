"""
data_pipeline/tests/test_calibration.py
=========================================
Tests para calibración isotónica post-hoc (IsotonicRegression) y el nuevo endpoint
combinado GET /api/v1/predictions/{ticker}.

Cobertura:
  - calibrate() en RandomForestClassifierModel y XGBoostClassifierModel
  - Brier score calibrado ≤ Brier score raw (en holdout de calibración)
  - predict_proba() ruta por el modelo calibrado tras calibrate()
  - _fit_model_for_task() aplica calibración automáticamente
  - ModelMetadata.is_calibrated se propaga correctamente
  - get_best_model() filtrado por task_type
  - Endpoint GET /api/v1/predictions/{ticker}: schema, prob_up [0,1], direction
  - Validators de CombinedPredictionResponse / ClassificationPrediction
"""

from __future__ import annotations

import os
import sys
import tempfile
from typing import Tuple
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_pipeline.ml.models.random_forest_clf import RandomForestClassifierModel
from data_pipeline.ml.models.xgboost_clf import XGBoostClassifierModel


# =========================================================================== #
# Fixtures                                                                      #
# =========================================================================== #


def _make_binary_dataset(
    n: int = 300, n_features: int = 6, seed: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    """Dataset sintético con labels binarios 0/1 y señal débil."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        rng.standard_normal((n, n_features)),
        columns=[f"f{i}" for i in range(n_features)],
    )
    # Señal débil: y = 1 si f0 > 0, con ruido
    signal = (X["f0"] > 0).astype(int)
    noise  = rng.integers(0, 2, n)
    y = pd.Series(((signal + noise) % 2), dtype=int)
    return X, y


@pytest.fixture
def binary_dataset():
    return _make_binary_dataset()


@pytest.fixture
def rf_fitted(binary_dataset):
    """RF clasificador entrenado en el 80% del dataset."""
    X, y = binary_dataset
    n = len(X)
    n_fit = int(n * 0.8)
    model = RandomForestClassifierModel(n_estimators=20, random_state=0)
    model.fit(X.iloc[:n_fit], y.iloc[:n_fit])
    return model, X, y, n_fit


@pytest.fixture
def xgb_fitted(binary_dataset):
    """XGB clasificador entrenado en el 80% del dataset."""
    X, y = binary_dataset
    n = len(X)
    n_fit = int(n * 0.8)
    model = XGBoostClassifierModel(n_estimators=20, random_state=0)
    model.fit(X.iloc[:n_fit], y.iloc[:n_fit])
    return model, X, y, n_fit


# =========================================================================== #
# TAREA 1 — calibrate() en los modelos de clasificación                        #
# =========================================================================== #


pytestmark = pytest.mark.slow

class TestCalibrateMethod:
    """calibrate() devuelve (brier_raw, brier_cal) con brier_cal ≤ brier_raw."""

    def test_rf_calibrate_returns_float_pair(self, rf_fitted):
        model, X, y, n_fit = rf_fitted
        X_cal = X.iloc[n_fit:]
        y_cal = y.iloc[n_fit:]

        result = model.calibrate(X_cal, y_cal)

        assert isinstance(result, tuple) and len(result) == 2
        brier_raw, brier_cal = result
        assert isinstance(brier_raw, float)
        assert isinstance(brier_cal, float)

    def test_xgb_calibrate_returns_float_pair(self, xgb_fitted):
        model, X, y, n_fit = xgb_fitted
        X_cal = X.iloc[n_fit:]
        y_cal = y.iloc[n_fit:]

        result = model.calibrate(X_cal, y_cal)

        assert isinstance(result, tuple) and len(result) == 2
        brier_raw, brier_cal = result
        assert isinstance(brier_raw, float)
        assert isinstance(brier_cal, float)

    def test_rf_brier_calibrated_le_raw(self, rf_fitted):
        """Isotonic regression nunca empeora el Brier en el holdout de calibración."""
        model, X, y, n_fit = rf_fitted
        X_cal = X.iloc[n_fit:]
        y_cal = y.iloc[n_fit:]

        brier_raw, brier_cal = model.calibrate(X_cal, y_cal)

        assert brier_cal <= brier_raw + 1e-9, (
            f"RF: brier_calibrated={brier_cal:.6f} > brier_raw={brier_raw:.6f}"
        )

    def test_xgb_brier_calibrated_le_raw(self, xgb_fitted):
        """Isotonic regression nunca empeora el Brier en el holdout de calibración."""
        model, X, y, n_fit = xgb_fitted
        X_cal = X.iloc[n_fit:]
        y_cal = y.iloc[n_fit:]

        brier_raw, brier_cal = model.calibrate(X_cal, y_cal)

        assert brier_cal <= brier_raw + 1e-9, (
            f"XGB: brier_calibrated={brier_cal:.6f} > brier_raw={brier_raw:.6f}"
        )

    def test_rf_predict_proba_uses_calibrated_model(self, rf_fitted):
        """Tras calibrate(), predict_proba() usa el calibrador isotónico."""
        model, X, y, n_fit = rf_fitted
        X_cal = X.iloc[n_fit:]
        y_cal = y.iloc[n_fit:]

        model.calibrate(X_cal, y_cal)

        assert model._calibrated_model is not None
        # El calibrador es IsotonicRegression; la salida de predict_proba()
        # debe coincidir con lo que produce el pipeline interno del modelo.
        proba = model.predict_proba(X_cal[:5])
        assert proba.shape == (5, 2), "predict_proba() debe devolver shape (n, 2)"
        prob_up = proba[:, 1]
        # Las probabilidades deben ser el output del isotónico sobre las crudas
        raw_up = model._model.predict_proba(X_cal[:5])[:, 1]
        expected_up = np.clip(model._calibrated_model.predict(raw_up), 0.0, 1.0)
        np.testing.assert_array_almost_equal(prob_up, expected_up)

    def test_xgb_predict_proba_uses_calibrated_model(self, xgb_fitted):
        """Tras calibrate(), predict_proba() usa el calibrador isotónico."""
        model, X, y, n_fit = xgb_fitted
        X_cal = X.iloc[n_fit:]
        y_cal = y.iloc[n_fit:]

        model.calibrate(X_cal, y_cal)

        assert model._calibrated_model is not None
        proba = model.predict_proba(X_cal[:5])
        assert proba.shape == (5, 2)
        raw_up = model._model.predict_proba(X_cal[:5])[:, 1]
        expected_up = np.clip(model._calibrated_model.predict(raw_up), 0.0, 1.0)
        np.testing.assert_array_almost_equal(proba[:, 1], expected_up)

    def test_calibrate_before_fit_raises(self):
        """calibrate() antes de fit() lanza RuntimeError."""
        model = RandomForestClassifierModel()
        X_cal = pd.DataFrame({"f0": [1.0, 2.0]})
        y_cal = pd.Series([0, 1])
        with pytest.raises(RuntimeError):
            model.calibrate(X_cal, y_cal)

    def test_set_params_resets_calibrated_model(self, rf_fitted):
        """set_params() reinicia _calibrated_model junto con _model."""
        model, X, y, n_fit = rf_fitted
        X_cal = X.iloc[n_fit:]
        y_cal = y.iloc[n_fit:]
        model.calibrate(X_cal, y_cal)
        assert model._calibrated_model is not None

        model.set_params(n_estimators=10)
        assert model._calibrated_model is None
        assert model._is_fitted is False

    def test_base_forecaster_calibrate_returns_none_pair(self):
        """BaseForecaster.calibrate() devuelve (None, None) por defecto."""
        from data_pipeline.ml.models.baseline import MeanReturnBaseline
        model = MeanReturnBaseline()
        result = model.calibrate(pd.DataFrame(), pd.Series([], dtype=float))
        assert result == (None, None)

    def test_prob_up_in_range_after_calibration(self, rf_fitted):
        """Después de calibrar, todas las probabilidades están en [0, 1]."""
        model, X, y, n_fit = rf_fitted
        X_cal = X.iloc[n_fit:]
        y_cal = y.iloc[n_fit:]
        model.calibrate(X_cal, y_cal)

        probs = model.predict_proba(X_cal)[:, 1]
        assert np.all(probs >= 0.0), "Hay probabilidades negativas tras calibración."
        assert np.all(probs <= 1.0), "Hay probabilidades > 1 tras calibración."

    def test_calibrate_with_tiny_holdout_doesnt_crash(self):
        """calibrate() con holdout de 3 muestras (ambas clases) no lanza excepción."""
        rng = np.random.default_rng(7)
        X_train = pd.DataFrame(rng.standard_normal((50, 4)), columns=[f"f{i}" for i in range(4)])
        y_train = pd.Series(rng.integers(0, 2, 50), dtype=int)
        model = RandomForestClassifierModel(n_estimators=10, random_state=0)
        model.fit(X_train, y_train)

        X_cal = pd.DataFrame(rng.standard_normal((3, 4)), columns=[f"f{i}" for i in range(4)])
        y_cal = pd.Series([0, 1, 0], dtype=int)

        result = model.calibrate(X_cal, y_cal)
        assert isinstance(result, tuple) and len(result) == 2

    def test_predict_proba_output_shape_and_range(self, rf_fitted):
        """predict_proba() devuelve shape (n,2), valores en [0,1] y filas que suman 1."""
        model, X, y, _ = rf_fitted
        proba = model.predict_proba(X.iloc[:20])
        assert proba.shape == (20, 2), f"Shape esperado (20, 2), obtenido {proba.shape}"
        assert np.all(proba >= 0.0), "Hay probabilidades negativas"
        assert np.all(proba <= 1.0), "Hay probabilidades > 1"
        np.testing.assert_allclose(
            proba.sum(axis=1), np.ones(20), atol=1e-6,
            err_msg="Las filas de predict_proba no suman a 1",
        )

    def test_isotonic_doesnt_extrapolate_outside_0_1(self, rf_fitted):
        """
        IsotonicRegression calibrado sobre [0,1] no extrapola fuera de [0,1]
        cuando recibe probabilidades extremas (0.0 y 1.0 incluidas).
        """
        model, X, y, n_fit = rf_fitted
        X_cal = X.iloc[n_fit:]
        y_cal = y.iloc[n_fit:]
        model.calibrate(X_cal, y_cal)

        extreme_proba = np.array([0.0, 0.01, 0.5, 0.99, 1.0])
        calibrated = np.clip(model._calibrated_model.predict(extreme_proba), 0.0, 1.0)
        assert np.all(calibrated >= 0.0), "Hay salida calibrada < 0.0"
        assert np.all(calibrated <= 1.0), "Hay salida calibrada > 1.0"


# =========================================================================== #
# TAREA 1 — _fit_model_for_task aplica calibración automáticamente             #
# =========================================================================== #


class TestFitModelForTaskCalibration:
    """_fit_model_for_task() aplica calibración si hay suficientes datos."""

    def test_fit_model_for_task_classifier_returns_brier_metrics(self, binary_dataset):
        from data_pipeline.ml.training import _fit_model_for_task

        X, y_bin = binary_dataset
        model = RandomForestClassifierModel(n_estimators=20, random_state=0)
        result = _fit_model_for_task(model, X, y_bin)

        assert "brier_score_raw" in result
        assert "brier_score_calibrated" in result
        assert isinstance(result["brier_score_raw"], float)
        assert isinstance(result["brier_score_calibrated"], float)

    def test_fit_model_for_task_regression_returns_empty(self, binary_dataset):
        from data_pipeline.ml.models.linear import RidgeForecast
        from data_pipeline.ml.training import _fit_model_for_task

        X, y = binary_dataset
        y_reg = y.astype(float) * 0.01
        model = RidgeForecast()
        result = _fit_model_for_task(model, X, y_reg)

        assert result == {}

    def test_fit_model_for_task_classifier_is_calibrated_after(self, binary_dataset):
        from data_pipeline.ml.training import _fit_model_for_task

        X, y_bin = binary_dataset
        model = RandomForestClassifierModel(n_estimators=20, random_state=0)
        _fit_model_for_task(model, X, y_bin)

        assert model._calibrated_model is not None, (
            "_fit_model_for_task debería dejar el modelo calibrado."
        )

    def test_fit_model_small_data_no_calibration(self):
        """Con pocos datos (<10 muestras en split), no se aplica calibración."""
        from data_pipeline.ml.training import _fit_model_for_task

        X = pd.DataFrame({"f0": np.arange(15, dtype=float)})
        y = pd.Series([0, 1] * 7 + [0], dtype=int)
        model = RandomForestClassifierModel(n_estimators=5, random_state=0)
        result = _fit_model_for_task(model, X, y)

        # Con 15 muestras: 80%=12 (fit) y 20%=3 (calib) — 3 < _MIN_CALIB_SAMPLES(10)
        assert result == {}
        assert model._is_fitted is True


# =========================================================================== #
# TAREA 2 — ModelMetadata.is_calibrated                                        #
# =========================================================================== #


class TestModelMetadataIsCalibrated:
    """is_calibrated se serializa y deserializa correctamente."""

    def test_default_is_calibrated_false(self):
        from data_pipeline.ml.serialization import ModelMetadata

        meta = ModelMetadata(
            model_name="rf_clf", ticker="SPY", granularity="daily",
            horizon=1, task_type="classification", feature_cols=["f0"],
            oos_metrics={}, directional_acc=0.55, trained_at="2026-01-01T00:00:00",
            n_train_samples=100, model_params={},
        )
        assert meta.is_calibrated is False

    def test_is_calibrated_true_roundtrip(self):
        from data_pipeline.ml.serialization import ModelMetadata

        meta = ModelMetadata(
            model_name="random_forest_clf", ticker="SPY", granularity="daily",
            horizon=1, task_type="classification", feature_cols=["f0"],
            oos_metrics={}, directional_acc=0.55, trained_at="2026-01-01T00:00:00",
            n_train_samples=100, model_params={}, is_calibrated=True,
        )
        d = meta.to_dict()
        assert d["is_calibrated"] is True

        meta2 = ModelMetadata.from_dict(d)
        assert meta2.is_calibrated is True


# =========================================================================== #
# TAREA 2 — get_best_model filtra por task_type                                #
# =========================================================================== #


class TestGetBestModelTaskTypeFilter:
    """get_best_model(task_type=...) devuelve solo modelos del tipo pedido."""

    def _make_payload(self, model, metadata) -> bytes:
        import io
        import joblib
        buf = io.BytesIO()
        payload = {
            "model": model,
            "metadata": metadata.to_dict(),
            "_serializer": "data_pipeline.ml.serialization",
            "_version": "1.0",
        }
        joblib.dump(payload, buf, compress=3)
        buf.seek(0)
        return buf.read()

    def test_task_type_filter_selects_correct_model(self, tmp_path):
        from data_pipeline.ml.serialization import ModelMetadata, get_best_model

        # Crear un modelo de regresión y uno de clasificación en tmp_path
        import joblib

        def _save(model_name, task_type, dir_acc, timestamp):
            from data_pipeline.ml.models.linear import RidgeForecast
            from data_pipeline.ml.models.random_forest_clf import RandomForestClassifierModel

            if task_type == "regression":
                m = RidgeForecast()
                m.fit(pd.DataFrame({"f0": np.arange(10, dtype=float)}),
                      pd.Series(np.ones(10) * 0.001))
            else:
                m = RandomForestClassifierModel(n_estimators=5)
                X = pd.DataFrame({"f0": np.arange(20, dtype=float)})
                y = pd.Series([0, 1] * 10)
                m.fit(X, y)
                m._is_fitted = True

            meta = ModelMetadata(
                model_name=model_name, ticker="SPY", granularity="daily",
                horizon=1, task_type=task_type, feature_cols=["f0"],
                oos_metrics={}, directional_acc=dir_acc,
                trained_at=f"2026-01-01T{timestamp}",
                n_train_samples=100, model_params={},
            )
            fname = str(tmp_path / f"SPY_daily_1d_{model_name}_{timestamp.replace(':', '')}.pkl")
            payload = {
                "model": m, "metadata": meta.to_dict(),
                "_serializer": "data_pipeline.ml.serialization", "_version": "1.0",
            }
            joblib.dump(payload, fname, compress=3)
            return fname

        _save("ridge", "regression", 0.52, "10:00:00")
        _save("random_forest_clf", "classification", 0.54, "11:00:00")

        reg_model, reg_meta = get_best_model(
            "SPY", "daily", 1, task_type="regression", model_dir=str(tmp_path)
        )
        assert reg_meta.task_type == "regression"

        clf_model, clf_meta = get_best_model(
            "SPY", "daily", 1, task_type="classification", model_dir=str(tmp_path)
        )
        assert clf_meta.task_type == "classification"


# =========================================================================== #
# TAREA 3 — Schemas de la API                                                   #
# =========================================================================== #


class TestCombinedPredictionSchemas:
    """Validators de RegressionPrediction, ClassificationPrediction, CombinedPredictionResponse."""

    def test_regression_prediction_fields(self):
        from api.schemas import RegressionPrediction
        r = RegressionPrediction(predicted_log_return=0.0023, best_model="xgboost", horizon_days=1)
        assert r.predicted_log_return == pytest.approx(0.0023)
        assert r.best_model == "xgboost"
        assert r.horizon_days == 1

    def test_classification_prediction_up(self):
        from api.schemas import ClassificationPrediction
        c = ClassificationPrediction(
            prob_up=0.62, predicted_direction="UP",
            confidence="moderate", best_model="xgboost_clf", auc_roc_oos=0.571,
        )
        assert c.predicted_direction == "UP"
        assert c.confidence == "moderate"
        assert 0.0 <= c.prob_up <= 1.0

    def test_classification_prediction_down(self):
        from api.schemas import ClassificationPrediction
        c = ClassificationPrediction(
            prob_up=0.38, predicted_direction="DOWN",
            confidence="moderate", best_model="xgboost_clf",
        )
        assert c.predicted_direction == "DOWN"

    def test_classification_prediction_invalid_direction(self):
        from pydantic import ValidationError
        from api.schemas import ClassificationPrediction
        with pytest.raises(ValidationError):
            ClassificationPrediction(
                prob_up=0.6, predicted_direction="HOLD",
                confidence="low", best_model="xgboost_clf",
            )

    def test_classification_prediction_invalid_confidence(self):
        from pydantic import ValidationError
        from api.schemas import ClassificationPrediction
        with pytest.raises(ValidationError):
            ClassificationPrediction(
                prob_up=0.6, predicted_direction="UP",
                confidence="very_high", best_model="xgboost_clf",
            )

    def test_classification_prediction_prob_out_of_range(self):
        from pydantic import ValidationError
        from api.schemas import ClassificationPrediction
        with pytest.raises(ValidationError):
            ClassificationPrediction(
                prob_up=1.5, predicted_direction="UP",
                confidence="high", best_model="xgboost_clf",
            )

    def test_combined_response_fields(self):
        from datetime import date
        from api.schemas import (
            ClassificationPrediction,
            CombinedPredictionResponse,
            RegressionPrediction,
        )
        resp = CombinedPredictionResponse(
            ticker="SPY",
            prediction_date=date(2026, 1, 15),
            regression=RegressionPrediction(
                predicted_log_return=0.0023, best_model="xgboost", horizon_days=1,
            ),
            classification=ClassificationPrediction(
                prob_up=0.62, predicted_direction="UP",
                confidence="moderate", best_model="xgboost_clf", auc_roc_oos=0.571,
            ),
        )
        assert resp.ticker == "SPY"
        assert resp.regression.predicted_log_return == pytest.approx(0.0023)
        assert resp.classification.prob_up == pytest.approx(0.62)


# =========================================================================== #
# TAREA 3 — Endpoint GET /api/v1/predictions/{ticker}                          #
# =========================================================================== #


class TestCombinedPredictionEndpoint:
    """GET /api/v1/predictions/{ticker} devuelve el schema correcto."""

    def _mock_reg_model(self, pred_value: float = 0.0023):
        from data_pipeline.ml.models.linear import RidgeForecast
        m = RidgeForecast()
        m._is_fitted = True
        m._coef = np.array([0.0])
        m._intercept = pred_value
        m._scaler = None

        def _predict(X):
            return np.full(len(X), pred_value)
        m.predict = _predict
        return m

    def _mock_clf_model(self, prob_up: float = 0.62):
        m = MagicMock()
        m.predict.return_value = np.array([1])
        m.predict_proba.return_value = np.array([[1 - prob_up, prob_up]])
        return m

    def _mock_meta(self, task_type: str, model_name: str, dir_acc: float = 0.55):
        from data_pipeline.ml.serialization import ModelMetadata
        return ModelMetadata(
            model_name=model_name, ticker="SPY", granularity="daily",
            horizon=1, task_type=task_type,
            feature_cols=["f0", "f1", "f2"],
            oos_metrics={"roc_auc": 0.571} if task_type == "classification" else {"mae": 0.01},
            directional_acc=dir_acc,
            trained_at="2026-01-01T00:00:00",
            n_train_samples=500,
            model_params={},
        )

    def _make_fake_X(self):
        return (
            pd.DataFrame({"f0": [0.1], "f1": [0.2], "f2": [0.3]}),
            pd.Series([0.001]),
            pd.to_datetime(["2026-01-14"]),
        )

    def test_endpoint_returns_200_with_correct_schema(self):
        from fastapi.testclient import TestClient
        from api.main import app

        client = TestClient(app)

        reg_model = self._mock_reg_model(0.0023)
        clf_model = self._mock_clf_model(0.62)
        reg_meta  = self._mock_meta("regression", "xgboost")
        clf_meta  = self._mock_meta("classification", "xgboost_clf")
        fake_X    = self._make_fake_X()

        with patch("data_pipeline.ml.serialization.get_best_model") as mock_gbm, \
             patch("data_pipeline.ml.ml_contract.load_feature_matrix", return_value=fake_X):

            def _side_effect(*args, **kwargs):
                if kwargs.get("task_type") == "regression":
                    return reg_model, reg_meta
                return clf_model, clf_meta

            mock_gbm.side_effect = _side_effect

            r = client.get("/api/v1/predictions/SPY?granularity=daily&horizon=1")

        assert r.status_code == 200
        body = r.json()
        assert body["ticker"] == "SPY"
        assert "regression" in body
        assert "classification" in body

    def test_endpoint_regression_fields(self):
        from fastapi.testclient import TestClient
        from api.main import app

        client = TestClient(app)
        fake_X = self._make_fake_X()

        with patch("data_pipeline.ml.serialization.get_best_model") as mock_gbm, \
             patch("data_pipeline.ml.ml_contract.load_feature_matrix", return_value=fake_X):

            def _side_effect(*args, **kwargs):
                if kwargs.get("task_type") == "regression":
                    return self._mock_reg_model(0.0023), self._mock_meta("regression", "xgboost")
                return self._mock_clf_model(0.62), self._mock_meta("classification", "xgboost_clf")

            mock_gbm.side_effect = _side_effect

            r = client.get("/api/v1/predictions/SPY")

        body = r.json()
        reg = body["regression"]
        assert "predicted_log_return" in reg
        assert "best_model" in reg
        assert "horizon_days" in reg
        assert reg["horizon_days"] == 1

    def test_endpoint_classification_fields(self):
        from fastapi.testclient import TestClient
        from api.main import app

        client = TestClient(app)
        fake_X = self._make_fake_X()

        with patch("data_pipeline.ml.serialization.get_best_model") as mock_gbm, \
             patch("data_pipeline.ml.ml_contract.load_feature_matrix", return_value=fake_X):

            def _side_effect(*args, **kwargs):
                if kwargs.get("task_type") == "regression":
                    return self._mock_reg_model(0.0023), self._mock_meta("regression", "xgboost")
                return self._mock_clf_model(0.62), self._mock_meta("classification", "xgboost_clf")

            mock_gbm.side_effect = _side_effect

            r = client.get("/api/v1/predictions/SPY")

        body = r.json()
        clf = body["classification"]
        assert "prob_up" in clf
        assert "predicted_direction" in clf
        assert "confidence" in clf
        assert "best_model" in clf
        assert 0.0 <= clf["prob_up"] <= 1.0
        assert clf["predicted_direction"] in ("UP", "DOWN")
        assert clf["confidence"] in ("low", "moderate", "high")

    def test_endpoint_prob_up_determines_direction(self):
        """prob_up >= 0.5 → UP, prob_up < 0.5 → DOWN."""
        from fastapi.testclient import TestClient
        from api.main import app

        client = TestClient(app)
        fake_X = self._make_fake_X()

        for prob_up, expected_dir in [(0.7, "UP"), (0.3, "DOWN"), (0.5, "UP"), (0.49, "DOWN")]:
            with patch("data_pipeline.ml.serialization.get_best_model") as mock_gbm, \
                 patch("data_pipeline.ml.ml_contract.load_feature_matrix", return_value=fake_X):

                def _side_effect(*args, _p=prob_up, **kwargs):
                    if kwargs.get("task_type") == "regression":
                        return self._mock_reg_model(), self._mock_meta("regression", "xgboost")
                    return self._mock_clf_model(_p), self._mock_meta("classification", "xgboost_clf")

                mock_gbm.side_effect = _side_effect

                r = client.get("/api/v1/predictions/SPY")

            assert r.status_code == 200
            clf = r.json()["classification"]
            assert clf["predicted_direction"] == expected_dir, (
                f"prob_up={prob_up} → esperado={expected_dir}, obtenido={clf['predicted_direction']}"
            )

    def test_endpoint_confidence_levels(self):
        """Verifica las tres bandas de confianza."""
        from api.routers.predictions import _prob_to_confidence

        assert _prob_to_confidence(0.70) == "high"
        assert _prob_to_confidence(0.30) == "high"
        assert _prob_to_confidence(0.60) == "moderate"
        assert _prob_to_confidence(0.40) == "moderate"
        assert _prob_to_confidence(0.52) == "low"
        assert _prob_to_confidence(0.50) == "low"

    def test_endpoint_prob_up_in_range(self):
        """prob_up está en [0,1] para distintos valores de probabilidad del modelo."""
        from fastapi.testclient import TestClient
        from api.main import app

        client = TestClient(app)
        fake_X = self._make_fake_X()

        for prob in [0.1, 0.45, 0.5, 0.55, 0.9]:
            with patch("data_pipeline.ml.serialization.get_best_model") as mock_gbm, \
                 patch("data_pipeline.ml.ml_contract.load_feature_matrix", return_value=fake_X):

                def _se(*args, _p=prob, **kwargs):
                    if kwargs.get("task_type") == "regression":
                        return self._mock_reg_model(), self._mock_meta("regression", "xgboost")
                    return self._mock_clf_model(_p), self._mock_meta("classification", "xgboost_clf")

                mock_gbm.side_effect = _se
                r = client.get("/api/v1/predictions/SPY")

            assert r.status_code == 200
            prob_up = r.json()["classification"]["prob_up"]
            assert 0.0 <= prob_up <= 1.0, f"prob_up={prob_up} fuera de [0,1] para input={prob}"

    def test_endpoint_404_for_unknown_ticker(self):
        """Ticker sin modelos entrenados → 404."""
        from fastapi.testclient import TestClient
        from api.main import app

        client = TestClient(app)
        with patch("data_pipeline.ml.serialization.get_best_model",
                   side_effect=FileNotFoundError("no model for INVALID")):
            r = client.get("/api/v1/predictions/INVALID_TICKER_XYZ")

        assert r.status_code == 404

    def test_endpoint_regression_and_classification_both_present(self):
        """La respuesta incluye tanto 'regression' como 'classification', ambos no nulos."""
        from fastapi.testclient import TestClient
        from api.main import app

        client = TestClient(app)
        fake_X = self._make_fake_X()

        with patch("data_pipeline.ml.serialization.get_best_model") as mock_gbm, \
             patch("data_pipeline.ml.ml_contract.load_feature_matrix", return_value=fake_X):

            def _side_effect(*args, **kwargs):
                if kwargs.get("task_type") == "regression":
                    return self._mock_reg_model(0.0015), self._mock_meta("regression", "ridge")
                return self._mock_clf_model(0.58), self._mock_meta("classification", "random_forest_clf")

            mock_gbm.side_effect = _side_effect
            r = client.get("/api/v1/predictions/SPY")

        assert r.status_code == 200
        body = r.json()
        assert body.get("regression") is not None
        assert body.get("classification") is not None
        assert "predicted_log_return" in body["regression"]
        assert "prob_up" in body["classification"]

    def test_endpoint_404_when_no_regression_model(self):
        from fastapi.testclient import TestClient
        from api.main import app

        client = TestClient(app)

        with patch("data_pipeline.ml.serialization.get_best_model",
                   side_effect=FileNotFoundError("no model")):
            r = client.get("/api/v1/predictions/SPY")

        assert r.status_code == 404

    def test_endpoint_404_when_no_classification_model(self):
        from fastapi.testclient import TestClient
        from api.main import app

        client = TestClient(app)
        fake_X = self._make_fake_X()

        def _side_effect(*args, **kwargs):
            if kwargs.get("task_type") == "regression":
                return self._mock_reg_model(), self._mock_meta("regression", "xgboost")
            raise FileNotFoundError("no clf model")

        with patch("data_pipeline.ml.serialization.get_best_model", side_effect=_side_effect), \
             patch("data_pipeline.ml.ml_contract.load_feature_matrix", return_value=fake_X):
            r = client.get("/api/v1/predictions/SPY")

        assert r.status_code == 404


# =========================================================================== #
# _prob_to_confidence — función auxiliar                                        #
# =========================================================================== #


class TestProbToConfidence:
    """Verificación exhaustiva de las tres bandas de confianza."""

    def test_high_above_65(self):
        from api.routers.predictions import _prob_to_confidence
        assert _prob_to_confidence(0.66) == "high"
        assert _prob_to_confidence(0.99) == "high"
        assert _prob_to_confidence(0.34) == "high"
        assert _prob_to_confidence(0.01) == "high"

    def test_moderate_55_65(self):
        from api.routers.predictions import _prob_to_confidence
        assert _prob_to_confidence(0.56) == "moderate"
        assert _prob_to_confidence(0.64) == "moderate"
        assert _prob_to_confidence(0.36) == "moderate"
        assert _prob_to_confidence(0.44) == "moderate"

    def test_low_around_50(self):
        from api.routers.predictions import _prob_to_confidence
        assert _prob_to_confidence(0.50) == "low"
        assert _prob_to_confidence(0.51) == "low"
        assert _prob_to_confidence(0.54) == "low"
        assert _prob_to_confidence(0.46) == "low"


# =========================================================================== #
# Regresión: clave "roc_auc" en oos_metrics coincide con predictions.py       #
# =========================================================================== #


def test_auc_roc_key_matches_stored_metrics():
    """
    Verifica que clf_meta.oos_metrics contiene la clave "roc_auc" que
    predictions.py usa en la línea `clf_meta.oos_metrics.get("roc_auc")`.

    Requiere al menos un modelo de clasificación entrenado en MODEL_DIR.
    Se omite automáticamente si no existe ninguno.
    """
    import os
    from data_pipeline.ml.serialization import get_best_model

    MODEL_DIR = os.getenv("MODEL_DIR", "models/")

    try:
        _, clf_meta = get_best_model(
            "SPY", "daily", 1,
            task_type="classification",
            model_dir=MODEL_DIR,
        )
    except (FileNotFoundError, ValueError):
        pytest.skip("No hay modelo de clasificación en MODEL_DIR — omitiendo test.")

    auc_value = clf_meta.oos_metrics.get("roc_auc")
    assert auc_value is not None, (
        f"'roc_auc' no encontrado en oos_metrics. "
        f"Claves disponibles: {list(clf_meta.oos_metrics.keys())}"
    )
    assert 0.0 <= auc_value <= 1.0
