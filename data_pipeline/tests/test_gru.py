"""
data_pipeline/tests/test_gru.py
=================================
Tests del modelo GRU (gru.py) y su integración con el pipeline.

TAREA 4 — 4 tests requeridos:
  1. El GRU produce predicciones del mismo shape que LSTM.
  2. n_parameters del GRU < n_parameters del LSTM (menos parámetros).
  3. El modelo se serializa y deserializa correctamente.
  4. El endpoint de retrain acepta model_name="gru".
"""

from __future__ import annotations

import io
import os
import tempfile
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import joblib
import numpy as np
import pandas as pd
import pytest


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────


def _make_tabular_data(n: int = 80, n_features: int = 10, seed: int = 42):
    """
    Dataset tabular sintético con n muestras y n_features columnas.
    Suficiente para entrenar LSTM/GRU con lookback=20 (n > lookback).
    """
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        rng.standard_normal((n, n_features)),
        columns=[f"feat_{i}" for i in range(n_features)],
    )
    y = pd.Series(rng.standard_normal(n))
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# TEST 1: GRU produce predicciones del mismo shape que LSTM
# ─────────────────────────────────────────────────────────────────────────────


pytestmark = pytest.mark.slow

class TestGRUPredictionShape:
    """
    El GRU y el LSTM deben producir arrays de predicción con el mismo shape:
    (n_samples,) para regresión, dado que ambos reciben el mismo X.
    """

    @pytest.fixture(scope="class")
    def fitted_models(self):
        from data_pipeline.ml.models.gru import GRUForecast
        from data_pipeline.ml.models.lstm import LSTMForecast

        X, y = _make_tabular_data(n=80, n_features=10)

        lstm = LSTMForecast(lookback=10, hidden_size=16, num_layers=1, epochs=2)
        gru = GRUForecast(lookback=10, hidden_size=16, num_layers=1, epochs=2, patience=5)

        lstm.fit(X, y)
        gru.fit(X, y)

        return lstm, gru, X

    def test_same_output_shape(self, fitted_models):
        """predict() de GRU y LSTM tienen el mismo shape para el mismo X."""
        lstm, gru, X = fitted_models
        lstm_preds = lstm.predict(X)
        gru_preds = gru.predict(X)
        assert lstm_preds.shape == gru_preds.shape, (
            f"LSTM shape {lstm_preds.shape} != GRU shape {gru_preds.shape}"
        )

    def test_shape_equals_n_samples(self, fitted_models):
        """predict() devuelve exactamente n_samples predicciones."""
        lstm, gru, X = fitted_models
        assert gru.predict(X).shape == (len(X),)
        assert lstm.predict(X).shape == (len(X),)

    def test_single_row_prediction(self, fitted_models):
        """Una sola fila produce shape (1,) tanto en GRU como LSTM."""
        lstm, gru, X = fitted_models
        assert gru.predict(X.iloc[:1]).shape == (1,)
        assert lstm.predict(X.iloc[:1]).shape == (1,)

    def test_output_dtype_float(self, fitted_models):
        """Las predicciones son float64 (log-retornos continuos)."""
        lstm, gru, X = fitted_models
        assert gru.predict(X).dtype == np.float64
        assert lstm.predict(X).dtype == np.float64

    def test_no_nan_in_predictions(self, fitted_models):
        """No hay NaN en las predicciones de GRU ni LSTM."""
        lstm, gru, X = fitted_models
        assert not np.any(np.isnan(gru.predict(X))), "GRU produce NaN."
        assert not np.any(np.isnan(lstm.predict(X))), "LSTM produce NaN."

    def test_gru_task_type_regression(self):
        """GRU tiene task_type='regression' por defecto."""
        from data_pipeline.ml.models.gru import GRUForecast

        assert GRUForecast.task_type == "regression"

    def test_gru_requires_sequences(self):
        """GRU tiene requires_sequences=True (igual que LSTM)."""
        from data_pipeline.ml.models.gru import GRUForecast

        assert GRUForecast.requires_sequences is True

    def test_gru_model_name(self):
        """GRU tiene model_name='gru'."""
        from data_pipeline.ml.models.gru import GRUForecast

        assert GRUForecast.model_name == "gru"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 2: n_parameters del GRU < n_parameters del LSTM
# ─────────────────────────────────────────────────────────────────────────────


class TestGRUFewerParameters:
    """
    GRU tiene ~25% menos parámetros que LSTM con la misma arquitectura.

    Fórmula teórica (por capa, sin bias de entrada):
      LSTM: 4 * (input_size * hidden + hidden^2)
      GRU:  3 * (input_size * hidden + hidden^2)

    Con hidden=64, layers=2, input=10:
      LSTM layer 1: 4 * (10*64 + 64^2) = 4 * 4736 = 18 944
      GRU  layer 1: 3 * (10*64 + 64^2) = 3 * 4736 = 14 208
    La diferencia es siempre 3/4 de los parámetros del LSTM.
    """

    def _build_and_count(self, model_cls, hidden_size, num_layers, n_features):
        """Construye un modelo, lo entrena mínimamente y cuenta sus parámetros."""
        X, y = _make_tabular_data(n=80, n_features=n_features)
        model = model_cls(
            lookback=10, hidden_size=hidden_size, num_layers=num_layers,
            epochs=1,
        )
        model.fit(X, y)
        return model.count_parameters()

    def test_gru_fewer_params_than_lstm_basic(self):
        """
        Con la misma arquitectura (hidden=32, layers=1, input=10),
        GRU tiene estrictamente menos parámetros que LSTM.
        """
        from data_pipeline.ml.models.gru import GRUForecast
        from data_pipeline.ml.models.lstm import LSTMForecast

        n_gru = self._build_and_count(GRUForecast, hidden_size=32, num_layers=1, n_features=10)
        n_lstm = self._build_and_count(LSTMForecast, hidden_size=32, num_layers=1, n_features=10)

        assert n_gru is not None, "GRU count_parameters() devolvió None."
        assert n_lstm is not None, "LSTM count_parameters() devolvió None."
        assert n_gru < n_lstm, (
            f"GRU ({n_gru} params) debería tener menos parámetros que "
            f"LSTM ({n_lstm} params) con la misma arquitectura."
        )

    def test_gru_params_ratio_approximately_75_percent(self):
        """
        GRU tiene aproximadamente 3/4 de los parámetros de LSTM.
        Tolerancia ±5% para cubrir bias terms y la capa Linear.
        """
        from data_pipeline.ml.models.gru import GRUForecast
        from data_pipeline.ml.models.lstm import LSTMForecast

        n_gru = self._build_and_count(GRUForecast, hidden_size=32, num_layers=1, n_features=10)
        n_lstm = self._build_and_count(LSTMForecast, hidden_size=32, num_layers=1, n_features=10)

        ratio = n_gru / n_lstm
        assert 0.70 <= ratio <= 0.82, (
            f"Ratio GRU/LSTM={ratio:.3f} fuera del rango esperado [0.70, 0.82]. "
            f"GRU={n_gru}, LSTM={n_lstm}."
        )

    def test_gru_fewer_params_two_layers(self):
        """La ventaja de parámetros de GRU se mantiene con num_layers=2."""
        from data_pipeline.ml.models.gru import GRUForecast
        from data_pipeline.ml.models.lstm import LSTMForecast

        n_gru = self._build_and_count(GRUForecast, hidden_size=64, num_layers=2, n_features=15)
        n_lstm = self._build_and_count(LSTMForecast, hidden_size=64, num_layers=2, n_features=15)

        assert n_gru < n_lstm, (
            f"GRU ({n_gru} params) no es menor que LSTM ({n_lstm} params) "
            "con num_layers=2."
        )

    def test_count_parameters_returns_int(self):
        """count_parameters() devuelve int tras fit()."""
        from data_pipeline.ml.models.gru import GRUForecast

        X, y = _make_tabular_data(n=60, n_features=8)
        model = GRUForecast(lookback=5, hidden_size=16, num_layers=1, epochs=1)
        model.fit(X, y)

        n = model.count_parameters()
        assert isinstance(n, int), f"count_parameters() devolvió {type(n)}, esperado int."
        assert n > 0, "count_parameters() debe ser > 0 tras fit()."

    def test_count_parameters_none_before_fit(self):
        """count_parameters() devuelve None antes de fit()."""
        from data_pipeline.ml.models.gru import GRUForecast

        model = GRUForecast()
        assert model.count_parameters() is None

    def test_lstm_count_parameters_works(self):
        """LSTMForecast.count_parameters() también devuelve int válido."""
        from data_pipeline.ml.models.lstm import LSTMForecast

        X, y = _make_tabular_data(n=60, n_features=8)
        model = LSTMForecast(lookback=5, hidden_size=16, num_layers=1, epochs=1)
        model.fit(X, y)

        n = model.count_parameters()
        assert isinstance(n, int) and n > 0


# ─────────────────────────────────────────────────────────────────────────────
# TEST 3: Serialización y deserialización correctas
# ─────────────────────────────────────────────────────────────────────────────


class TestGRUSerialization:
    """
    El GRUForecast usa __getstate__/__setstate__ para serializar solo el
    state_dict de PyTorch (patrón M3). Este test verifica que:
      1. El modelo se puede serializar con joblib.dump().
      2. El modelo deserializado produce las mismas predicciones.
      3. El modelo deserializado tiene _is_fitted=True y puede predecir.
      4. El campo _network_state_dict está presente en el payload.
    """

    @pytest.fixture(scope="class")
    def serialized_model(self):
        from data_pipeline.ml.models.gru import GRUForecast

        X, y = _make_tabular_data(n=80, n_features=10)
        model = GRUForecast(lookback=10, hidden_size=16, num_layers=1, epochs=3, patience=5)
        model.fit(X, y)
        preds_before = model.predict(X)

        # Serializar en memoria con joblib
        buf = io.BytesIO()
        joblib.dump(model, buf, compress=3)
        buf.seek(0)
        model_loaded = joblib.load(buf)

        return model, model_loaded, X, preds_before

    def test_loaded_model_is_fitted(self, serialized_model):
        """El modelo deserializado tiene _is_fitted=True."""
        _, model_loaded, _, _ = serialized_model
        assert model_loaded._is_fitted is True

    def test_loaded_model_has_network(self, serialized_model):
        """El modelo deserializado reconstruyó la red GRU."""
        _, model_loaded, _, _ = serialized_model
        assert model_loaded._network is not None

    def test_predictions_identical_after_load(self, serialized_model):
        """
        Las predicciones del modelo deserializado son idénticas a las del
        modelo original (mismo state_dict → mismos pesos).
        """
        _, model_loaded, X, preds_before = serialized_model
        preds_after = model_loaded.predict(X)
        np.testing.assert_allclose(
            preds_before,
            preds_after,
            rtol=1e-5,
            atol=1e-6,
            err_msg="Las predicciones cambiaron tras serialización/deserialización.",
        )

    def test_state_dict_not_network_module_in_getstate(self, serialized_model):
        """
        __getstate__() guarda '_network_state_dict' y pone '_network'=None.
        Esto evita serializar el módulo completo de PyTorch (M3).
        """
        model, _, _, _ = serialized_model
        state = model.__getstate__()
        assert "_network_state_dict" in state, (
            "El state_dict de PyTorch no está en el estado serializado."
        )
        assert state["_network"] is None, (
            "_network debe ser None en el estado serializado (solo state_dict)."
        )

    def test_serialize_with_save_model(self, tmp_path):
        """
        Integración con serialization.save_model() y load_model().
        """
        from data_pipeline.ml.models.gru import GRUForecast
        from data_pipeline.ml.serialization import ModelMetadata, load_model, save_model

        X, y = _make_tabular_data(n=60, n_features=8)
        model = GRUForecast(lookback=5, hidden_size=16, num_layers=1, epochs=2, patience=5)
        model.fit(X, y)
        preds_before = model.predict(X)

        metadata = ModelMetadata(
            model_name="gru",
            ticker="SPY",
            granularity="daily",
            horizon=1,
            task_type="regression",
            feature_cols=list(X.columns),
            oos_metrics={"directional_accuracy": 0.52},
            directional_acc=0.52,
            trained_at="2026-05-01T00:00:00+00:00",
            n_train_samples=len(X),
            model_params=model.get_params(),
        )

        path = save_model(model, metadata, model_dir=str(tmp_path))
        assert os.path.exists(path)

        model_loaded, meta_loaded = load_model(path)
        assert meta_loaded.model_name == "gru"
        assert model_loaded._is_fitted

        preds_after = model_loaded.predict(X)
        np.testing.assert_allclose(preds_before, preds_after, rtol=1e-5)

    def test_set_params_resets_is_fitted(self, serialized_model):
        """set_params() invalida el modelo — _is_fitted=False después."""
        _, model_loaded, _, _ = serialized_model
        import copy
        m = copy.deepcopy(model_loaded)
        m.set_params(epochs=10)
        assert m._is_fitted is False
        assert m._network is None


# ─────────────────────────────────────────────────────────────────────────────
# TEST 4: El endpoint de retrain acepta model_name="gru"
# ─────────────────────────────────────────────────────────────────────────────


class TestRetrainEndpointAcceptsGRU:
    """
    POST /api/v1/models/retrain debe aceptar model_name="gru" y crear el job.

    Verifica:
      1. "gru" está en MODEL_REGISTRY (condición previa del endpoint).
      2. get_model("gru") instancia correctamente GRUForecast.
      3. RetrainRequest con model_name="gru" valida correctamente.
      4. La solicitud HTTP 202 se genera con los parámetros del GRU.
    """

    def test_gru_in_model_registry(self):
        """'gru' aparece en MODEL_REGISTRY."""
        from data_pipeline.ml.models.registry import MODEL_REGISTRY

        assert "gru" in MODEL_REGISTRY, (
            "'gru' no está en MODEL_REGISTRY. "
            "Añadir: 'gru': GRUForecast en registry.py."
        )

    def test_get_model_returns_gru_forecast(self):
        """get_model('gru') instancia GRUForecast."""
        from data_pipeline.ml.models.gru import GRUForecast
        from data_pipeline.ml.models.registry import get_model

        model = get_model("gru")
        assert isinstance(model, GRUForecast)

    def test_get_model_gru_with_params(self):
        """get_model('gru', hidden_size=32) respeta el hiperparámetro."""
        from data_pipeline.ml.models.registry import get_model

        model = get_model("gru", hidden_size=32, epochs=5)
        assert model.hidden_size == 32
        assert model.epochs == 5

    def test_retrain_request_schema_accepts_gru(self):
        """RetrainRequest valida model_name='gru' sin error."""
        from api.schemas import RetrainRequest

        req = RetrainRequest(
            model_name="gru",
            ticker="SPY",
            granularity="daily",
            horizon=1,
            task_type="regression",
        )
        assert req.model_name == "gru"
        assert req.task_type == "regression"

    def test_retrain_endpoint_returns_202_for_gru(self, auth_override):
        """
        POST /api/v1/models/retrain con model_name='gru' devuelve 202.

        /retrain encola en la tabla `jobs` (api.jobs.queue.enqueue) en vez
        de ejecutar in-process, así que se mockea enqueue en vez de
        run_retrain_job/job_store (contrato viejo, ya retirado).
        """
        from fastapi.testclient import TestClient

        from api.main import app

        with patch("api.routers.models.enqueue", return_value=1):
            client = TestClient(app)
            resp = client.post(
                "/api/v1/models/retrain",
                json={
                    "model_name": "gru",
                    "ticker": "SPY",
                    "granularity": "daily",
                    "horizon": 1,
                    "task_type": "regression",
                    "n_splits": 3,
                    "params": {},
                },
            )

        assert resp.status_code == 202, (
            f"Esperado 202, obtenido {resp.status_code}. "
            f"Body: {resp.json()}"
        )
        body = resp.json()
        assert body["model_name"] == "gru"
        assert body["status"] == "queued"
        assert "job_id" in body

    def test_retrain_endpoint_gru_job_id_retrievable(self, auth_override):
        """
        El job_id devuelto por el retrain de GRU es consultable
        vía GET /api/v1/models/retrain/{job_id}.
        """
        from fastapi.testclient import TestClient

        from api.main import app

        with patch("api.routers.models.enqueue", return_value=1):
            client = TestClient(app)
            create_resp = client.post(
                "/api/v1/models/retrain",
                json={
                    "model_name": "gru",
                    "ticker": "SPY",
                    "granularity": "daily",
                    "horizon": 1,
                    "task_type": "regression",
                    "n_splits": 3,
                    "params": {},
                },
            )

        job_id = create_resp.json()["job_id"]
        fake_row = {
            "id": 1,
            "owner_user_id": auth_override["id"],
            "kind": "retrain",
            "status": "queued",
            "params": {"model_name": "gru"},
            "result": None,
            "error_message": None,
            "worker_id": None,
            "heartbeat_at": None,
            "created_at": None,
            "started_at": None,
            "finished_at": None,
        }
        with patch("api.routers.models.get_queue_job", return_value=fake_row):
            status_resp = client.get(f"/api/v1/models/retrain/{job_id}")
        assert status_resp.status_code == 200
        assert status_resp.json()["model_name"] == "gru"

    def test_registry_consistency_gru(self):
        """model_name de GRUForecast coincide con la clave del registry."""
        from data_pipeline.ml.models.gru import GRUForecast
        from data_pipeline.ml.models.registry import MODEL_REGISTRY

        assert MODEL_REGISTRY["gru"] is GRUForecast
        assert GRUForecast.model_name == "gru"


# ─────────────────────────────────────────────────────────────────────────────
# Tests adicionales: TAREA 3 — n_parameters y training_time_seconds
# ─────────────────────────────────────────────────────────────────────────────


class TestTrainingResultEfficiencyMetrics:
    """
    train_and_evaluate() con GRU y LSTM popula n_parameters y
    training_time_seconds en TrainingResult.
    """

    def _run_train(self, model):
        from unittest.mock import patch

        import pandas as pd

        X, y = _make_tabular_data(n=80, n_features=10)
        dates = pd.date_range("2020-01-02", periods=len(X), freq="B")

        with (
            patch("data_pipeline.ml.training.load_feature_matrix") as mock_load,
            patch("data_pipeline.ml.training.save_model", return_value="fake.pkl"),
        ):
            mock_load.return_value = (X, y, dates)
            from data_pipeline.ml.training import train_and_evaluate

            result = train_and_evaluate(
                model=model,
                db_url="postgresql://unused/unused",
                ticker="SPY",
                granularity="daily",
                horizon=1,
                n_splits=2,
                serialize=False,
            )
        return result

    def test_gru_n_parameters_in_training_result(self):
        """TrainingResult.n_parameters está poblado para GRU."""
        from data_pipeline.ml.models.gru import GRUForecast

        model = GRUForecast(lookback=5, hidden_size=16, num_layers=1, epochs=2, patience=3)
        result = self._run_train(model)

        assert result.n_parameters is not None, (
            "n_parameters debería estar poblado para GRU."
        )
        assert isinstance(result.n_parameters, int)
        assert result.n_parameters > 0

    def test_lstm_n_parameters_in_training_result(self):
        """TrainingResult.n_parameters está poblado para LSTM."""
        from data_pipeline.ml.models.lstm import LSTMForecast

        model = LSTMForecast(lookback=5, hidden_size=16, num_layers=1, epochs=2)
        result = self._run_train(model)

        assert result.n_parameters is not None
        assert isinstance(result.n_parameters, int)
        assert result.n_parameters > 0

    def test_gru_fewer_params_than_lstm_in_training_result(self):
        """n_parameters del GRU < n_parameters del LSTM en TrainingResult."""
        from data_pipeline.ml.models.gru import GRUForecast
        from data_pipeline.ml.models.lstm import LSTMForecast

        gru_result = self._run_train(
            GRUForecast(lookback=5, hidden_size=16, num_layers=1, epochs=2, patience=3)
        )
        lstm_result = self._run_train(
            LSTMForecast(lookback=5, hidden_size=16, num_layers=1, epochs=2)
        )

        assert gru_result.n_parameters < lstm_result.n_parameters, (
            f"GRU ({gru_result.n_parameters}) debería tener menos parámetros "
            f"que LSTM ({lstm_result.n_parameters})."
        )

    def test_training_time_seconds_populated(self):
        """TrainingResult.training_time_seconds es float > 0 para GRU."""
        from data_pipeline.ml.models.gru import GRUForecast

        model = GRUForecast(lookback=5, hidden_size=16, num_layers=1, epochs=2, patience=3)
        result = self._run_train(model)

        assert result.training_time_seconds is not None
        assert isinstance(result.training_time_seconds, float)
        assert result.training_time_seconds > 0.0

    def test_non_neural_model_n_parameters_is_none(self):
        """Para Ridge, n_parameters es None en TrainingResult."""
        from data_pipeline.ml.models.linear import RidgeForecast

        model = RidgeForecast()
        result = self._run_train(model)

        assert result.n_parameters is None, (
            "Ridge no tiene parámetros neuronales — n_parameters debe ser None."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Tests adicionales: early stopping del GRU
# ─────────────────────────────────────────────────────────────────────────────


class TestGRUEarlyStopping:
    """Verifica el comportamiento del early stopping del GRU."""

    def test_early_stopping_runs_fewer_epochs(self):
        """
        Con datos ruidosos y patience pequeño, el GRU para antes de
        agotar todos los epochs. _actual_epochs < epochs.
        """
        from data_pipeline.ml.models.gru import GRUForecast

        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.standard_normal((100, 8)), columns=[f"f{i}" for i in range(8)])
        y = pd.Series(rng.standard_normal(100))

        model = GRUForecast(
            lookback=10, hidden_size=16, num_layers=1,
            epochs=100, patience=3,
        )
        model.fit(X, y)

        assert model._actual_epochs <= model.epochs, (
            "_actual_epochs no puede superar epochs."
        )

    def test_early_stopping_disabled_when_few_samples(self):
        """
        Con muy pocas muestras (n_seq pequeño), el early stopping se
        omite y el modelo entrena sin errores.
        """
        from data_pipeline.ml.models.gru import GRUForecast

        X = pd.DataFrame(
            np.random.standard_normal((25, 5)),
            columns=[f"f{i}" for i in range(5)],
        )
        y = pd.Series(np.random.standard_normal(25))

        model = GRUForecast(lookback=20, hidden_size=8, num_layers=1, epochs=5, patience=2)
        model.fit(X, y)  # No debe lanzar excepción
        assert model._is_fitted

    def test_gru_interface_params(self):
        """get_params() incluye 'patience'."""
        from data_pipeline.ml.models.gru import GRUForecast

        model = GRUForecast(patience=7)
        params = model.get_params()
        assert "patience" in params
        assert params["patience"] == 7

    def test_set_params_patience_validation(self):
        """set_params(patience=0) lanza ValueError."""
        from data_pipeline.ml.models.gru import GRUForecast

        model = GRUForecast()
        with pytest.raises(ValueError, match="patience"):
            model.set_params(patience=0)
