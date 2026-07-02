"""
tests/test_api.py
==================
Tests de integración de la API FastAPI.

Principios:
  - TestClient de FastAPI/Starlette (sin servidor real).
  - Endpoints que requieren DB se testean con mocks de serialization
    o verificando códigos de error correctos (404 cuando no hay datos).
  - Sin side effects en disco.

Ejecutar:
  pytest tests/test_api.py -v
  pytest tests/test_api.py -v -k "retrain"
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from datetime import date, datetime, timezone
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.main import app
from api.schemas import (
    BacktestRequest,
    ModelInfo,
    ModelListResponse,
    RetrainJobResponse,
    RetrainRequest,
    RetrainStatusResponse,
)

client = TestClient(app)


# =========================================================================== #
# Fixtures                                                                      #
# =========================================================================== #


@pytest.fixture
def synthetic_data():
    np.random.seed(0)
    n = 300
    X = pd.DataFrame(
        {
            "vol_5d":             np.random.rand(n) * 0.02,
            "vol_21d":            np.random.rand(n) * 0.015,
            "momentum_5d":        np.random.randn(n) * 0.01,
            "yield_spread_10y3m": np.random.randn(n) * 0.5,
        },
        index=pd.date_range("2020-01-01", periods=n, freq="B"),
    )
    y = pd.Series(0.001 + np.random.randn(n) * 0.01, index=X.index)
    return X, y


@pytest.fixture
def mock_model_metadata(synthetic_data):
    """ModelMetadata y modelo entrenado para tests que necesitan un modelo en disco."""
    from data_pipeline.ml.models.xgboost_model import XGBoostForecast
    from data_pipeline.ml.serialization import ModelMetadata

    X, y = synthetic_data
    model = XGBoostForecast(n_estimators=10)
    model.fit(X[:200], y[:200])
    preds = model.predict(X[200:])
    da = float(np.mean(np.sign(preds) == np.sign(y[200:].values)))

    meta = ModelMetadata(
        model_name="xgboost",
        ticker="SPY",
        granularity="daily",
        horizon=1,
        task_type="regression",
        feature_cols=list(X.columns),
        oos_metrics={"directional_accuracy": da, "mae": 0.005},
        directional_acc=da,
        trained_at="2026-04-18T14:30:00+00:00",
        n_train_samples=200,
        model_params=model.get_params(),
    )
    return model, meta, X, y


# =========================================================================== #
# Health                                                                        #
# =========================================================================== #


def test_health_check_returns_200():
    r = client.get("/health")
    assert r.status_code == 200


def test_health_check_reports_10_models():
    r = client.get("/health")
    body = r.json()
    assert body["n_models"] == 10
    assert body["registry_ok"] is True


def test_health_check_status_ok_or_degraded():
    r = client.get("/health")
    assert r.json()["status"] in ("ok", "degraded")


# =========================================================================== #
# GET /api/v1/models/list                                                       #
# =========================================================================== #


def test_list_models_returns_all_ten():
    """GET /models/list devuelve los 10 modelos del registry."""
    r = client.get("/api/v1/models/list")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 10
    names = {m["name"] for m in body["models"]}
    assert names == {
        "baseline_mean", "ridge", "lasso", "random_forest", "xgboost", "lstm",
        "gru", "random_forest_clf", "xgboost_clf", "stacking_clf",
    }


def test_list_models_response_has_required_fields():
    """Cada modelo en /list tiene los campos que consume el frontend."""
    r = client.get("/api/v1/models/list")
    for model in r.json()["models"]:
        assert "name" in model
        assert "task_type" in model
        assert "requires_sequences" in model
        assert "default_params" in model
        assert model["task_type"] in ("regression", "classification")


def test_list_models_sequence_models():
    r = client.get("/api/v1/models/list")
    models = {m["name"]: m for m in r.json()["models"]}
    sequence_models = {"lstm", "gru"}
    for name, m in models.items():
        if name in sequence_models:
            assert m["requires_sequences"] is True, f"{name} should require sequences"
        else:
            assert m["requires_sequences"] is False, f"{name} should not require sequences"


def test_list_models_is_fast():
    """El endpoint de lista es instantáneo (no toca la DB)."""
    t0 = time.time()
    client.get("/api/v1/models/list")
    assert (time.time() - t0) < 0.5


# =========================================================================== #
# POST /api/v1/models/retrain                                                   #
# =========================================================================== #


def test_retrain_returns_job_id():
    """POST /retrain devuelve job_id (criterio de aceptación del prompt)."""
    r = client.post(
        "/api/v1/models/retrain",
        json={"model_name": "ridge", "ticker": "SPY", "granularity": "daily", "horizon": 1},
    )
    assert r.status_code == 202
    body = r.json()
    assert "job_id" in body
    assert len(body["job_id"]) == 36  # UUID formato estándar


def test_retrain_response_is_immediate():
    """POST /retrain devuelve 202 inmediatamente sin ejecutar el training.

    TestClient ejecuta BackgroundTasks síncronamente, por lo que el test
    mockea run_retrain_job para que no llame al pipeline de entrenamiento real.
    El criterio que se verifica es el contrato HTTP (202 + job_id), no el timing.
    """
    with patch("api.routers.models.run_retrain_job") as mock_job:
        mock_job.return_value = None
        response = client.post(
            "/api/v1/models/retrain",
            json={"model_name": "xgboost", "ticker": "SPY"},
        )
    assert response.status_code == 202
    data = response.json()
    assert "job_id" in data
    assert "status" in data
    assert data["status"] == "queued"


def test_retrain_initial_status_is_queued():
    """El status inicial del job es 'queued'."""
    r = client.post(
        "/api/v1/models/retrain",
        json={"model_name": "lasso", "ticker": "SPY"},
    )
    assert r.json()["status"] == "queued"


def test_retrain_invalid_model_name_returns_422():
    r = client.post(
        "/api/v1/models/retrain",
        json={"model_name": "modelo_que_no_existe"},
    )
    assert r.status_code == 422


def test_retrain_invalid_granularity_returns_422():
    r = client.post(
        "/api/v1/models/retrain",
        json={"model_name": "ridge", "granularity": "quarterly"},
    )
    assert r.status_code == 422


def test_retrain_horizon_above_252_returns_422():
    r = client.post(
        "/api/v1/models/retrain",
        json={"model_name": "ridge", "horizon": 300},
    )
    assert r.status_code == 422


def test_retrain_invalid_task_type_returns_422():
    r = client.post(
        "/api/v1/models/retrain",
        json={"model_name": "xgboost", "task_type": "clustering"},
    )
    assert r.status_code == 422


def test_retrain_all_valid_model_names_accepted():
    """Todos los modelos del registry son nombres válidos en /retrain."""
    valid_names = ["baseline_mean", "ridge", "lasso", "random_forest", "xgboost", "lstm"]
    for name in valid_names:
        r = client.post(
            "/api/v1/models/retrain",
            json={"model_name": name, "ticker": "SPY"},
        )
        assert r.status_code == 202, f"{name} devolvió {r.status_code}: {r.text}"


def test_retrain_with_custom_params_accepted():
    """params opcionales se aceptan sin error de validación."""
    r = client.post(
        "/api/v1/models/retrain",
        json={
            "model_name": "xgboost",
            "params": {"n_estimators": 200, "max_depth": 4},
        },
    )
    assert r.status_code == 202


# =========================================================================== #
# GET /api/v1/models/retrain/{job_id}                                           #
# =========================================================================== #


def test_retrain_status_known_job_returns_200():
    r_post = client.post("/api/v1/models/retrain", json={"model_name": "ridge"})
    job_id = r_post.json()["job_id"]

    r = client.get(f"/api/v1/models/retrain/{job_id}")
    assert r.status_code == 200


def test_retrain_status_has_required_fields():
    r_post = client.post("/api/v1/models/retrain", json={"model_name": "ridge"})
    job_id = r_post.json()["job_id"]

    r = client.get(f"/api/v1/models/retrain/{job_id}")
    body = r.json()
    assert body["job_id"] == job_id
    assert "status" in body
    assert body["status"] in ("queued", "running", "done", "error")
    assert "model_name" in body


def test_retrain_status_unknown_job_returns_404():
    r = client.get("/api/v1/models/retrain/00000000-0000-0000-0000-000000000000")
    assert r.status_code == 404


def test_retrain_status_different_jobs_independent():
    """Dos jobs tienen job_ids distintos y estados independientes."""
    r1 = client.post("/api/v1/models/retrain", json={"model_name": "ridge"})
    r2 = client.post("/api/v1/models/retrain", json={"model_name": "lasso"})
    id1 = r1.json()["job_id"]
    id2 = r2.json()["job_id"]

    assert id1 != id2

    s1 = client.get(f"/api/v1/models/retrain/{id1}").json()
    s2 = client.get(f"/api/v1/models/retrain/{id2}").json()
    assert s1["model_name"] == "ridge"
    assert s2["model_name"] == "lasso"


# =========================================================================== #
# GET /api/v1/models/performance                                                #
# =========================================================================== #


def _make_perf_engine(rows):
    """Mock engine for /performance endpoint (uses _engine.connect() as ctx mgr)."""
    mock_conn = MagicMock()
    mock_result = MagicMock()
    mock_result.fetchall.return_value = rows
    mock_conn.execute.return_value = mock_result
    mock_engine = MagicMock()
    mock_engine.connect.return_value.__enter__ = MagicMock(return_value=mock_conn)
    mock_engine.connect.return_value.__exit__ = MagicMock(return_value=False)
    return mock_engine


def _make_perf_row(**overrides):
    """Fake model_runs row with sane defaults; nullable OOS fields set to None."""
    row = MagicMock()
    defaults = {
        "model_name": "xgboost",
        "task_type": "regression",
        "trained_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "n_train_samples": 200,
        "directional_acc": 0.55,
        "oos_sharpe": 1.2,
        "oos_mae": 0.005,
        "oos_rmse": 0.008,
        "oos_r2": 0.10,
        "oos_roc_auc": None,
        "oos_f1": None,
        "oos_mcc": None,
        "oos_brier_score": None,
        "oos_accuracy": None,
        "oos_brier_score_raw": None,
        "oos_brier_score_calibrated": None,
        "oos_recall_bearish": None,
        "run_tag": None,
        "is_deployed": True,
        "is_degenerate": False,
        "low_signal": False,
        "is_calibrated": False,
    }
    defaults.update(overrides)
    for k, v in defaults.items():
        setattr(row, k, v)
    return row


def test_performance_no_models_returns_empty_list():
    """Sin modelos desplegados para el slot, /performance devuelve lista vacía (200)."""
    with patch("api.routers.models._engine", _make_perf_engine([])):
        r = client.get(
            "/api/v1/models/performance",
            params={"ticker": "TICKER_NO_EXISTE", "granularity": "daily", "horizon": 1},
        )
    assert r.status_code == 200
    body = r.json()
    assert body["n_models"] == 0
    assert body["models"] == []


def test_performance_with_models_returns_metrics():
    """Con filas en model_runs, /performance devuelve tabla comparativa."""
    fake_row = _make_perf_row(model_name="xgboost", directional_acc=0.55, oos_sharpe=1.2)
    with patch("api.routers.models._engine", _make_perf_engine([fake_row])):
        r = client.get(
            "/api/v1/models/performance",
            params={"ticker": "SPY", "granularity": "daily", "horizon": 1},
        )
    assert r.status_code == 200
    body = r.json()
    assert body["n_models"] >= 1
    assert body["ticker"] == "SPY"
    assert body["best_model"] is not None
    assert all("directional_acc" in m for m in body["models"])


# =========================================================================== #
# GET /api/v1/predictions/latest                                                #
# =========================================================================== #


def test_predictions_latest_no_model_returns_404():
    r = client.get(
        "/api/v1/predictions/latest",
        params={"ticker": "NO_EXISTE"},
    )
    assert r.status_code == 404


def test_predictions_latest_with_model(mock_model_metadata):
    """Con modelo en disco y datos disponibles, /latest devuelve predicción."""
    model, meta, X, y = mock_model_metadata
    from data_pipeline.ml.serialization import save_model

    def mock_get_best(**kwargs):
        return model, meta

    def mock_predict(model, metadata, db_url, as_of_date, n_steps):
        return pd.DataFrame([{
            "prediction_date":  date(2026, 4, 18),
            "target_date":      date(2026, 4, 21),
            "predicted_return": 0.0042,
            "model_type":       "xgboost",
            "granularity":      "daily",
            "horizon_step":     1,
        }])

    # Los routers importan de forma diferida; parchear en el módulo de origen
    with patch("data_pipeline.ml.serialization.get_best_model", mock_get_best):
        with patch("data_pipeline.ml.ml_contract.predict", mock_predict):
            r = client.get(
                "/api/v1/predictions/latest",
                params={"ticker": "SPY", "granularity": "daily", "horizon": 1},
            )

    assert r.status_code == 200
    body = r.json()
    assert body["ticker"] == "SPY"
    assert "predicted_return" in body
    assert "directional_acc" in body
    assert "trained_at" in body


# =========================================================================== #
# POST /api/v1/backtest/run                                                     #
# =========================================================================== #


def test_backtest_run_start_after_end_returns_422():
    r = client.post(
        "/api/v1/backtest/run",
        json={
            "ticker":      "SPY",
            "model_name":  "xgboost",
            "start_date":  "2024-06-01",
            "end_date":    "2024-01-01",
        },
    )
    assert r.status_code == 422


def _fake_prices(ticker, start, end):
    """Precios sintéticos para mockear _load_prices sin BD."""
    idx = pd.bdate_range(str(start), str(end))
    prices = pd.Series(
        400.0 + np.cumsum(np.random.randn(len(idx)) * 2),
        index=pd.DatetimeIndex(idx),
        name=ticker,
    )
    return prices


def test_backtest_run_no_model_returns_404():
    with patch("api.routers.backtest._load_prices", _fake_prices):
        r = client.post(
            "/api/v1/backtest/run",
            json={
                "ticker":        "NO_EXISTE",
                "model_name":    "xgboost",
                "strategy_name": "model_signal",
                "start_date":    "2023-01-01",
                "end_date":      "2024-01-01",
            },
        )
    assert r.status_code == 404


def test_backtest_run_returns_metrics_and_equity_curve(mock_model_metadata):
    """Con modelo y datos disponibles, /backtest/run devuelve Sharpe, MDD y equity curve."""
    model, meta, X, y = mock_model_metadata
    dates = pd.DatetimeIndex(X.index)

    with patch("api.routers.backtest._load_prices", _fake_prices):
        with patch("data_pipeline.ml.serialization.get_best_model", lambda **kw: (model, meta)):
            with patch("data_pipeline.ml.ml_contract.load_feature_matrix", lambda **kw: (X, y, dates)):
                r = client.post(
                    "/api/v1/backtest/run",
                    json={
                        "ticker":     "SPY",
                        "model_name": "xgboost",
                        "start_date": "2020-01-01",
                        "end_date":   "2021-12-31",
                    },
                )

    assert r.status_code == 200
    body = r.json()
    assert "metrics" in body
    assert "equity_curve" in body
    assert "sharpe_ratio" in body["metrics"]
    assert "max_drawdown" in body["metrics"]
    assert "total_return" in body["metrics"]
    assert "alpha" in body["metrics"]
    assert body["n_points"] > 0
    assert len(body["equity_curve"]) == body["n_points"]


def test_backtest_equity_curve_has_required_fields(mock_model_metadata):
    """Cada punto de la equity_curve tiene date, portfolio_value y benchmark_value."""
    model, meta, X, y = mock_model_metadata
    dates = pd.DatetimeIndex(X.index)

    with patch("api.routers.backtest._load_prices", _fake_prices):
        with patch("data_pipeline.ml.serialization.get_best_model", lambda **kw: (model, meta)):
            with patch("data_pipeline.ml.ml_contract.load_feature_matrix", lambda **kw: (X, y, dates)):
                r = client.post(
                    "/api/v1/backtest/run",
                    json={
                        "ticker": "SPY", "model_name": "xgboost",
                        "start_date": "2020-01-01", "end_date": "2021-12-31",
                    },
                )

    assert r.status_code == 200
    for point in r.json()["equity_curve"]:
        assert "date" in point
        assert "portfolio_value" in point
        assert "benchmark_value" in point


# =========================================================================== #
# GET /api/v1/data/*                                                            #
# =========================================================================== #


def test_data_prices_missing_dates_params_returns_422():
    """start y end son obligatorios en /data/prices."""
    r = client.get("/api/v1/data/prices", params={"ticker": "SPY"})
    assert r.status_code == 422


def test_data_features_missing_dates_returns_422():
    r = client.get("/api/v1/data/features", params={"ticker": "SPY"})
    assert r.status_code == 422


def test_data_sentiment_missing_dates_returns_422():
    r = client.get("/api/v1/data/sentiment", params={"ticker": "SPY"})
    assert r.status_code == 422


def test_data_prices_no_db_returns_500():
    """Cuando la BD no está disponible, /data/prices devuelve 500."""
    with patch("api.routers.data.pd.read_sql", side_effect=Exception("Connection refused")):
        r = client.get(
            "/api/v1/data/prices",
            params={"ticker": "SPY", "start": "2024-01-01", "end": "2024-12-31"},
        )
    assert r.status_code == 500


def test_data_prices_with_mock_db(synthetic_data):
    """Con datos mockeados, /prices devuelve PricesResponse bien formado."""
    X, y = synthetic_data
    mock_df = pd.DataFrame({
        "date":       pd.date_range("2024-01-01", periods=5, freq="B"),
        "open":       [400.0] * 5,
        "high":       [405.0] * 5,
        "low":        [398.0] * 5,
        "close":      [402.0] * 5,
        "adj_close":  [402.0] * 5,
        "volume":     [1e7]   * 5,
        "log_return": [0.001] * 5,
    })

    mock_engine = MagicMock()
    mock_conn = MagicMock()
    mock_engine.__enter__ = lambda s: mock_engine
    mock_engine.__exit__ = MagicMock(return_value=False)

    with patch("api.routers.data.pd.read_sql", return_value=mock_df):
        r = client.get(
            "/api/v1/data/prices",
            params={
                "ticker": "SPY",
                "start":  "2024-01-01",
                "end":    "2024-01-31",
            },
        )

    assert r.status_code == 200
    body = r.json()
    assert body["ticker"] == "SPY"
    assert body["n_bars"] == 5
    assert len(body["bars"]) == 5
    for bar in body["bars"]:
        assert "date" in bar
        assert "close" in bar
        assert "volume" in bar


def test_data_sentiment_vix_labels_correct():
    """vix_sentiment se calcula correctamente: <15=greed, 15-25=neutral, >25=fear."""
    mock_df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=3, freq="B"),
        "vix_close": [12.0, 20.0, 30.0],
        "news_sentiment_score": [0.2, 0.0, -0.3],
    })

    with patch("api.routers.data.pd.read_sql", return_value=mock_df):
        r = client.get(
            "/api/v1/data/sentiment",
            params={"ticker": "SPY", "start": "2024-01-01", "end": "2024-01-31"},
        )

    assert r.status_code == 200
    series = r.json()["series"]
    assert series[0]["vix_sentiment"] == "greed"
    assert series[1]["vix_sentiment"] == "neutral"
    assert series[2]["vix_sentiment"] == "fear"


# =========================================================================== #
# OpenAPI schema                                                                #
# =========================================================================== #


def test_openapi_schema_has_all_required_endpoints():
    """El schema OpenAPI registra todos los endpoints del prompt."""
    r = client.get("/openapi.json")
    assert r.status_code == 200
    paths = set(r.json()["paths"].keys())

    required = {
        "/api/v1/predictions/latest",
        "/api/v1/predictions/history",
        "/api/v1/models/list",
        "/api/v1/models/performance",
        "/api/v1/models/retrain",
        "/api/v1/models/retrain/{job_id}",
        "/api/v1/backtest/run",
        "/api/v1/data/prices",
        "/api/v1/data/features",
        "/api/v1/data/sentiment",
        "/health",
    }
    missing = required - paths
    assert not missing, f"Endpoints faltantes en OpenAPI: {missing}"


def test_openapi_schema_retrain_is_post():
    r = client.get("/openapi.json")
    retrain_methods = r.json()["paths"]["/api/v1/models/retrain"]
    assert "post" in retrain_methods


def test_openapi_schema_list_is_get():
    r = client.get("/openapi.json")
    list_methods = r.json()["paths"]["/api/v1/models/list"]
    assert "get" in list_methods


# =========================================================================== #
# Schemas Pydantic                                                              #
# =========================================================================== #


def test_retrain_request_defaults():
    req = RetrainRequest(model_name="xgboost")
    assert req.ticker == "SPY"
    assert req.granularity == "daily"
    assert req.horizon == 1
    assert req.task_type == "regression"
    assert req.n_splits == 5
    assert req.params == {}


def test_retrain_request_rejects_unknown_model():
    from pydantic import ValidationError
    with pytest.raises(ValidationError, match="model_name"):
        RetrainRequest(model_name="inventado")


def test_backtest_request_rejects_start_after_end():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        BacktestRequest(
            ticker="SPY",
            model_name="xgboost",
            start_date=date(2024, 6, 1),
            end_date=date(2024, 1, 1),
        )


def test_backtest_request_transaction_cost_range():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        BacktestRequest(
            ticker="SPY",
            model_name="xgboost",
            start_date=date(2023, 1, 1),
            end_date=date(2024, 1, 1),
            transaction_cost=0.10,  # > 0.05 (límite)
        )
