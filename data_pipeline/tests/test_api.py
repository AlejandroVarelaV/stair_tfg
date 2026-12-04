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
from contextlib import contextmanager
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
#
# /retrain ya no ejecuta in-process: encola en la tabla `jobs` vía
# api.jobs.queue.enqueue. Se mockea enqueue/get_job en vez de dejar que
# toquen Postgres real — de lo contrario cada test insertaría una fila
# 'queued' real para owner_user_id=1 y la suite agotaría
# MAX_ACTIVE_JOBS_PER_USER (5) a partir del sexto POST sin mockear.


def _fake_job_row(
    job_id: int = 1,
    owner_user_id: int = 1,
    status: str = "queued",
    params: dict | None = None,
    result: dict | None = None,
    error_message: str | None = None,
    started_at=None,
    finished_at=None,
) -> dict:
    """Fila simulada de la tabla `jobs` para GET /retrain/{job_id}."""
    return {
        "id":             job_id,
        "owner_user_id":  owner_user_id,
        "kind":           "retrain",
        "status":         status,
        "params":         params or {"model_name": "ridge", "hyperparams": {}},
        "result":         result,
        "error_message":  error_message,
        "worker_id":      None,
        "heartbeat_at":   None,
        "created_at":     datetime.now(tz=timezone.utc),
        "started_at":     started_at,
        "finished_at":    finished_at,
    }


def test_retrain_returns_job_id(auth_override):
    """POST /retrain encola y devuelve el id de la fila jobs (criterio de aceptación)."""
    with patch("api.routers.models.enqueue", return_value=42) as mock_enqueue:
        r = client.post(
            "/api/v1/models/retrain",
            json={"model_name": "ridge", "ticker": "SPY", "granularity": "daily", "horizon": 1},
        )
    assert r.status_code == 202
    assert r.json()["job_id"] == "42"
    mock_enqueue.assert_called_once()


def test_retrain_enqueues_with_correct_owner(auth_override):
    """enqueue() recibe owner_user_id=current_user['id'] y kind='retrain'."""
    with patch("api.routers.models.enqueue", return_value=7) as mock_enqueue:
        r = client.post(
            "/api/v1/models/retrain",
            json={"model_name": "xgboost", "ticker": "SPY"},
        )
    assert r.status_code == 202
    kwargs = mock_enqueue.call_args.kwargs
    assert kwargs["user_id"] == auth_override["id"]
    assert kwargs["kind"] == "retrain"
    assert kwargs["params"]["model_name"] == "xgboost"
    assert kwargs["params"]["hyperparams"] == {}


def test_retrain_initial_status_is_queued(auth_override):
    """El status inicial del job es 'queued'."""
    with patch("api.routers.models.enqueue", return_value=1):
        r = client.post(
            "/api/v1/models/retrain",
            json={"model_name": "lasso", "ticker": "SPY"},
        )
    assert r.json()["status"] == "queued"


def test_retrain_invalid_model_name_returns_422(auth_override):
    r = client.post(
        "/api/v1/models/retrain",
        json={"model_name": "modelo_que_no_existe"},
    )
    assert r.status_code == 422


def test_retrain_invalid_granularity_returns_422(auth_override):
    r = client.post(
        "/api/v1/models/retrain",
        json={"model_name": "ridge", "granularity": "quarterly"},
    )
    assert r.status_code == 422


def test_retrain_horizon_above_252_returns_422(auth_override):
    r = client.post(
        "/api/v1/models/retrain",
        json={"model_name": "ridge", "horizon": 300},
    )
    assert r.status_code == 422


def test_retrain_invalid_task_type_returns_422(auth_override):
    r = client.post(
        "/api/v1/models/retrain",
        json={"model_name": "xgboost", "task_type": "clustering"},
    )
    assert r.status_code == 422


def test_retrain_non_spy_ticker_returns_422(auth_override):
    """El worker entrena 'SPY' siempre (hardcodeado) — pedir otro ticker se
    rechaza en vez de encolarse y entrenar algo distinto en silencio."""
    r = client.post(
        "/api/v1/models/retrain",
        json={"model_name": "ridge", "ticker": "AAPL"},
    )
    assert r.status_code == 422


def test_retrain_use_hpo_returns_422(auth_override):
    """use_hpo no tiene equivalente en handle_retrain — se rechaza, no se ignora."""
    r = client.post(
        "/api/v1/models/retrain",
        json={"model_name": "xgboost", "use_hpo": True},
    )
    assert r.status_code == 422


def test_retrain_all_valid_model_names_accepted(auth_override):
    """Todos los modelos del registry son nombres válidos en /retrain — el
    endpoint no filtra por familia (decisión: el límite lo aplica el worker
    al ejecutar, no el endpoint al encolar)."""
    valid_names = ["baseline_mean", "ridge", "lasso", "random_forest", "xgboost", "lstm"]
    with patch("api.routers.models.enqueue", side_effect=list(range(1, len(valid_names) + 1))):
        for name in valid_names:
            r = client.post(
                "/api/v1/models/retrain",
                json={"model_name": name, "ticker": "SPY"},
            )
            assert r.status_code == 202, f"{name} devolvió {r.status_code}: {r.text}"


def test_retrain_with_custom_params_accepted(auth_override):
    """params opcionales se aceptan y viajan como 'hyperparams' en el payload encolado."""
    with patch("api.routers.models.enqueue", return_value=1) as mock_enqueue:
        r = client.post(
            "/api/v1/models/retrain",
            json={
                "model_name": "xgboost",
                "params": {"n_estimators": 200, "max_depth": 4},
            },
        )
    assert r.status_code == 202
    kwargs = mock_enqueue.call_args.kwargs
    assert kwargs["params"]["hyperparams"] == {"n_estimators": 200, "max_depth": 4}


def test_retrain_with_optimize_job_id_builds_case_b_payload(auth_override):
    """optimize_job_id presente construye el payload de caso B (hereda de un optimize)."""
    with patch("api.routers.models.enqueue", return_value=1) as mock_enqueue:
        r = client.post(
            "/api/v1/models/retrain",
            json={"model_name": "xgboost", "optimize_job_id": 99},
        )
    assert r.status_code == 202
    kwargs = mock_enqueue.call_args.kwargs
    assert kwargs["params"]["optimize_job_id"] == 99
    assert "hyperparams" not in kwargs["params"]


def test_retrain_queue_limit_returns_429(auth_override):
    """Si enqueue() rechaza por límite de jobs activos, el endpoint da 429, no 500."""
    from api.jobs.queue import QueueLimitError
    with patch("api.routers.models.enqueue", side_effect=QueueLimitError("límite alcanzado")):
        r = client.post(
            "/api/v1/models/retrain",
            json={"model_name": "ridge"},
        )
    assert r.status_code == 429


# =========================================================================== #
# GET /api/v1/models/retrain/{job_id}                                           #
# =========================================================================== #


def test_retrain_status_known_job_returns_200(auth_override):
    with patch("api.routers.models.get_queue_job", return_value=_fake_job_row(job_id=1)):
        r = client.get("/api/v1/models/retrain/1")
    assert r.status_code == 200


def test_retrain_status_has_required_fields(auth_override):
    row = _fake_job_row(job_id=1, params={"model_name": "ridge"})
    with patch("api.routers.models.get_queue_job", return_value=row):
        r = client.get("/api/v1/models/retrain/1")
    body = r.json()
    assert body["job_id"] == "1"
    assert body["status"] in ("queued", "running", "done", "failed", "cancelled")
    assert body["model_name"] == "ridge"


def test_retrain_status_unknown_job_returns_404(auth_override):
    with patch("api.routers.models.get_queue_job", return_value=None):
        r = client.get("/api/v1/models/retrain/999999")
    assert r.status_code == 404


def test_retrain_status_non_numeric_job_id_returns_404(auth_override):
    """job_id no numérico (p.ej. el UUID del contrato viejo) → 404, no 500."""
    r = client.get("/api/v1/models/retrain/00000000-0000-0000-0000-000000000000")
    assert r.status_code == 404


def test_retrain_status_other_users_job_returns_404(auth_override):
    """Job existente pero de OTRO usuario → 404, no 403 (no revela que existe)."""
    row = _fake_job_row(job_id=5, owner_user_id=999)
    with patch("api.routers.models.get_queue_job", return_value=row):
        r = client.get("/api/v1/models/retrain/5")
    assert r.status_code == 404


def test_retrain_status_passes_through_failed(auth_override):
    """status='failed' en jobs viaja tal cual (sin colapsar a 'error'), y
    error_message viaja en el campo 'error'."""
    row = _fake_job_row(job_id=2, status="failed", error_message="ValueError: boom")
    with patch("api.routers.models.get_queue_job", return_value=row):
        r = client.get("/api/v1/models/retrain/2")
    body = r.json()
    assert body["status"] == "failed"
    assert body["error"] == "ValueError: boom"


def test_retrain_status_passes_through_cancelled(auth_override):
    """status='cancelled' en jobs viaja tal cual (sin colapsar a 'error') —
    el cliente distingue cancelado de fallo real por este campo, no por el
    texto de 'error'."""
    row = _fake_job_row(job_id=6, status="cancelled")
    with patch("api.routers.models.get_queue_job", return_value=row):
        r = client.get("/api/v1/models/retrain/6")
    body = r.json()
    assert body["status"] == "cancelled"


def test_retrain_status_maps_done_with_result(auth_override):
    """status='done' pasa el result de handle_retrain tal cual (mismas claves,
    no las directional_acc/oos_metrics del contrato in-process viejo)."""
    result = {"model_run_id": 123, "model_path": "models/users/1/xgboost.pkl"}
    row = _fake_job_row(job_id=3, status="done", result=result)
    with patch("api.routers.models.get_queue_job", return_value=row):
        r = client.get("/api/v1/models/retrain/3")
    body = r.json()
    assert body["status"] == "done"
    assert body["result"] == result


def test_retrain_status_different_jobs_independent(auth_override):
    """Dos jobs tienen job_ids distintos y estados independientes (mismo dueño)."""
    row1 = _fake_job_row(job_id=10, params={"model_name": "ridge"})
    row2 = _fake_job_row(job_id=11, params={"model_name": "lasso"})
    rows_by_id = {10: row1, 11: row2}

    with patch("api.routers.models.get_queue_job", side_effect=rows_by_id.get):
        s1 = client.get("/api/v1/models/retrain/10").json()
        s2 = client.get("/api/v1/models/retrain/11").json()
    assert s1["model_name"] == "ridge"
    assert s2["model_name"] == "lasso"


# =========================================================================== #
# POST /api/v1/models/retrain/{job_id}/cancel                                  #
# =========================================================================== #
#
# migración 039 añade jobs.cancel_requested; el worker lo comprueba entre
# folds para abortar un 'running'. Estos tests mockean get_queue_job (lectura)
# y mark_cancelled/request_cancel (escritura) — no tocan Postgres real, igual
# que el bloque de arriba.


def test_retrain_cancel_running_job_returns_202_and_requests_cancel(auth_override):
    """Job propio 'running' → 202, y se llama a request_cancel(job_id, owner_user_id)
    (solo marca el flag; NO se pasa a 'cancelled' aquí — eso lo hace el worker)."""
    row = _fake_job_row(job_id=1, status="running")
    with patch("api.routers.models.get_queue_job", return_value=row), \
         patch("api.routers.models.request_cancel") as mock_request_cancel, \
         patch("api.routers.models.mark_cancelled") as mock_mark_cancelled:
        r = client.post("/api/v1/models/retrain/1/cancel")

    assert r.status_code == 202
    body = r.json()
    assert body["job_id"] == "1"
    assert body["status"] == "running"
    mock_request_cancel.assert_called_once_with(1, auth_override["id"])
    mock_mark_cancelled.assert_not_called()


def test_retrain_cancel_queued_job_marks_cancelled_directly(auth_override):
    """Job propio 'queued' → 202, y se cancela YA (mark_cancelled), no solo se
    marca el flag: un 'queued' nunca pasa por el checkpoint del worker que
    mira cancel_requested, así que solo marcar el flag no tendría efecto."""
    row = _fake_job_row(job_id=2, status="queued")
    with patch("api.routers.models.get_queue_job", return_value=row), \
         patch("api.routers.models.request_cancel") as mock_request_cancel, \
         patch("api.routers.models.mark_cancelled") as mock_mark_cancelled:
        r = client.post("/api/v1/models/retrain/2/cancel")

    assert r.status_code == 202
    body = r.json()
    assert body["job_id"] == "2"
    assert body["status"] == "cancelled"
    mock_mark_cancelled.assert_called_once_with(2)
    mock_request_cancel.assert_not_called()


def test_retrain_cancel_other_users_job_returns_404(auth_override):
    """Job existente pero de OTRO usuario → 404, no 403 (no revela que existe),
    mismo criterio que GET /retrain/{job_id}."""
    row = _fake_job_row(job_id=3, owner_user_id=999, status="running")
    with patch("api.routers.models.get_queue_job", return_value=row):
        r = client.post("/api/v1/models/retrain/3/cancel")
    assert r.status_code == 404


def test_retrain_cancel_unknown_job_returns_404(auth_override):
    with patch("api.routers.models.get_queue_job", return_value=None):
        r = client.post("/api/v1/models/retrain/999999/cancel")
    assert r.status_code == 404


def test_retrain_cancel_non_numeric_job_id_returns_404(auth_override):
    r = client.post("/api/v1/models/retrain/00000000-0000-0000-0000-000000000000/cancel")
    assert r.status_code == 404


def test_retrain_cancel_done_job_returns_409(auth_override):
    """Job ya 'done' → 409, no 202: cancelar algo que ya terminó no tiene
    efecto, y responder 202 mentiría sobre haber cancelado algo."""
    row = _fake_job_row(job_id=4, status="done", result={"model_run_id": 1})
    with patch("api.routers.models.get_queue_job", return_value=row):
        r = client.post("/api/v1/models/retrain/4/cancel")
    assert r.status_code == 409


@pytest.mark.parametrize("terminal_status", ["failed", "cancelled"])
def test_retrain_cancel_other_terminal_statuses_return_409(auth_override, terminal_status):
    row = _fake_job_row(job_id=5, status=terminal_status)
    with patch("api.routers.models.get_queue_job", return_value=row):
        r = client.post("/api/v1/models/retrain/5/cancel")
    assert r.status_code == 409


def test_retrain_cancel_without_token_returns_401():
    """POST /retrain/{job_id}/cancel sin Authorization → 401, no 404."""
    r = client.post("/api/v1/models/retrain/1/cancel")
    assert r.status_code == 401


# =========================================================================== #
# Regresión de seguridad — sin token, 401                                      #
# =========================================================================== #


def test_retrain_without_token_returns_401():
    """POST /retrain sin Authorization → 401. Detecta si se quita el Depends
    de get_current_user por accidente en el futuro."""
    r = client.post(
        "/api/v1/models/retrain",
        json={"model_name": "ridge", "ticker": "SPY", "granularity": "daily", "horizon": 1},
    )
    assert r.status_code == 401


def test_retrain_status_without_token_returns_401():
    """GET /retrain/{job_id} sin Authorization → 401, no 404."""
    r = client.get("/api/v1/models/retrain/1")
    assert r.status_code == 401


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


@contextmanager
def _fake_backtest_slot():
    """Simula try_acquire_slot() concediendo siempre el hueco de concurrencia
    -- estos tests prueban el motor de backtest, no la cuota/concurrencia
    añadidas al endpoint (ver data_pipeline/tests/test_backtest_quota_and_guards.py)."""
    yield object()


def test_backtest_run_start_after_end_returns_422(auth_override):
    with patch("api.routers.backtest.try_acquire_slot", side_effect=_fake_backtest_slot), \
         patch("api.routers.backtest._reserve_quota", return_value=True):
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


def test_backtest_run_no_model_returns_404(auth_override):
    with patch("api.routers.backtest._load_prices", _fake_prices), \
         patch("api.routers.backtest.try_acquire_slot", side_effect=_fake_backtest_slot), \
         patch("api.routers.backtest._reserve_quota", return_value=True):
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


def test_backtest_run_returns_metrics_and_equity_curve(mock_model_metadata, auth_override):
    """Con modelo y datos disponibles, /backtest/run devuelve Sharpe, MDD y equity curve."""
    model, meta, X, y = mock_model_metadata
    dates = pd.DatetimeIndex(X.index)

    with patch("api.routers.backtest._load_prices", _fake_prices), \
         patch("api.routers.backtest.try_acquire_slot", side_effect=_fake_backtest_slot), \
         patch("api.routers.backtest._reserve_quota", return_value=True):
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


def test_backtest_equity_curve_has_required_fields(mock_model_metadata, auth_override):
    """Cada punto de la equity_curve tiene date, portfolio_value y benchmark_value."""
    model, meta, X, y = mock_model_metadata
    dates = pd.DatetimeIndex(X.index)

    with patch("api.routers.backtest._load_prices", _fake_prices), \
         patch("api.routers.backtest.try_acquire_slot", side_effect=_fake_backtest_slot), \
         patch("api.routers.backtest._reserve_quota", return_value=True):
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
