"""
tests/test_optimization_endpoints.py
=======================================
Tests del router api/routers/optimization.py (Fase 3, Prompt D).

Todos los tests usan mocks de BD para evitar dependencias externas.
No se ejecuta Optuna real — los threads del executor no se lanzan.

Cubre:
  - POST /optimize crea job y devuelve 202 con job_id.
  - POST /optimize mismo session_id → segundo devuelve 429.
  - POST /optimize con 2 jobs globales activos → tercer request devuelve 429.
  - GET /optimize/{job_id}/status devuelve progreso.
  - DELETE /optimize/{job_id} marca cancel_requested.
  - GET /optimize/history devuelve lista de jobs.
  - POST /optimize con modelo no soportado devuelve 422.

Ejecutar:
  pytest tests/test_optimization_endpoints.py -v
"""

from __future__ import annotations

import os
import sys
import uuid
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.main import app

client = TestClient(app, raise_server_exceptions=True)

# UUID de sesión fijo para los tests
SESSION_A = str(uuid.uuid4())
SESSION_B = str(uuid.uuid4())

# job_id fijo para tests de status/cancel
FAKE_JOB_ID = str(uuid.uuid4())

# Fila de job simulada para _get_job_row
def _pending_job_row(job_id: str = FAKE_JOB_ID, session_id: str = SESSION_A) -> dict:
    return {
        "job_id":                  job_id,
        "status":                  "pending",
        "n_trials_done":           0,
        "n_trials_total":          50,
        "best_sharpe":             None,
        "started_at":              datetime.now(tz=timezone.utc).isoformat(),
        "finished_at":             None,
        "error_message":           None,
        "estimated_remaining_sec": None,
        "cancel_requested":        False,
    }

def _running_job_row(n_done: int = 23) -> dict:
    row = _pending_job_row()
    row["status"]                  = "running"
    row["n_trials_done"]           = n_done
    row["best_sharpe"]             = 0.412
    row["estimated_remaining_sec"] = 1240
    return row


# =========================================================================== #
# POST /api/v1/models/optimize                                                  #
# =========================================================================== #

class TestLaunchOptimization:

    def test_creates_job_and_returns_202(self):
        """POST con parámetros válidos crea job y devuelve 202 + job_id."""
        with patch("api.routers.optimization._count_active_for_session", return_value=0), \
             patch("api.routers.optimization._count_active_global",       return_value=0), \
             patch("api.routers.optimization._count_study_trials",        return_value=0), \
             patch("api.routers.optimization._insert_job",                return_value=FAKE_JOB_ID), \
             patch("api.routers.optimization._get_executor") as mock_exec:

            mock_executor = MagicMock()
            mock_exec.return_value = mock_executor

            resp = client.post("/api/v1/models/optimize", json={
                "session_id":  SESSION_A,
                "model_name":  "xgboost",
                "granularity": "daily",
                "horizon":     5,
                "task_type":   "regression",
                "n_trials":    10,
            })

        assert resp.status_code == 202, resp.text
        data = resp.json()
        assert "job_id" in data
        assert data["status"] == "pending"
        mock_executor.submit.assert_called_once()

    def test_rate_limit_per_session_returns_429(self):
        """Dos POSTs del mismo session_id → segundo devuelve 429."""
        with patch("api.routers.optimization._count_active_for_session", return_value=1), \
             patch("api.routers.optimization._count_active_global",       return_value=1):

            resp = client.post("/api/v1/models/optimize", json={
                "session_id":  SESSION_A,
                "model_name":  "xgboost",
                "granularity": "daily",
                "horizon":     5,
                "task_type":   "regression",
                "n_trials":    10,
            })

        assert resp.status_code == 429
        assert "Retry-After" in resp.headers
        body = resp.json()
        assert body["detail"]["error"] == "rate_limit_exceeded"
        assert body["detail"]["reason"] == "max_per_session"

    def test_rate_limit_global_returns_429(self):
        """Con 2 jobs activos globales, un tercer POST (otra sesión) devuelve 429."""
        with patch("api.routers.optimization._count_active_for_session", return_value=0), \
             patch("api.routers.optimization._count_active_global",       return_value=2):

            resp = client.post("/api/v1/models/optimize", json={
                "session_id":  SESSION_B,
                "model_name":  "random_forest",
                "granularity": "daily",
                "horizon":     1,
                "task_type":   "regression",
                "n_trials":    5,
            })

        assert resp.status_code == 429
        body = resp.json()
        assert body["detail"]["reason"] == "max_global"

    def test_unsupported_model_returns_422(self):
        """LSTM no es optimizable via Optuna → 422."""
        resp = client.post("/api/v1/models/optimize", json={
            "session_id":  SESSION_A,
            "model_name":  "lstm",
            "granularity": "daily",
            "horizon":     1,
            "task_type":   "regression",
            "n_trials":    10,
        })
        assert resp.status_code == 422

    def test_n_trials_capped_at_max(self):
        """n_trials > MAX_N_TRIALS se recorta silenciosamente."""
        captured = {}

        def fake_insert(session_id, model_name, granularity, horizon, task_type,
                        n_trials, n_trials_study_at_start=0):
            captured["n_trials"] = n_trials
            return FAKE_JOB_ID

        with patch("api.routers.optimization._count_active_for_session", return_value=0), \
             patch("api.routers.optimization._count_active_global",       return_value=0), \
             patch("api.routers.optimization._count_study_trials",        return_value=0), \
             patch("api.routers.optimization._insert_job",                side_effect=fake_insert), \
             patch("api.routers.optimization._get_executor") as mock_exec:

            mock_exec.return_value = MagicMock()
            resp = client.post("/api/v1/models/optimize", json={
                "session_id":  SESSION_A,
                "model_name":  "xgboost",
                "granularity": "daily",
                "horizon":     5,
                "task_type":   "regression",
                "n_trials":    9999,  # muy por encima del máximo
            })

        assert resp.status_code == 202
        from api.routers.optimization import MAX_N_TRIALS
        assert captured["n_trials"] <= MAX_N_TRIALS


# =========================================================================== #
# GET /api/v1/models/optimize/{job_id}/status                                   #
# =========================================================================== #

class TestOptimizeStatus:

    def test_returns_progress_for_running_job(self):
        """Simular un job en running con n_trials_done=23 → endpoint devuelve esa info."""
        with patch("api.routers.optimization._get_job_row", return_value=_running_job_row(23)):
            resp = client.get(f"/api/v1/models/optimize/{FAKE_JOB_ID}/status")

        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "running"
        assert data["n_trials_done"] == 23
        assert data["best_sharpe"] == pytest.approx(0.412)
        assert data["estimated_remaining_sec"] == 1240

    def test_returns_404_for_unknown_job(self):
        """job_id desconocido → 404."""
        with patch("api.routers.optimization._get_job_row", return_value=None):
            resp = client.get(f"/api/v1/models/optimize/{FAKE_JOB_ID}/status")
        assert resp.status_code == 404

    def test_elapsed_sec_is_present(self):
        """elapsed_sec debe estar presente y ser >= 0."""
        with patch("api.routers.optimization._get_job_row", return_value=_running_job_row()):
            resp = client.get(f"/api/v1/models/optimize/{FAKE_JOB_ID}/status")
        assert resp.status_code == 200
        data = resp.json()
        assert "elapsed_sec" in data
        assert data["elapsed_sec"] >= 0


# =========================================================================== #
# DELETE /api/v1/models/optimize/{job_id}                                       #
# =========================================================================== #

class TestCancelOptimization:

    def test_cancel_running_job_marks_cancel_requested(self):
        """DELETE sobre job running → devuelve 200 y llama a _update_job con cancel_requested=True."""
        with patch("api.routers.optimization._get_job_row", return_value=_running_job_row()), \
             patch("api.routers.optimization._update_job") as mock_update:

            resp = client.delete(f"/api/v1/models/optimize/{FAKE_JOB_ID}")

        assert resp.status_code == 200
        mock_update.assert_called_once_with(FAKE_JOB_ID, cancel_requested=True)

    def test_cancel_pending_job_is_allowed(self):
        """DELETE sobre job pending también es válido."""
        with patch("api.routers.optimization._get_job_row", return_value=_pending_job_row()), \
             patch("api.routers.optimization._update_job"):

            resp = client.delete(f"/api/v1/models/optimize/{FAKE_JOB_ID}")
        assert resp.status_code == 200

    def test_cancel_done_job_returns_409(self):
        """DELETE sobre job ya terminado → 409 (estado terminal)."""
        done_row = _pending_job_row()
        done_row["status"] = "done"
        with patch("api.routers.optimization._get_job_row", return_value=done_row):
            resp = client.delete(f"/api/v1/models/optimize/{FAKE_JOB_ID}")
        assert resp.status_code == 409

    def test_cancel_unknown_job_returns_404(self):
        with patch("api.routers.optimization._get_job_row", return_value=None):
            resp = client.delete(f"/api/v1/models/optimize/{FAKE_JOB_ID}")
        assert resp.status_code == 404


# =========================================================================== #
# GET /api/v1/models/optimize/history                                           #
# =========================================================================== #

class TestOptimizeHistory:

    def test_history_returns_list(self):
        """GET /history devuelve lista (puede estar vacía)."""
        with patch("api.routers.optimization._engine") as mock_eng:
            mock_conn = MagicMock()
            mock_conn.__enter__ = MagicMock(return_value=mock_conn)
            mock_conn.__exit__  = MagicMock(return_value=False)
            mock_conn.execute.return_value.fetchall.return_value = []
            mock_eng.connect.return_value = mock_conn

            resp = client.get(f"/api/v1/models/optimize/history?session_id={SESSION_A}")

        assert resp.status_code == 200
        assert isinstance(resp.json(), list)


# =========================================================================== #
# Regression guard — :param::TYPE bug must never come back                     #
# =========================================================================== #

def test_no_sqlalchemy_cast_colon_syntax_in_optimization_router():
    """
    Ensures none of the SQL queries in optimization.py use the broken
    :param::TYPE syntax that makes SQLAlchemy parse the double-colon as
    part of the parameter name, causing a psycopg2 ProgrammingError.

    Correct form: CAST(:param AS TYPE)
    Broken form:  :param::TYPE  (SQLAlchemy ≥ 1.4 rejects this)

    This test fails at import time if the pattern reappears, making CI
    catch the regression before it reaches production.
    """
    import re
    import pathlib

    router_path = pathlib.Path(__file__).parent.parent.parent / "api" / "routers" / "optimization.py"
    assert router_path.exists(), f"Router file not found: {router_path}"

    source = router_path.read_text()

    # Match :word_chars followed immediately by :: (the offending pattern)
    # Exclude column-level casts which are fine: these appear after a space
    # or after an identifier NOT preceded by a colon-param sigil.
    # The regex looks for :<identifier>:: which is the broken form.
    bad_pattern = re.compile(r":[a-zA-Z_]\w*::[A-Za-z]")
    matches = bad_pattern.findall(source)

    assert not matches, (
        f"Broken SQLAlchemy cast syntax found in optimization.py: {matches}. "
        "Use CAST(:param AS TYPE) instead of :param::TYPE."
    )
