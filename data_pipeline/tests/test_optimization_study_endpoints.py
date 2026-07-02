"""
tests/test_optimization_study_endpoints.py
============================================
Tests de los 3 nuevos endpoints de estudio Optuna (Fase 1, Prompt D.1):
  GET  /optimize/study/trials
  GET  /optimize/study/best_params
  DELETE /optimize/study

También cubre:
  - n_trials_study_at_start guardado correctamente al crear job
  - n_trials_this_session calculado correctamente en status response
  - La nueva columna n_trials_study_at_start no rompe el INSERT existente

Todos usan mocks — ningún test ejecuta Optuna real.

Ejecutar:
  pytest tests/test_optimization_study_endpoints.py -v
"""

from __future__ import annotations

import os
import sys
import uuid
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.main import app

client = TestClient(app, raise_server_exceptions=True)

FAKE_JOB_ID = str(uuid.uuid4())
SESSION_A   = str(uuid.uuid4())

BASE_PARAMS = {
    "model_name":  "xgboost",
    "granularity": "daily",
    "horizon":     5,
    "task_type":   "regression",
}


# =========================================================================== #
# GET /optimize/study/trials                                                    #
# =========================================================================== #

class TestStudyTrialsEndpoint:

    def _mock_study(self, n_trials: int = 5, best_value: float = 0.19):
        """Construye un mock de optuna.Study con n trials COMPLETE."""
        study = MagicMock()
        study.study_name = "xgboost_daily_5d_regression"
        study.best_value = best_value

        class FakeState:
            name = "COMPLETE"

        trials = []
        for i in range(n_trials):
            t = MagicMock()
            t.number = i
            t.value  = 0.05 + i * 0.03
            t.state  = FakeState()
            trials.append(t)
        study.trials = trials
        # best_trial is not None so best_value is accessible
        study.best_trial = trials[-1] if trials else None
        return study

    def test_returns_trial_history(self):
        """GET /study/trials devuelve array con n_trials y best_value."""
        mock_study = self._mock_study(n_trials=5)

        with patch("api.routers.optimization.get_or_create_study", return_value=mock_study):
            resp = client.get("/api/v1/models/optimize/study/trials", params=BASE_PARAMS)

        assert resp.status_code == 200
        data = resp.json()
        assert data["n_trials"] == 5
        assert data["best_value"] == pytest.approx(0.19)
        assert len(data["trials"]) == 5
        assert data["trials"][0]["number"] == 0
        assert data["trials"][0]["state"] == "COMPLETE"

    def test_best_so_far_is_monotonic(self):
        """best_so_far nunca decrece a lo largo de los trials."""
        mock_study = self._mock_study(n_trials=6)

        with patch("api.routers.optimization.get_or_create_study", return_value=mock_study):
            resp = client.get("/api/v1/models/optimize/study/trials", params=BASE_PARAMS)

        trials = resp.json()["trials"]
        bests = [t["best_so_far"] for t in trials if t["best_so_far"] is not None]
        for i in range(1, len(bests)):
            assert bests[i] >= bests[i - 1], "best_so_far no es monótonamente creciente"

    def test_returns_404_if_study_not_found(self):
        """Estudio inexistente → 404."""
        with patch("api.routers.optimization.get_or_create_study", side_effect=Exception("study not found")):
            resp = client.get("/api/v1/models/optimize/study/trials", params=BASE_PARAMS)
        assert resp.status_code == 404

    def test_pruned_trial_has_null_value(self):
        """Trials PRUNED tienen value=null pero best_so_far del trial anterior."""
        study = MagicMock()
        study.study_name = "xgboost_daily_5d_regression"
        study.best_value = 0.10

        class Complete:
            name = "COMPLETE"
        class Pruned:
            name = "PRUNED"

        t0 = MagicMock(); t0.number=0; t0.value=0.10; t0.state=Complete()
        t1 = MagicMock(); t1.number=1; t1.value=None;  t1.state=Pruned()
        study.trials = [t0, t1]
        study.best_trial = t0

        with patch("api.routers.optimization.get_or_create_study", return_value=study):
            resp = client.get("/api/v1/models/optimize/study/trials", params=BASE_PARAMS)

        assert resp.status_code == 200
        trials = resp.json()["trials"]
        assert trials[1]["state"] == "PRUNED"
        assert trials[1]["value"] is None
        assert trials[1]["best_so_far"] == pytest.approx(0.10)


# =========================================================================== #
# GET /optimize/study/best_params                                               #
# =========================================================================== #

class TestStudyBestParamsEndpoint:

    def test_returns_best_params(self):
        """GET /study/best_params devuelve params + best_value + n_trials."""
        best_params = {"n_estimators": 480, "max_depth": 7, "learning_rate": 0.082}
        mock_study  = MagicMock()
        mock_study.best_value  = 0.2104
        mock_study.study_name  = "xgboost_daily_5d_regression"
        mock_study.trials      = [MagicMock()] * 100
        mock_study.best_trial  = MagicMock()

        with patch("api.routers.optimization.get_best_params_from_study", return_value=best_params), \
             patch("api.routers.optimization.get_or_create_study", return_value=mock_study):
            resp = client.get("/api/v1/models/optimize/study/best_params", params=BASE_PARAMS)

        assert resp.status_code == 200
        data = resp.json()
        assert data["params"]["n_estimators"] == 480
        assert data["best_value"] == pytest.approx(0.2104)
        assert data["n_trials"] == 100

    def test_returns_404_if_no_study(self):
        """Sin estudio previo → get_best_params_from_study devuelve None → 404."""
        with patch("api.routers.optimization.get_best_params_from_study", return_value=None):
            resp = client.get("/api/v1/models/optimize/study/best_params", params=BASE_PARAMS)
        assert resp.status_code == 404


# =========================================================================== #
# DELETE /optimize/study                                                        #
# =========================================================================== #

class TestDeleteStudyEndpoint:

    def test_deletes_study_and_returns_n_removed(self):
        """DELETE elimina el estudio y devuelve n_trials_removed."""
        mock_study = MagicMock()
        mock_study.trials = [MagicMock()] * 50
        mock_study.study_name = "xgboost_daily_5d_regression"
        mock_storage = MagicMock()

        with patch("api.routers.optimization._count_active_for_study", return_value=0), \
             patch("api.routers.optimization.get_study_name",
                   return_value="xgboost_daily_5d_regression"), \
             patch("optuna.storages.RDBStorage", return_value=mock_storage), \
             patch("optuna.load_study",   return_value=mock_study), \
             patch("optuna.delete_study", return_value=None):

            resp = client.delete("/api/v1/models/optimize/study", params=BASE_PARAMS)

        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["deleted"] is True
        assert data["n_trials_removed"] == 50

    def test_returns_409_if_active_job(self):
        """DELETE devuelve 409 si hay un job activo usando el estudio."""
        with patch("api.routers.optimization._count_active_for_study", return_value=1), \
             patch("api.routers.optimization.get_study_name",
                   return_value="xgboost_daily_5d_regression"):

            resp = client.delete("/api/v1/models/optimize/study", params=BASE_PARAMS)

        assert resp.status_code == 409


# =========================================================================== #
# n_trials_study_at_start — snapshot al crear job                              #
# =========================================================================== #

class TestStudySnapshot:

    def test_optimize_post_records_study_snapshot(self):
        """Al crear job, n_trials_study_at_start se pasa correctamente a _insert_job."""
        captured = {}

        def fake_insert(session_id, model_name, granularity, horizon, task_type,
                        n_trials, n_trials_study_at_start=0):
            captured["snap"] = n_trials_study_at_start
            return FAKE_JOB_ID

        with patch("api.routers.optimization._count_active_for_session", return_value=0), \
             patch("api.routers.optimization._count_active_global",       return_value=0), \
             patch("api.routers.optimization._count_study_trials",        return_value=42), \
             patch("api.routers.optimization._insert_job",                side_effect=fake_insert), \
             patch("api.routers.optimization._get_executor") as mock_exec:

            mock_exec.return_value = MagicMock()
            resp = client.post("/api/v1/models/optimize", json={
                "session_id":  SESSION_A,
                "model_name":  "xgboost",
                "granularity": "daily",
                "horizon":     5,
                "task_type":   "regression",
                "n_trials":    10,
            })

        assert resp.status_code == 202
        assert captured.get("snap") == 42, f"Expected snap=42, got {captured.get('snap')}"

    def test_status_calculates_session_trials(self):
        """n_trials_this_session = n_trials_done - n_trials_study_at_start."""
        from datetime import datetime, timezone

        job_row = {
            "job_id":                    FAKE_JOB_ID,
            "status":                    "running",
            "n_trials_done":             63,
            "n_trials_total":            50,
            "best_sharpe":               0.19,
            "started_at":                datetime.now(tz=timezone.utc).isoformat(),
            "finished_at":               None,
            "error_message":             None,
            "estimated_remaining_sec":   1200,
            "cancel_requested":          False,
            "n_trials_study_at_start":   50,
            "n_trials_this_session":     13,
        }

        with patch("api.routers.optimization._get_job_row", return_value=job_row):
            resp = client.get(f"/api/v1/models/optimize/{FAKE_JOB_ID}/status")

        assert resp.status_code == 200
        data = resp.json()
        assert data["n_trials_study_at_start"] == 50
        assert data["n_trials_this_session"]   == 13
        assert data["n_trials_done"]           == 63
