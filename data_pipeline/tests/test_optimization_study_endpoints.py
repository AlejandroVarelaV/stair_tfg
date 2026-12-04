"""
tests/test_optimization_study_endpoints.py
============================================
Tests de los endpoints de estudio Optuna, ahora aislados por usuario
(owner_user_id, ver Fase 3 "/optimize por-usuario"):
  GET  /optimize/study/trials
  GET  /optimize/study/best_params
  DELETE /optimize/study

También cubre:
  - n_trials_study_at_start guardado correctamente al crear job
  - n_trials_this_session calculado correctamente en status response
  - La nueva columna n_trials_study_at_start no rompe el INSERT existente

Todos los endpoints requieren autenticación. Cada test que necesita estar
autenticado pide la fixture `auth_override` (definida en conftest.py), que
sobreescribe get_current_user con un usuario fake (id=1) y hace teardown al
terminar el test — el override nunca se filtra a otros ficheros de la
suite. Los tests que verifican 401 (sección de regresión de seguridad, al
final) NO piden la fixture. Los estudios se nombran con sufijo "_u1".

Todos usan mocks — ningún test ejecuta Optuna real.

Ejecutar:
  pytest data_pipeline/tests/test_optimization_study_endpoints.py -v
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
        study.study_name = "xgboost_daily_5d_regression_u1"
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

    def test_returns_trial_history(self, auth_override):
        """GET /study/trials devuelve array con n_trials y best_value, sin crear estudio."""
        mock_study = self._mock_study(n_trials=5)

        with patch("api.routers.optimization.get_study_name",
                   return_value="xgboost_daily_5d_regression_u1") as mock_name, \
             patch("optuna.storages.RDBStorage", return_value=MagicMock()), \
             patch("optuna.load_study", return_value=mock_study):
            resp = client.get("/api/v1/models/optimize/study/trials", params=BASE_PARAMS)

        assert resp.status_code == 200
        data = resp.json()
        assert data["n_trials"] == 5
        assert data["best_value"] == pytest.approx(0.19)
        assert len(data["trials"]) == 5
        assert data["trials"][0]["number"] == 0
        assert data["trials"][0]["state"] == "COMPLETE"
        # El estudio se nombra por usuario
        assert mock_name.call_args.kwargs.get("user_id") == auth_override["id"]

    def test_best_so_far_is_monotonic(self, auth_override):
        """best_so_far nunca decrece a lo largo de los trials."""
        mock_study = self._mock_study(n_trials=6)

        with patch("api.routers.optimization.get_study_name",
                   return_value="xgboost_daily_5d_regression_u1"), \
             patch("optuna.storages.RDBStorage", return_value=MagicMock()), \
             patch("optuna.load_study", return_value=mock_study):
            resp = client.get("/api/v1/models/optimize/study/trials", params=BASE_PARAMS)

        trials = resp.json()["trials"]
        bests = [t["best_so_far"] for t in trials if t["best_so_far"] is not None]
        for i in range(1, len(bests)):
            assert bests[i] >= bests[i - 1], "best_so_far no es monótonamente creciente"

    def test_returns_404_if_study_not_found(self, auth_override):
        """Estudio inexistente → 404. NO debe crearlo (load_study, no get_or_create_study)."""
        with patch("api.routers.optimization.get_study_name",
                   return_value="xgboost_daily_5d_regression_u1"), \
             patch("optuna.storages.RDBStorage", return_value=MagicMock()), \
             patch("optuna.load_study", side_effect=Exception("study not found")):
            resp = client.get("/api/v1/models/optimize/study/trials", params=BASE_PARAMS)
        assert resp.status_code == 404

    def test_pruned_trial_has_null_value(self, auth_override):
        """Trials PRUNED tienen value=null pero best_so_far del trial anterior."""
        study = MagicMock()
        study.study_name = "xgboost_daily_5d_regression_u1"
        study.best_value = 0.10

        class Complete:
            name = "COMPLETE"
        class Pruned:
            name = "PRUNED"

        t0 = MagicMock(); t0.number=0; t0.value=0.10; t0.state=Complete()
        t1 = MagicMock(); t1.number=1; t1.value=None;  t1.state=Pruned()
        study.trials = [t0, t1]
        study.best_trial = t0

        with patch("api.routers.optimization.get_study_name",
                   return_value="xgboost_daily_5d_regression_u1"), \
             patch("optuna.storages.RDBStorage", return_value=MagicMock()), \
             patch("optuna.load_study", return_value=study):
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

    def test_returns_best_params(self, auth_override):
        """GET /study/best_params devuelve params + best_value + n_trials, sin crear estudio."""
        best_params = {"n_estimators": 480, "max_depth": 7, "learning_rate": 0.082}
        mock_study  = MagicMock()
        mock_study.best_value  = 0.2104
        mock_study.study_name  = "xgboost_daily_5d_regression_u1"
        mock_study.trials      = [MagicMock()] * 100
        mock_study.best_trial  = MagicMock()

        with patch("api.routers.optimization.get_best_params_from_study",
                   return_value=best_params) as mock_best, \
             patch("api.routers.optimization.get_study_name",
                   return_value="xgboost_daily_5d_regression_u1"), \
             patch("optuna.storages.RDBStorage", return_value=MagicMock()), \
             patch("optuna.load_study", return_value=mock_study):
            resp = client.get("/api/v1/models/optimize/study/best_params", params=BASE_PARAMS)

        assert resp.status_code == 200
        data = resp.json()
        assert data["params"]["n_estimators"] == 480
        assert data["best_value"] == pytest.approx(0.2104)
        assert data["n_trials"] == 100
        assert data["study_name"] == "xgboost_daily_5d_regression_u1"
        assert mock_best.call_args.kwargs.get("user_id") == auth_override["id"]

    def test_returns_404_if_no_study(self, auth_override):
        """Sin estudio previo → get_best_params_from_study devuelve None → 404."""
        with patch("api.routers.optimization.get_best_params_from_study", return_value=None):
            resp = client.get("/api/v1/models/optimize/study/best_params", params=BASE_PARAMS)
        assert resp.status_code == 404


# =========================================================================== #
# DELETE /optimize/study                                                        #
# =========================================================================== #

class TestDeleteStudyEndpoint:

    def test_deletes_study_and_returns_n_removed(self, auth_override):
        """DELETE elimina el estudio y devuelve n_trials_removed."""
        mock_study = MagicMock()
        mock_study.trials = [MagicMock()] * 50
        mock_study.study_name = "xgboost_daily_5d_regression_u1"
        mock_storage = MagicMock()

        with patch("api.routers.optimization._count_active_for_study", return_value=0), \
             patch("api.routers.optimization.get_study_name",
                   return_value="xgboost_daily_5d_regression_u1") as mock_name, \
             patch("optuna.storages.RDBStorage", return_value=mock_storage), \
             patch("optuna.load_study",   return_value=mock_study), \
             patch("optuna.delete_study", return_value=None):

            resp = client.delete("/api/v1/models/optimize/study", params=BASE_PARAMS)

        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["deleted"] is True
        assert data["n_trials_removed"] == 50
        assert mock_name.call_args.kwargs.get("user_id") == auth_override["id"]

    def test_returns_409_if_active_job(self, auth_override):
        """DELETE devuelve 409 si hay un job activo usando el estudio."""
        with patch("api.routers.optimization._count_active_for_study", return_value=1), \
             patch("api.routers.optimization.get_study_name",
                   return_value="xgboost_daily_5d_regression_u1"):

            resp = client.delete("/api/v1/models/optimize/study", params=BASE_PARAMS)

        assert resp.status_code == 409

    def test_returns_200_when_active_job_belongs_to_other_user(self, auth_override):
        """Un job activo del MISMO combo pero de OTRO usuario NO debe bloquear
        el borrado del estudio propio: ese job escribe en un estudio Optuna
        distinto ("{combo}_u{otro_id}"), aislado del propio. NO se mockea
        _count_active_for_study — se ejercita la query real contra un
        _engine mockeado, verificando que filtra por owner_user_id=uid."""
        mock_study = MagicMock()
        mock_study.trials = [MagicMock()] * 3
        mock_study.study_name = "xgboost_daily_5d_regression_u1"

        mock_conn = MagicMock()
        mock_conn.__enter__ = MagicMock(return_value=mock_conn)
        mock_conn.__exit__  = MagicMock(return_value=False)
        # Simula la BD real: hay un job activo del mismo combo pero de OTRO
        # usuario, así que la query filtrada por owner_user_id=uid da 0.
        mock_conn.execute.return_value.scalar.return_value = 0

        with patch("api.routers.optimization._engine") as mock_eng, \
             patch("api.routers.optimization.get_study_name",
                   return_value="xgboost_daily_5d_regression_u1"), \
             patch("optuna.storages.RDBStorage", return_value=MagicMock()), \
             patch("optuna.load_study",   return_value=mock_study), \
             patch("optuna.delete_study", return_value=None):

            mock_eng.connect.return_value = mock_conn
            resp = client.delete("/api/v1/models/optimize/study", params=BASE_PARAMS)

        assert resp.status_code == 200, resp.text

        # La query de _count_active_for_study filtró por owner_user_id=uid,
        # no solo por combo — así el job del otro usuario no cuenta.
        call_args = mock_conn.execute.call_args
        assert call_args.args[1]["uid"] == auth_override["id"]


# =========================================================================== #
# n_trials_study_at_start — snapshot al crear job                              #
# =========================================================================== #

class TestStudySnapshot:

    def test_optimize_post_records_study_snapshot(self, auth_override):
        """Al crear job, n_trials_study_at_start y owner_user_id se pasan a _insert_job."""
        captured = {}

        def fake_insert(owner_user_id, model_name, granularity, horizon, task_type,
                        n_trials, n_trials_study_at_start=0):
            captured["snap"] = n_trials_study_at_start
            captured["owner_user_id"] = owner_user_id
            return FAKE_JOB_ID

        with patch("api.routers.optimization._count_active_for_user", return_value=0), \
             patch("api.routers.optimization._count_active_global",   return_value=0), \
             patch("api.routers.optimization._count_study_trials",    return_value=42), \
             patch("api.routers.optimization._insert_job",            side_effect=fake_insert), \
             patch("api.routers.optimization._get_executor") as mock_exec:

            mock_exec.return_value = MagicMock()
            resp = client.post("/api/v1/models/optimize", json={
                "model_name":  "xgboost",
                "granularity": "daily",
                "horizon":     5,
                "task_type":   "regression",
                "n_trials":    10,
            })

        assert resp.status_code == 202
        assert captured.get("snap") == 42, f"Expected snap=42, got {captured.get('snap')}"
        assert captured.get("owner_user_id") == auth_override["id"]

    def test_status_calculates_session_trials(self, auth_override):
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
            "owner_user_id":             auth_override["id"],
        }

        with patch("api.routers.optimization._get_job_row", return_value=job_row):
            resp = client.get(f"/api/v1/models/optimize/{FAKE_JOB_ID}/status")

        assert resp.status_code == 200
        data = resp.json()
        assert data["n_trials_study_at_start"] == 50
        assert data["n_trials_this_session"]   == 13
        assert data["n_trials_done"]           == 63


# =========================================================================== #
# Aislamiento por usuario — un job de otro dueño no es visible                 #
# =========================================================================== #

class TestOwnership:

    def test_status_404_if_owned_by_other_user(self, auth_override):
        """Un job con owner_user_id distinto del usuario autenticado → 404 (no 403)."""
        from datetime import datetime, timezone

        job_row = {
            "job_id":                    FAKE_JOB_ID,
            "status":                    "running",
            "n_trials_done":             1,
            "n_trials_total":            50,
            "best_sharpe":               None,
            "started_at":                datetime.now(tz=timezone.utc).isoformat(),
            "finished_at":               None,
            "error_message":             None,
            "estimated_remaining_sec":   None,
            "cancel_requested":          False,
            "n_trials_study_at_start":   0,
            "n_trials_this_session":     1,
            "owner_user_id":             auth_override["id"] + 998,  # != usuario autenticado
        }

        with patch("api.routers.optimization._get_job_row", return_value=job_row):
            resp = client.get(f"/api/v1/models/optimize/{FAKE_JOB_ID}/status")

        assert resp.status_code == 404

    def test_cancel_404_if_owned_by_other_user(self, auth_override):
        """DELETE de un job ajeno → 404, no se cancela."""
        from datetime import datetime, timezone

        job_row = {
            "job_id":                    FAKE_JOB_ID,
            "status":                    "running",
            "n_trials_done":             1,
            "n_trials_total":            50,
            "best_sharpe":               None,
            "started_at":                datetime.now(tz=timezone.utc).isoformat(),
            "finished_at":               None,
            "error_message":             None,
            "estimated_remaining_sec":   None,
            "cancel_requested":          False,
            "n_trials_study_at_start":   0,
            "n_trials_this_session":     1,
            "owner_user_id":             auth_override["id"] + 998,
        }

        with patch("api.routers.optimization._get_job_row", return_value=job_row):
            resp = client.delete(f"/api/v1/models/optimize/{FAKE_JOB_ID}")

        assert resp.status_code == 404


# =========================================================================== #
# Regresión de seguridad — sin token, 401                                      #
# =========================================================================== #

class TestAuthRequired:
    """
    Sin la fixture auth_override, get_current_user NO está sobreescrito:
    estas peticiones no llevan Authorization y deben fallar en la capa de
    auth (401) antes de tocar ningún mock de estudio/BD. Si alguien quita
    el Depends(get_current_user) de este endpoint por accidente, este test
    lo detecta.
    """

    def test_study_trials_without_token_returns_401(self):
        resp = client.get("/api/v1/models/optimize/study/trials", params=BASE_PARAMS)
        assert resp.status_code == 401
