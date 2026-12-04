"""
tests/test_optimization_endpoints.py
=======================================
Tests del router api/routers/optimization.py.

/optimize es por-usuario: todos los endpoints exigen autenticación
(get_current_user) y el rate limit "por sesión" pasó a ser "por usuario"
(owner_user_id, no session_id — ver Fase 3 "/optimize por-usuario"). Cada
test que necesita estar autenticado pide la fixture `auth_override` de
conftest.py, que hace setup/teardown por test (no hay override global).

Todos los tests usan mocks de BD para evitar dependencias externas.
No se ejecuta Optuna real — los threads del executor no se lanzan.

Cubre:
  - POST /optimize crea job y devuelve 202 con job_id.
  - POST /optimize con rate limit por usuario activo → segundo devuelve 429.
  - POST /optimize con 2 jobs globales activos → tercer request devuelve 429.
  - GET /optimize/{job_id}/status devuelve progreso (si el job es del usuario).
  - DELETE /optimize/{job_id} marca cancel_requested (si el job es del usuario).
  - GET /optimize/history devuelve lista de jobs del usuario autenticado.
  - POST /optimize con modelo no soportado devuelve 422.
  - Regresión de seguridad: sin token, 401 antes de tocar nada más.

Ejecutar:
  pytest data_pipeline/tests/test_optimization_endpoints.py -v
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

# job_id fijo para tests de status/cancel
FAKE_JOB_ID = str(uuid.uuid4())

OPTIMIZE_PAYLOAD = {
    "model_name":  "xgboost",
    "granularity": "daily",
    "horizon":     5,
    "task_type":   "regression",
    "n_trials":    10,
}


# Fila de job simulada para _get_job_row. owner_user_id debe coincidir con
# el id de auth_override (ver conftest.py) para que el check de propiedad
# del endpoint no devuelva 404 — de ahí el parámetro con ese default.
def _pending_job_row(job_id: str = FAKE_JOB_ID, owner_user_id: int = 1) -> dict:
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
        "owner_user_id":           owner_user_id,
    }

def _running_job_row(n_done: int = 23, owner_user_id: int = 1) -> dict:
    row = _pending_job_row(owner_user_id=owner_user_id)
    row["status"]                  = "running"
    row["n_trials_done"]           = n_done
    row["best_sharpe"]             = 0.412
    row["estimated_remaining_sec"] = 1240
    return row


# =========================================================================== #
# POST /api/v1/models/optimize                                                  #
# =========================================================================== #

class TestLaunchOptimization:

    def test_creates_job_and_returns_202(self, auth_override):
        """POST con parámetros válidos crea job y devuelve 202 + job_id."""
        with patch("api.routers.optimization._count_active_for_user", return_value=0), \
             patch("api.routers.optimization._count_active_global",   return_value=0), \
             patch("api.routers.optimization._count_study_trials",    return_value=0), \
             patch("api.routers.optimization._insert_job",            return_value=FAKE_JOB_ID), \
             patch("api.routers.optimization._get_executor") as mock_exec:

            mock_executor = MagicMock()
            mock_exec.return_value = mock_executor

            resp = client.post("/api/v1/models/optimize", json=OPTIMIZE_PAYLOAD)

        assert resp.status_code == 202, resp.text
        data = resp.json()
        assert "job_id" in data
        assert data["status"] == "pending"
        mock_executor.submit.assert_called_once()
        # user_id del usuario autenticado se hila hasta el thread de Optuna
        assert mock_executor.submit.call_args.kwargs.get("user_id") == auth_override["id"]

    def test_rate_limit_per_user_returns_429(self, auth_override):
        """Un job activo del usuario autenticado → segundo POST devuelve 429."""
        with patch("api.routers.optimization._count_active_for_user", return_value=1), \
             patch("api.routers.optimization._count_active_global",   return_value=1):

            resp = client.post("/api/v1/models/optimize", json=OPTIMIZE_PAYLOAD)

        assert resp.status_code == 429
        assert "Retry-After" in resp.headers
        body = resp.json()
        assert body["detail"]["error"] == "rate_limit_exceeded"
        assert body["detail"]["reason"] == "max_per_user"

    def test_rate_limit_global_returns_429(self, auth_override):
        """Con 2 jobs activos globales, un tercer POST devuelve 429."""
        with patch("api.routers.optimization._count_active_for_user", return_value=0), \
             patch("api.routers.optimization._count_active_global",   return_value=2):

            resp = client.post("/api/v1/models/optimize", json={
                **OPTIMIZE_PAYLOAD, "model_name": "random_forest", "horizon": 1,
            })

        assert resp.status_code == 429
        body = resp.json()
        assert body["detail"]["reason"] == "max_global"

    def test_unsupported_model_returns_422(self, auth_override):
        """LSTM no es optimizable via Optuna → 422."""
        resp = client.post("/api/v1/models/optimize", json={
            **OPTIMIZE_PAYLOAD, "model_name": "lstm",
        })
        assert resp.status_code == 422

    def test_n_trials_capped_at_max(self, auth_override):
        """n_trials > MAX_N_TRIALS se recorta silenciosamente."""
        captured = {}

        def fake_insert(owner_user_id, model_name, granularity, horizon, task_type,
                        n_trials, n_trials_study_at_start=0):
            captured["n_trials"] = n_trials
            return FAKE_JOB_ID

        with patch("api.routers.optimization._count_active_for_user", return_value=0), \
             patch("api.routers.optimization._count_active_global",   return_value=0), \
             patch("api.routers.optimization._count_study_trials",    return_value=0), \
             patch("api.routers.optimization._insert_job",            side_effect=fake_insert), \
             patch("api.routers.optimization._get_executor") as mock_exec:

            mock_exec.return_value = MagicMock()
            resp = client.post("/api/v1/models/optimize", json={
                **OPTIMIZE_PAYLOAD, "n_trials": 9999,  # muy por encima del máximo
            })

        assert resp.status_code == 202
        from api.routers.optimization import MAX_N_TRIALS
        assert captured["n_trials"] <= MAX_N_TRIALS


# =========================================================================== #
# GET /api/v1/models/optimize/{job_id}/status                                   #
# =========================================================================== #

class TestOptimizeStatus:

    def test_returns_progress_for_running_job(self, auth_override):
        """Simular un job propio en running con n_trials_done=23 → endpoint devuelve esa info."""
        row = _running_job_row(23, owner_user_id=auth_override["id"])
        with patch("api.routers.optimization._get_job_row", return_value=row):
            resp = client.get(f"/api/v1/models/optimize/{FAKE_JOB_ID}/status")

        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "running"
        assert data["n_trials_done"] == 23
        assert data["best_sharpe"] == pytest.approx(0.412)
        assert data["estimated_remaining_sec"] == 1240

    def test_returns_404_for_unknown_job(self, auth_override):
        """job_id desconocido → 404."""
        with patch("api.routers.optimization._get_job_row", return_value=None):
            resp = client.get(f"/api/v1/models/optimize/{FAKE_JOB_ID}/status")
        assert resp.status_code == 404

    def test_returns_404_for_job_owned_by_other_user(self, auth_override):
        """job existente pero de otro owner_user_id → 404 (no 403, no revela existencia)."""
        row = _running_job_row(owner_user_id=auth_override["id"] + 998)
        with patch("api.routers.optimization._get_job_row", return_value=row):
            resp = client.get(f"/api/v1/models/optimize/{FAKE_JOB_ID}/status")
        assert resp.status_code == 404

    def test_elapsed_sec_is_present(self, auth_override):
        """elapsed_sec debe estar presente y ser >= 0."""
        row = _running_job_row(owner_user_id=auth_override["id"])
        with patch("api.routers.optimization._get_job_row", return_value=row):
            resp = client.get(f"/api/v1/models/optimize/{FAKE_JOB_ID}/status")
        assert resp.status_code == 200
        data = resp.json()
        assert "elapsed_sec" in data
        assert data["elapsed_sec"] >= 0


# =========================================================================== #
# DELETE /api/v1/models/optimize/{job_id}                                       #
# =========================================================================== #

class TestCancelOptimization:

    def test_cancel_running_job_marks_cancel_requested(self, auth_override):
        """DELETE sobre job propio running → devuelve 200 y llama a _update_job con cancel_requested=True."""
        row = _running_job_row(owner_user_id=auth_override["id"])
        with patch("api.routers.optimization._get_job_row", return_value=row), \
             patch("api.routers.optimization._update_job") as mock_update:

            resp = client.delete(f"/api/v1/models/optimize/{FAKE_JOB_ID}")

        assert resp.status_code == 200
        mock_update.assert_called_once_with(FAKE_JOB_ID, cancel_requested=True)

    def test_cancel_pending_job_is_allowed(self, auth_override):
        """DELETE sobre job propio pending también es válido."""
        row = _pending_job_row(owner_user_id=auth_override["id"])
        with patch("api.routers.optimization._get_job_row", return_value=row), \
             patch("api.routers.optimization._update_job"):

            resp = client.delete(f"/api/v1/models/optimize/{FAKE_JOB_ID}")
        assert resp.status_code == 200

    def test_cancel_done_job_returns_409(self, auth_override):
        """DELETE sobre job propio ya terminado → 409 (estado terminal)."""
        done_row = _pending_job_row(owner_user_id=auth_override["id"])
        done_row["status"] = "done"
        with patch("api.routers.optimization._get_job_row", return_value=done_row):
            resp = client.delete(f"/api/v1/models/optimize/{FAKE_JOB_ID}")
        assert resp.status_code == 409

    def test_cancel_unknown_job_returns_404(self, auth_override):
        with patch("api.routers.optimization._get_job_row", return_value=None):
            resp = client.delete(f"/api/v1/models/optimize/{FAKE_JOB_ID}")
        assert resp.status_code == 404

    def test_cancel_job_owned_by_other_user_returns_404(self, auth_override):
        """DELETE de un job de otro usuario → 404, no se cancela ni se revela su estado."""
        row = _running_job_row(owner_user_id=auth_override["id"] + 998)
        with patch("api.routers.optimization._get_job_row", return_value=row), \
             patch("api.routers.optimization._update_job") as mock_update:

            resp = client.delete(f"/api/v1/models/optimize/{FAKE_JOB_ID}")

        assert resp.status_code == 404
        mock_update.assert_not_called()


# =========================================================================== #
# GET /api/v1/models/optimize/history                                           #
# =========================================================================== #

class TestOptimizeHistory:

    def test_history_returns_list(self, auth_override):
        """GET /history devuelve lista (puede estar vacía), filtrando por el usuario autenticado."""
        with patch("api.routers.optimization._engine") as mock_eng:
            mock_conn = MagicMock()
            mock_conn.__enter__ = MagicMock(return_value=mock_conn)
            mock_conn.__exit__  = MagicMock(return_value=False)
            mock_conn.execute.return_value.fetchall.return_value = []
            mock_eng.connect.return_value = mock_conn

            resp = client.get("/api/v1/models/optimize/history")

            # El filtro es owner_user_id = usuario autenticado, no session_id
            call_args = mock_conn.execute.call_args
            assert call_args.args[1]["uid"] == auth_override["id"]

        assert resp.status_code == 200
        assert isinstance(resp.json(), list)


# =========================================================================== #
# Regresión de seguridad — sin token, 401                                      #
# =========================================================================== #

class TestAuthRequired:
    """
    Sin la fixture auth_override, get_current_user NO está sobreescrito.
    Estas peticiones no llevan Authorization y deben fallar en la capa de
    auth (401) antes de llegar a la lógica del endpoint. Si alguien quita
    el Depends(get_current_user) de POST /optimize por accidente, este
    test lo detecta.
    """

    def test_launch_optimization_without_token_returns_401(self):
        resp = client.post("/api/v1/models/optimize", json=OPTIMIZE_PAYLOAD)
        assert resp.status_code == 401

    def test_status_without_token_returns_401(self):
        resp = client.get(f"/api/v1/models/optimize/{FAKE_JOB_ID}/status")
        assert resp.status_code == 401

    def test_history_without_token_returns_401(self):
        resp = client.get("/api/v1/models/optimize/history")
        assert resp.status_code == 401


# =========================================================================== #
# Regression guard — :param::TYPE bug must never come back                     #
# =========================================================================== #

# =========================================================================== #
# Regresión de seguridad — job_id inválido no debe filtrar el esquema SQL      #
# =========================================================================== #

# Cadenas que nunca deben aparecer en el cuerpo de una respuesta de error:
# indicarían que el mensaje de excepción de SQLAlchemy/psycopg2 (con la
# query, los parámetros y el nombre de la tabla) se ha filtrado al cliente.
_SQL_LEAK_MARKERS = ["SQL", "SELECT", "psycopg2", "parameters", "optuna_jobs", "sqlalche"]

INVALID_JOB_ID = "no-es-un-uuid"


class TestJobIdValidation:

    def test_status_with_malformed_job_id_returns_404(self, auth_override):
        """job_id que no es un UUID válido → 404, igual que uno inexistente."""
        resp = client.get(f"/api/v1/models/optimize/{INVALID_JOB_ID}/status")
        assert resp.status_code == 404

    def test_cancel_with_malformed_job_id_returns_404(self, auth_override):
        """DELETE con job_id que no es un UUID válido → 404, igual que uno inexistente."""
        resp = client.delete(f"/api/v1/models/optimize/{INVALID_JOB_ID}")
        assert resp.status_code == 404

    def test_status_and_cancel_responses_never_leak_sql_schema(self, auth_override):
        """
        El cuerpo completo de ambas respuestas no debe contener ninguna cadena
        que revele el esquema SQL subyacente (tabla, columnas, dialecto).
        """
        responses = [
            client.get(f"/api/v1/models/optimize/{INVALID_JOB_ID}/status"),
            client.delete(f"/api/v1/models/optimize/{INVALID_JOB_ID}"),
        ]
        for resp in responses:
            body = resp.text
            for marker in _SQL_LEAK_MARKERS:
                assert marker not in body, (
                    f"La cadena '{marker}' apareció en la respuesta {resp.status_code}: {body}"
                )

    def test_status_db_failure_does_not_leak_exception_message(self, auth_override):
        """
        Si _get_job_row lanza una excepción con un mensaje reconocible
        (p.ej. el texto de un DataError de psycopg2), el 503 resultante no
        debe reproducir ese mensaje en el detail.
        """
        secret_msg = "psycopg2.errors.InvalidTextRepresentation: invalid input syntax for type uuid"
        with patch("api.routers.optimization._get_job_row", side_effect=RuntimeError(secret_msg)):
            resp = client.get(f"/api/v1/models/optimize/{FAKE_JOB_ID}/status")

        assert resp.status_code == 503
        assert secret_msg not in resp.text

    def test_cancel_db_failure_does_not_leak_exception_message(self, auth_override):
        """Igual que el anterior, para DELETE /optimize/{job_id}."""
        secret_msg = "psycopg2.errors.InvalidTextRepresentation: invalid input syntax for type uuid"
        with patch("api.routers.optimization._get_job_row", side_effect=RuntimeError(secret_msg)):
            resp = client.delete(f"/api/v1/models/optimize/{FAKE_JOB_ID}")

        assert resp.status_code == 503
        assert secret_msg not in resp.text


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
