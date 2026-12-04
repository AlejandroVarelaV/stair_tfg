"""
tests/test_email_verification.py
====================================
Tests del flujo de verificación de email por código de 6 dígitos
(POST /verify-email/request y POST /verify-email/confirm) y del gate de
cómputo (get_verified_user) sobre POST /optimize y POST /retrain.

Todo mockeado a nivel de api.routers.<modulo>.<funcion> (mismo patrón que
test_password_reset.py y test_optimization_endpoints.py) — ningún test
toca BD real ni envía email de verdad, salvo TestEnqueueUnverifiedUser, que
usa una transacción real revertida en el teardown (mismo patrón que
test_shap.py::TestLatestRunSelection::db_txn).

Ejecutar:
  pytest data_pipeline/tests/test_email_verification.py -v
"""

from __future__ import annotations

import os
import sys
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.main import app

client = TestClient(app, raise_server_exceptions=True)

_VERIFY_ERROR_DETAIL = "Código inválido o expirado."

OPTIMIZE_PAYLOAD = {
    "model_name":  "xgboost",
    "granularity": "daily",
    "horizon":     5,
    "task_type":   "regression",
    "n_trials":    10,
}

RETRAIN_PAYLOAD = {
    "model_name":  "ridge",
    "ticker":      "SPY",
    "granularity": "daily",
    "horizon":     1,
}

UNVERIFIED_USER = {
    "id": 2,
    "email": "unverified@example.com",
    "password_hash": "x",
    "is_active": True,
    "is_verified": False,
    "created_at": None,
}


@pytest.fixture
def unverified_auth_override():
    """Mismo mecanismo que la fixture `auth_override` de conftest.py, pero
    con is_verified=False — para probar el gate get_verified_user sin tocar
    el FAKE_USER compartido (que otros tests asumen verificado)."""
    from api.auth.dependencies import get_current_user

    app.dependency_overrides[get_current_user] = lambda: UNVERIFIED_USER
    try:
        yield UNVERIFIED_USER
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def _user(**overrides) -> dict:
    user = {
        "id":            1,
        "email":         "test@example.com",
        "password_hash": "hashed",
        "is_active":     True,
        "is_verified":   False,
        "created_at":    None,
    }
    user.update(overrides)
    return user


def _code_row(**overrides) -> dict:
    row = {
        "id":             1,
        "user_id":        1,
        "code_hash":      "hashed-code",
        "issued_at":      datetime.now(tz=timezone.utc),
        "expires_at":     datetime.now(tz=timezone.utc) + timedelta(minutes=30),
        "used_at":        None,
        "invalidated_at": None,
        "attempts":       0,
    }
    row.update(overrides)
    return row


def _fake_verification_engine():
    """Engine-like wrapper cuyo .begin() devuelve un conn de mentira, para
    probar que POST /verify-email/confirm abre una transacción sin tocar
    Postgres real (mismo patrón que _fake_engine en test_shap.py)."""
    fake = MagicMock()
    conn = MagicMock()
    ctx = MagicMock()
    ctx.__enter__ = MagicMock(return_value=conn)
    ctx.__exit__ = MagicMock(return_value=False)
    fake.begin.return_value = ctx
    return fake, conn


# =========================================================================== #
# La vía de sesión heredada ya no existe (paso 4 del cierre de enumeración      #
# de /register): sin `email` en el cuerpo, el cuerpo entero es inválido        #
# -- 422 de validación, nunca 401 ni 200.                                      #
# =========================================================================== #

class TestVerifyEmailLegacySessionPathRemoved:

    def test_request_without_email_returns_422(self):
        resp = client.post("/api/v1/auth/verify-email/request", json={})
        assert resp.status_code == 422

    def test_request_with_no_body_at_all_returns_422(self):
        resp = client.post("/api/v1/auth/verify-email/request")
        assert resp.status_code == 422

    def test_confirm_without_email_returns_422(self):
        resp = client.post("/api/v1/auth/verify-email/confirm", json={"code": "123456"})
        assert resp.status_code == 422


# =========================================================================== #
# POST /api/v1/auth/verify-email/request — vía pública (email en el cuerpo)     #
# =========================================================================== #
#
# A diferencia de TestVerifyEmailRequestEndpoint (arriba, vía de sesión
# heredada), estos tests no usan auth_override ni envían Bearer: la vía
# pública se activa solo con `email` en el cuerpo e ignora la sesión por
# completo (paso 2 del cierre de enumeración de /register).

class TestVerifyEmailRequestPublicPath:

    def test_unknown_email_returns_neutral_response_without_sending_email(self):
        with patch("api.routers.auth.verify_captcha", return_value=True), \
             patch("api.routers.auth.get_user_by_email", return_value=None), \
             patch("api.routers.auth.send_email") as mock_send:
            resp = client.post(
                "/api/v1/auth/verify-email/request",
                json={"email": "nobody@example.com", "captcha_token": "tok"},
            )

        assert resp.status_code == 202
        mock_send.assert_not_called()

    def test_existing_unverified_email_returns_neutral_response_and_queues_email(self):
        with patch("api.routers.auth.verify_captcha", return_value=True), \
             patch("api.routers.auth.get_user_by_email", return_value=_user(is_verified=False)), \
             patch("api.routers.auth.verification_count_issued_last_hour", return_value=0), \
             patch("api.routers.auth.create_verification_code", return_value=("123456", _code_row())), \
             patch("api.routers.auth.send_email") as mock_send:
            resp = client.post(
                "/api/v1/auth/verify-email/request",
                json={"email": "test@example.com", "captcha_token": "tok"},
            )

        assert resp.status_code == 202
        mock_send.assert_called_once()

    def test_unknown_and_existing_email_responses_are_byte_identical(self):
        """El test que define la tarea: 'email inexistente' y 'email
        existente sin verificar' deben ser indistinguibles desde fuera,
        mismo status y mismo cuerpo byte a byte."""
        with patch("api.routers.auth.verify_captcha", return_value=True), \
             patch("api.routers.auth.get_user_by_email", return_value=None), \
             patch("api.routers.auth.send_email"):
            resp_unknown = client.post(
                "/api/v1/auth/verify-email/request",
                json={"email": "nobody@example.com", "captcha_token": "tok"},
            )

        with patch("api.routers.auth.verify_captcha", return_value=True), \
             patch("api.routers.auth.get_user_by_email", return_value=_user(is_verified=False)), \
             patch("api.routers.auth.verification_count_issued_last_hour", return_value=0), \
             patch("api.routers.auth.create_verification_code", return_value=("123456", _code_row())), \
             patch("api.routers.auth.send_email"):
            resp_known = client.post(
                "/api/v1/auth/verify-email/request",
                json={"email": "test@example.com", "captcha_token": "tok"},
            )

        assert resp_unknown.status_code == 202
        assert resp_known.status_code == 202
        assert resp_unknown.content == resp_known.content

    def test_already_verified_email_returns_neutral_response_without_sending_email(self):
        with patch("api.routers.auth.verify_captcha", return_value=True), \
             patch("api.routers.auth.get_user_by_email", return_value=_user(is_verified=True)), \
             patch("api.routers.auth.create_verification_code") as mock_create, \
             patch("api.routers.auth.send_email") as mock_send:
            resp = client.post(
                "/api/v1/auth/verify-email/request",
                json={"email": "test@example.com", "captcha_token": "tok"},
            )

        assert resp.status_code == 202
        mock_create.assert_not_called()
        mock_send.assert_not_called()

    def test_hourly_limit_exceeded_returns_neutral_response_without_429_or_retry_after(self):
        with patch("api.routers.auth.verify_captcha", return_value=True), \
             patch("api.routers.auth.get_user_by_email", return_value=_user(is_verified=False)), \
             patch("api.routers.auth.verification_count_issued_last_hour", return_value=3), \
             patch("api.routers.auth.create_verification_code") as mock_create, \
             patch("api.routers.auth.send_email") as mock_send:
            resp = client.post(
                "/api/v1/auth/verify-email/request",
                json={"email": "test@example.com", "captcha_token": "tok"},
            )

        assert resp.status_code == 202
        assert "Retry-After" not in resp.headers
        mock_create.assert_not_called()
        mock_send.assert_not_called()

    def test_invalid_captcha_returns_400(self):
        with patch("api.routers.auth.verify_captcha", return_value=False), \
             patch("api.routers.auth.get_user_by_email") as mock_get_user:
            resp = client.post(
                "/api/v1/auth/verify-email/request",
                json={"email": "test@example.com", "captcha_token": "bad"},
            )

        assert resp.status_code == 400
        mock_get_user.assert_not_called()


# =========================================================================== #
# La vía pública ignora un Bearer que ya no sirve (caducado o corrupto)         #
# =========================================================================== #
#
# El access token dura JWT_EXPIRE_MINUTES (15) y el código de verificación
# EMAIL_VERIFICATION_TTL_MINUTES (30) -- un usuario con el token ya caducado
# en el navegador seguirá enviándolo en el Bearer al pedir un código nuevo.
# Desde el paso 4 el endpoint ya no declara ninguna dependencia sobre el
# Bearer (se eliminó get_current_user_optional junto con la vía de sesión
# heredada), así que un Authorization roto o caducado simplemente no se lee
# -- estos tests fijan ese contrato para que no vuelva a colarse una
# dependencia que sí lo interprete.

class TestVerifyEmailRequestPublicPathIgnoresBrokenBearer:

    def test_expired_bearer_with_email_returns_neutral_response_not_401(self):
        import jwt as pyjwt

        from api.auth.security import JWT_ALGORITHM, JWT_SECRET_KEY

        now = datetime.now(timezone.utc)
        expired_token = pyjwt.encode(
            {"sub": "1", "iat": now - timedelta(minutes=20), "exp": now - timedelta(minutes=5)},
            JWT_SECRET_KEY,
            algorithm=JWT_ALGORITHM,
        )

        with patch("api.routers.auth.verify_captcha", return_value=True), \
             patch("api.routers.auth.get_user_by_email", return_value=None), \
             patch("api.routers.auth.send_email") as mock_send:
            resp = client.post(
                "/api/v1/auth/verify-email/request",
                json={"email": "nobody@example.com", "captcha_token": "tok"},
                headers={"Authorization": f"Bearer {expired_token}"},
            )

        assert resp.status_code == 202
        mock_send.assert_not_called()

    def test_bad_signature_bearer_with_email_returns_neutral_response_not_401(self):
        import jwt as pyjwt

        from api.auth.security import JWT_ALGORITHM

        now = datetime.now(timezone.utc)
        bad_signature_token = pyjwt.encode(
            {"sub": "1", "iat": now, "exp": now + timedelta(minutes=15)},
            "definitely-not-the-real-jwt-secret-key",
            algorithm=JWT_ALGORITHM,
        )

        with patch("api.routers.auth.verify_captcha", return_value=True), \
             patch("api.routers.auth.get_user_by_email", return_value=None), \
             patch("api.routers.auth.send_email") as mock_send:
            resp = client.post(
                "/api/v1/auth/verify-email/request",
                json={"email": "nobody@example.com", "captcha_token": "tok"},
                headers={"Authorization": f"Bearer {bad_signature_token}"},
            )

        assert resp.status_code == 202
        mock_send.assert_not_called()


# =========================================================================== #
# POST /api/v1/auth/verify-email/confirm — vía pública (email en el cuerpo)     #
# =========================================================================== #

class TestVerifyEmailConfirmPublicPath:

    def test_unknown_email_returns_generic_400_indistinguishable_from_wrong_code(self):
        with patch("api.routers.auth.get_user_by_email", return_value=None), \
             patch("api.routers.auth.get_active_verification_by_user") as mock_active:
            resp = client.post(
                "/api/v1/auth/verify-email/confirm",
                json={"email": "nobody@example.com", "code": "123456"},
            )

        assert resp.status_code == 400
        assert resp.json()["detail"] == _VERIFY_ERROR_DETAIL
        mock_active.assert_not_called()

    def test_correct_email_and_code_marks_user_verified(self):
        user = _user(id=7, is_verified=False)
        row = _code_row(user_id=7)
        fake_engine, fake_conn = _fake_verification_engine()
        with patch("api.routers.auth.get_user_by_email", return_value=user), \
             patch("api.routers.auth._verification_engine", fake_engine), \
             patch("api.routers.auth.get_active_verification_by_user", return_value=row), \
             patch("api.routers.auth.verify_verification_code", return_value=True), \
             patch("api.routers.auth.mark_verification_code_used") as mock_mark_used, \
             patch("api.routers.auth.set_verified") as mock_set_verified, \
             patch("api.routers.auth.revoke_all_for_user") as mock_revoke_all:
            resp = client.post(
                "/api/v1/auth/verify-email/confirm",
                json={"email": "test@example.com", "code": "123456"},
            )

        assert resp.status_code == 204, resp.text
        mock_mark_used.assert_called_once_with(row["id"], conn=fake_conn)
        mock_set_verified.assert_called_once_with(7, conn=fake_conn)
        mock_revoke_all.assert_called_once_with(7)

    def test_wrong_code_does_not_revoke_sessions(self):
        """revoke_all_for_user solo debe llamarse en el camino feliz -- un
        código equivocado no debe tumbar ninguna sesión."""
        user = _user(id=7, is_verified=False)
        row = _code_row(user_id=7, attempts=1)
        with patch("api.routers.auth.get_user_by_email", return_value=user), \
             patch("api.routers.auth.get_active_verification_by_user", return_value=row), \
             patch("api.routers.auth.verify_verification_code", return_value=False), \
             patch("api.routers.auth.increment_verification_attempts", return_value=2), \
             patch("api.routers.auth.revoke_all_for_user") as mock_revoke_all:
            resp = client.post(
                "/api/v1/auth/verify-email/confirm",
                json={"email": "test@example.com", "code": "000000"},
            )

        assert resp.status_code == 400
        mock_revoke_all.assert_not_called()


# =========================================================================== #
# Separación de dominio: un código no sirve en el otro flujo                    #
# =========================================================================== #

class TestCodeDomainSeparation:
    """Un código de verificación de email NO debe validar contra un hash de
    reset de contraseña del mismo usuario, y viceversa -- ver el docstring
    de hash_verification_code (api/auth/security.py) sobre por qué existe
    el prefijo "email_verification:"."""

    def test_verification_hash_does_not_validate_as_reset_code(self):
        from api.auth.security import hash_verification_code, verify_reset_code

        code = "123456"
        verification_hash = hash_verification_code(code)
        assert verify_reset_code(code, verification_hash) is False

    def test_reset_hash_does_not_validate_as_verification_code(self):
        from api.auth.security import hash_reset_code, verify_verification_code

        code = "123456"
        reset_hash = hash_reset_code(code)
        assert verify_verification_code(code, reset_hash) is False

    def test_each_hash_validates_against_itself(self):
        from api.auth.security import (
            hash_reset_code,
            hash_verification_code,
            verify_reset_code,
            verify_verification_code,
        )

        code = "654321"
        assert verify_reset_code(code, hash_reset_code(code)) is True
        assert verify_verification_code(code, hash_verification_code(code)) is True


# =========================================================================== #
# Contenido del email                                                           #
# =========================================================================== #

class TestVerificationEmailTemplate:

    def test_email_body_and_subject_contain_no_url(self):
        from api.email.templates import email_verification_email

        subject, text = email_verification_email("123456", 30)

        assert "http" not in text.lower()
        assert "http" not in subject.lower()
        assert "123456" in text


# =========================================================================== #
# Gate: POST /optimize y POST /retrain exigen email verificado                  #
# =========================================================================== #

class TestOptimizeVerificationGate:

    def test_unverified_user_returns_403_email_not_verified(self, unverified_auth_override):
        resp = client.post("/api/v1/models/optimize", json=OPTIMIZE_PAYLOAD)

        assert resp.status_code == 403
        assert resp.json()["detail"]["error"] == "email_not_verified"

    def test_verified_user_does_not_403_for_this_reason(self, auth_override):
        with patch("api.routers.optimization._count_active_for_user", return_value=0), \
             patch("api.routers.optimization._count_active_global",   return_value=0), \
             patch("api.routers.optimization._count_study_trials",    return_value=0), \
             patch("api.routers.optimization._insert_job",            return_value="fake-job-id"), \
             patch("api.routers.optimization._get_executor") as mock_exec:
            mock_exec.return_value = MagicMock()
            resp = client.post("/api/v1/models/optimize", json=OPTIMIZE_PAYLOAD)

        assert resp.status_code != 403
        assert resp.status_code == 202, resp.text

    def test_status_endpoint_works_for_unverified_user(self, unverified_auth_override):
        """GET status no exige verificación: el usuario conserva el control
        de un job ya lanzado pase lo que pase con su verificación."""
        fake_job_id = str(uuid.uuid4())
        row = {
            "job_id": fake_job_id,
            "status": "running",
            "n_trials_done": 3,
            "n_trials_total": 50,
            "n_trials_study_at_start": 0,
            "n_trials_this_session": 3,
            "best_sharpe": None,
            "started_at": datetime.now(tz=timezone.utc).isoformat(),
            "finished_at": None,
            "error_message": None,
            "estimated_remaining_sec": None,
            "cancel_requested": False,
            "owner_user_id": unverified_auth_override["id"],
        }
        with patch("api.routers.optimization._get_job_row", return_value=row):
            resp = client.get(f"/api/v1/models/optimize/{fake_job_id}/status")

        assert resp.status_code == 200


class TestRetrainVerificationGate:

    def test_unverified_user_returns_403_email_not_verified(self, unverified_auth_override):
        resp = client.post("/api/v1/models/retrain", json=RETRAIN_PAYLOAD)

        assert resp.status_code == 403
        assert resp.json()["detail"]["error"] == "email_not_verified"

    def test_verified_user_does_not_403_for_this_reason(self, auth_override):
        with patch("api.routers.models.enqueue", return_value=42):
            resp = client.post("/api/v1/models/retrain", json=RETRAIN_PAYLOAD)

        assert resp.status_code != 403
        assert resp.status_code == 202, resp.text

    def test_enqueue_unverified_user_error_translates_to_403(self, auth_override):
        """Defensa en profundidad: aunque get_verified_user ya bloqueara,
        si enqueue() lanzara UnverifiedUserError (llamante hipotético que se
        la saltara), el router lo traduce a 403 con el mismo detail."""
        from api.jobs.queue import UnverifiedUserError

        with patch("api.routers.models.enqueue", side_effect=UnverifiedUserError("no verificado")):
            resp = client.post("/api/v1/models/retrain", json=RETRAIN_PAYLOAD)

        assert resp.status_code == 403
        assert resp.json()["detail"]["error"] == "email_not_verified"


# =========================================================================== #
# enqueue() con usuario sin verificar: UnverifiedUserError, sin insertar fila  #
# =========================================================================== #

class TestEnqueueUnverifiedUser:
    """A diferencia del resto de este fichero (mocks puros), aquí se prueba
    la comprobación real dentro de la transacción de enqueue() (SELECT
    is_verified FOR UPDATE-less, ver api/jobs/queue.py) contra Postgres real,
    en una transacción que siempre se revierte -- mismo patrón que
    test_shap.py::TestLatestRunSelection.db_txn."""

    @pytest.fixture
    def db_txn(self):
        from sqlalchemy import create_engine

        db_url = os.environ.get("DATABASE_URL", "postgresql:///market_data")
        try:
            engine = create_engine(db_url, pool_pre_ping=True)
            conn = engine.connect()
            txn = conn.begin()
        except Exception as exc:
            pytest.skip(f"No se puede conectar a la BD de test: {exc}")

        yield conn

        txn.rollback()
        conn.close()
        engine.dispose()

    @staticmethod
    def _fake_engine(conn):
        fake = MagicMock()
        ctx = MagicMock()
        ctx.__enter__ = MagicMock(return_value=conn)
        ctx.__exit__ = MagicMock(return_value=False)
        fake.begin.return_value = ctx
        return fake

    def _insert_unverified_user(self, conn) -> int:
        from sqlalchemy import text as sql_text

        row = conn.execute(
            sql_text(
                "INSERT INTO users (email, password_hash, is_verified) "
                "VALUES (:email, 'x', false) RETURNING id"
            ),
            {"email": f"qa-unverified-{os.getpid()}-{id(conn)}@example.com"},
        ).fetchone()
        return int(row[0])

    def test_enqueue_raises_and_inserts_no_row(self, db_txn):
        from sqlalchemy import text as sql_text

        from api.jobs.queue import UnverifiedUserError, enqueue

        user_id = self._insert_unverified_user(db_txn)

        with patch("api.jobs.queue._engine", self._fake_engine(db_txn)):
            with pytest.raises(UnverifiedUserError):
                enqueue(user_id=user_id, kind="retrain", params={"model_name": "ridge"})

        count = db_txn.execute(
            sql_text("SELECT COUNT(*) FROM jobs WHERE owner_user_id = :uid"),
            {"uid": user_id},
        ).scalar_one()
        assert count == 0
