"""
data_pipeline/tests/test_login_bruteforce.py
================================================
Tests del freno de fuerza bruta en POST /login (migración
045_login_attempts.sql, api/auth/login_attempts_db.py).

La mayoría de los tests mockean api.routers.auth.count_recent_failures /
record_failure / clear_failures / oldest_failure_at (mismo patrón que
test_auth_refresh.py y test_password_reset.py) — nunca tocan BD real.
hash_login_attempt_email() NO se mockea: es una función pura y determinista,
y dejarla correr de verdad es lo que permite probar que dos capitalizaciones
del mismo email caen en el mismo contador (TestSameBucketAcrossCapitalization)
sin tener que reimplementar el hash en el test.

_FakeAttemptStore sustituye las cuatro funciones de login_attempts_db.py por
un dict en memoria, keyed por email_hash -- lo bastante fiel al
comportamiento real (contar, insertar, borrar, mínimo) para probar la
interacción entre intentos sin BD, pero sin ventana temporal de verdad (no
hace falta: ningún test aquí corre más de LOGIN_FAILURE_WINDOW_MINUTES).

TestPurgeOnRecordFailure es la excepción: prueba SQL real (la purga de
filas de más de 24h dentro de la misma transacción del INSERT), así que usa
la BD real vía login_attempts_db._engine -- mismo patrón que
test_storage.py::db_engine (skip si no hay Postgres alcanzable, limpieza
explícita en finally con un email_hash dedicado e inconfundible).

Ejecutar:
  pytest data_pipeline/tests/test_login_bruteforce.py -v
"""

from __future__ import annotations

import os
import sys
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.auth.security import LOGIN_MAX_FAILURES

from api.main import app


def _user(**overrides) -> dict:
    user = {
        "id":            1,
        "email":         "test@example.com",
        "password_hash": "hashed",
        "is_active":     True,
        "is_verified":   True,
        "created_at":    None,
    }
    user.update(overrides)
    return user


def _refresh_row(**overrides) -> dict:
    row = {
        "id":          1,
        "user_id":     1,
        "token_hash":  "deadbeef",
        "family_id":   uuid.uuid4(),
        "issued_at":   datetime.now(tz=timezone.utc),
        "expires_at":  datetime.now(tz=timezone.utc) + timedelta(days=7),
        "revoked_at":  None,
        "replaced_by": None,
        "user_agent":  "pytest",
        "ip":          "127.0.0.1",
    }
    row.update(overrides)
    return row


class _FakeAttemptStore:
    """Sustituto en memoria de login_attempts_db.py, keyed por email_hash --
    ver docstring del módulo."""

    def __init__(self) -> None:
        self._failures: dict[str, list[datetime]] = {}

    def count_recent_failures(self, email_hash: str) -> int:
        return len(self._failures.get(email_hash, []))

    def record_failure(self, email_hash: str) -> None:
        self._failures.setdefault(email_hash, []).append(datetime.now(timezone.utc))

    def clear_failures(self, email_hash: str) -> None:
        self._failures.pop(email_hash, None)

    def oldest_failure_at(self, email_hash: str):
        rows = self._failures.get(email_hash)
        return min(rows) if rows else None


# =========================================================================== #
# Bloqueo tras LOGIN_MAX_FAILURES fallos                                        #
# =========================================================================== #

class TestLoginLockout:

    def test_eleventh_attempt_after_ten_failures_returns_429_with_retry_after(self):
        """10 fallos seguidos: el undécimo intento devuelve 429 con
        Retry-After presente y mayor que 0."""
        client = TestClient(app)
        store = _FakeAttemptStore()

        with patch("api.routers.auth.count_recent_failures", side_effect=store.count_recent_failures), \
             patch("api.routers.auth.record_failure", side_effect=store.record_failure), \
             patch("api.routers.auth.oldest_failure_at", side_effect=store.oldest_failure_at), \
             patch("api.routers.auth.get_user_by_email", return_value=None), \
             patch("api.routers.auth.verify_password_dummy", return_value=False):
            for _ in range(LOGIN_MAX_FAILURES):
                resp = client.post(
                    "/api/v1/auth/login",
                    json={"email": "nadie@example.com", "password": "whatever123"},
                )
                assert resp.status_code == 401

            resp_locked = client.post(
                "/api/v1/auth/login",
                json={"email": "nadie@example.com", "password": "whatever123"},
            )

        assert resp_locked.status_code == 429
        retry_after = resp_locked.headers.get("retry-after")
        assert retry_after is not None
        assert int(retry_after) > 0

    def test_429_identical_for_existing_and_unknown_email(self):
        """El contador va por email exista o no la cuenta, así que el 429 no
        debe distinguir un email registrado de uno inventado."""
        client = TestClient(app)

        with patch("api.routers.auth.count_recent_failures", return_value=LOGIN_MAX_FAILURES), \
             patch("api.routers.auth.oldest_failure_at", return_value=datetime.now(timezone.utc)), \
             patch("api.routers.auth.get_user_by_email") as mock_lookup:
            resp_existing = client.post(
                "/api/v1/auth/login",
                json={"email": "test@example.com", "password": "whatever123"},
            )
            resp_unknown = client.post(
                "/api/v1/auth/login",
                json={"email": "nadie@example.com", "password": "whatever123"},
            )

        assert resp_existing.status_code == resp_unknown.status_code == 429
        assert resp_existing.content == resp_unknown.content
        # El bloqueo se resuelve por email_hash antes de llegar a mirar si
        # la cuenta existe -- get_user_by_email no debería ni ejecutarse.
        mock_lookup.assert_not_called()

    def test_locked_account_with_correct_password_stays_locked_without_bcrypt(self):
        """El 429 va ANTES del bcrypt: un email bloqueado sigue bloqueado
        aunque la contraseña sea correcta, y verify_password/
        verify_password_dummy no deben ni ejecutarse -- es el test que fija
        que el límite va antes del bcrypt."""
        client = TestClient(app)

        with patch("api.routers.auth.count_recent_failures", return_value=LOGIN_MAX_FAILURES), \
             patch("api.routers.auth.oldest_failure_at", return_value=datetime.now(timezone.utc)), \
             patch("api.routers.auth.get_user_by_email") as mock_lookup, \
             patch("api.routers.auth.verify_password") as mock_verify, \
             patch("api.routers.auth.verify_password_dummy") as mock_dummy, \
             patch("api.routers.auth.create_access_token") as mock_access:
            resp = client.post(
                "/api/v1/auth/login",
                json={"email": "test@example.com", "password": "correctpass1"},
            )

        assert resp.status_code == 429
        mock_verify.assert_not_called()
        mock_dummy.assert_not_called()
        mock_lookup.assert_not_called()
        mock_access.assert_not_called()


# =========================================================================== #
# Captcha antes del contador                                                    #
# =========================================================================== #

class TestCaptchaGate:

    def test_invalid_captcha_returns_400_and_does_not_record_failure(self):
        """El captcha va primero: un 400 de captcha no debe tocar el
        contador -- contarlo permitiría bloquear la cuenta de otra persona
        sin resolver ni un captcha."""
        client = TestClient(app)

        with patch("api.routers.auth.verify_captcha", return_value=False), \
             patch("api.routers.auth.count_recent_failures") as mock_count, \
             patch("api.routers.auth.record_failure") as mock_record:
            resp = client.post(
                "/api/v1/auth/login",
                json={
                    "email": "test@example.com",
                    "password": "whatever123",
                    "captcha_token": "bad-token",
                },
            )

        assert resp.status_code == 400
        mock_count.assert_not_called()
        mock_record.assert_not_called()


# =========================================================================== #
# Un login correcto limpia el contador                                          #
# =========================================================================== #

class TestSuccessfulLoginClearsCounter:

    def test_success_after_nine_failures_resets_counter(self):
        """9 fallos + 1 acierto: el siguiente fallo no debe bloquear -- el
        acierto limpia el contador."""
        client = TestClient(app)
        store = _FakeAttemptStore()
        user = _user()

        with patch("api.routers.auth.count_recent_failures", side_effect=store.count_recent_failures), \
             patch("api.routers.auth.record_failure", side_effect=store.record_failure), \
             patch("api.routers.auth.clear_failures", side_effect=store.clear_failures), \
             patch("api.routers.auth.oldest_failure_at", side_effect=store.oldest_failure_at), \
             patch("api.routers.auth.get_user_by_email", return_value=user), \
             patch("api.routers.auth.verify_password", side_effect=[False] * 9 + [True, False]), \
             patch("api.routers.auth.create_access_token", return_value="fake.jwt.token"), \
             patch("api.routers.auth.create_refresh_token", return_value=("plain-refresh", _refresh_row())):
            for _ in range(9):
                resp = client.post(
                    "/api/v1/auth/login",
                    json={"email": "test@example.com", "password": "wrongpass1"},
                )
                assert resp.status_code == 401

            resp_ok = client.post(
                "/api/v1/auth/login",
                json={"email": "test@example.com", "password": "correctpass1"},
            )
            assert resp_ok.status_code == 200, resp_ok.text

            resp_next_failure = client.post(
                "/api/v1/auth/login",
                json={"email": "test@example.com", "password": "wrongpass1"},
            )

        assert resp_next_failure.status_code == 401


# =========================================================================== #
# Mismo contador exista o no la cuenta, y para cualquier capitalización         #
# =========================================================================== #

class TestSameBucketAcrossCapitalization:

    def test_different_email_capitalization_counts_toward_same_bucket(self):
        """hash_login_attempt_email() no se mockea: normaliza a minúsculas,
        así que 3 capitalizaciones distintas del mismo email deben caer en
        el mismo contador (users.email es citext)."""
        client = TestClient(app)
        store = _FakeAttemptStore()

        with patch("api.routers.auth.count_recent_failures", side_effect=store.count_recent_failures), \
             patch("api.routers.auth.record_failure", side_effect=store.record_failure), \
             patch("api.routers.auth.oldest_failure_at", side_effect=store.oldest_failure_at), \
             patch("api.routers.auth.get_user_by_email", return_value=None), \
             patch("api.routers.auth.verify_password_dummy", return_value=False):
            for _ in range(9):
                resp = client.post(
                    "/api/v1/auth/login",
                    json={"email": "Test@Example.com", "password": "whatever123"},
                )
                assert resp.status_code == 401

            resp_10th = client.post(
                "/api/v1/auth/login",
                json={"email": "test@example.com", "password": "whatever123"},
            )
            assert resp_10th.status_code == 401

            resp_11th = client.post(
                "/api/v1/auth/login",
                json={"email": "TEST@EXAMPLE.COM", "password": "whatever123"},
            )

        assert resp_11th.status_code == 429


# =========================================================================== #
# Cuenta desactivada -- también cuenta como fallo                               #
# =========================================================================== #

class TestDeactivatedAccountCountsTowardLimit:

    def test_deactivated_account_failures_count_toward_limit(self):
        """Los tres casos que devuelven 401 (email inexistente, contraseña
        incorrecta, cuenta desactivada) deben registrar fallo por igual --
        aquí se prueba el tercero."""
        client = TestClient(app)
        store = _FakeAttemptStore()
        inactive_user = _user(is_active=False)

        with patch("api.routers.auth.count_recent_failures", side_effect=store.count_recent_failures), \
             patch("api.routers.auth.record_failure", side_effect=store.record_failure), \
             patch("api.routers.auth.oldest_failure_at", side_effect=store.oldest_failure_at), \
             patch("api.routers.auth.get_user_by_email", return_value=inactive_user), \
             patch("api.routers.auth.verify_password", return_value=True):
            for _ in range(LOGIN_MAX_FAILURES):
                resp = client.post(
                    "/api/v1/auth/login",
                    json={"email": "test@example.com", "password": "correctpass1"},
                )
                assert resp.status_code == 401

            resp_locked = client.post(
                "/api/v1/auth/login",
                json={"email": "test@example.com", "password": "correctpass1"},
            )

        assert resp_locked.status_code == 429


# =========================================================================== #
# Purga real (BD) al insertar un fallo                                          #
# =========================================================================== #

class TestPurgeOnRecordFailure:

    def test_record_failure_purges_rows_older_than_24h(self):
        """Prueba SQL real (no mockeada): record_failure() debe borrar, en
        la misma transacción del INSERT, las filas de más de 24h -- ver
        docstring del módulo para el patrón (mismo que test_storage.py)."""
        from sqlalchemy import text

        from api.auth.login_attempts_db import _engine, record_failure

        try:
            with _engine.connect() as conn:
                conn.execute(text("SELECT 1"))
        except Exception as exc:
            pytest.skip(f"No se puede conectar a la BD de test: {exc}")

        old_hash = "zztest-login-attempts-purge-old-" + uuid.uuid4().hex
        fresh_hash = "zztest-login-attempts-purge-fresh-" + uuid.uuid4().hex

        with _engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO login_attempts (email_hash, attempted_at) "
                    "VALUES (:email_hash, now() - interval '25 hours')"
                ),
                {"email_hash": old_hash},
            )

        try:
            record_failure(fresh_hash)

            with _engine.connect() as conn:
                remaining_old = conn.execute(
                    text("SELECT count(*) AS n FROM login_attempts WHERE email_hash = :email_hash"),
                    {"email_hash": old_hash},
                ).scalar()
                remaining_fresh = conn.execute(
                    text("SELECT count(*) AS n FROM login_attempts WHERE email_hash = :email_hash"),
                    {"email_hash": fresh_hash},
                ).scalar()

            assert remaining_old == 0
            assert remaining_fresh == 1
        finally:
            with _engine.begin() as conn:
                conn.execute(
                    text("DELETE FROM login_attempts WHERE email_hash IN (:h1, :h2)"),
                    {"h1": old_hash, "h2": fresh_hash},
                )
