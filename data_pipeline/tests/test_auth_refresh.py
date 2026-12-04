"""
tests/test_auth_refresh.py
=============================
Tests del refresh token rotativo en cookie httpOnly (login/refresh/logout).

Todo mockeado a nivel de api.routers.auth.<funcion> (mismo patrón que el
resto de la suite, p.ej. api.routers.optimization.get_study_name) — ningún
test toca BD real ni genera JWTs reales salvo cuando se comprueba
explícitamente el contrato HTTP.

Cada test crea su propio TestClient(app) en vez de compartir uno a nivel de
módulo: las respuestas de /login y /refresh fijan una cookie real en el
cookie jar del cliente, y un client compartido la arrastraría de un test a
otro (los tests de reuso/expirado dejarían de ser deterministas según el
orden de ejecución).

Ejecutar:
  pytest data_pipeline/tests/test_auth_refresh.py -v
"""

from __future__ import annotations

import os
import sys
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.main import app

FAMILY_ID = uuid.uuid4()


def _row(**overrides) -> dict:
    row = {
        "id":          1,
        "user_id":     1,
        "token_hash":  "deadbeef",
        "family_id":   FAMILY_ID,
        "issued_at":   datetime.now(tz=timezone.utc),
        "expires_at":  datetime.now(tz=timezone.utc) + timedelta(days=7),
        "revoked_at":  None,
        "replaced_by": None,
        "user_agent":  "pytest",
        "ip":          "127.0.0.1",
    }
    row.update(overrides)
    return row


def _user(**overrides) -> dict:
    user = {
        "id": 1, "email": "test@example.com", "password_hash": "hashed",
        "is_active": True, "is_verified": True, "created_at": None,
    }
    user.update(overrides)
    return user


# =========================================================================== #
# POST /api/v1/auth/refresh                                                     #
# =========================================================================== #

class TestRefreshEndpoint:

    def test_refresh_without_cookie_returns_401(self):
        client = TestClient(app)
        resp = client.post("/api/v1/auth/refresh")
        assert resp.status_code == 401

    def test_refresh_with_unknown_hash_returns_401(self):
        client = TestClient(app)
        with patch("api.routers.auth.get_by_hash", return_value=None) as mock_get:
            resp = client.post(
                "/api/v1/auth/refresh",
                cookies={"refresh_token": "unknown-token"},
            )
        assert resp.status_code == 401
        mock_get.assert_called_once()

    def test_refresh_with_valid_token_rotates_and_returns_access(self):
        client = TestClient(app)
        old_row = _row()
        new_row = _row(id=2, token_hash="newhash")

        with patch("api.routers.auth.get_by_hash", return_value=old_row), \
             patch("api.routers.auth.get_user_by_id", return_value=_user()), \
             patch("api.routers.auth.rotate", return_value=("new-plain-token", new_row)) as mock_rotate, \
             patch("api.routers.auth.create_access_token", return_value="fake.jwt.token") as mock_access:
            resp = client.post(
                "/api/v1/auth/refresh",
                cookies={"refresh_token": "old-plain-token"},
            )

        assert resp.status_code == 200, resp.text
        assert resp.json()["access_token"] == "fake.jwt.token"
        mock_rotate.assert_called_once()
        mock_access.assert_called_once_with(subject=str(old_row["user_id"]))

        set_cookie = resp.headers.get("set-cookie", "")
        assert "refresh_token=new-plain-token" in set_cookie

    def test_refresh_with_deactivated_user_returns_401_and_revokes_all(self):
        """is_active=false en la BD, refresh token por lo demás válido: mismo
        401 que un token desconocido, cookie borrada, no se rota (no se
        emite access token nuevo) y se revocan TODAS las familias vivas del
        usuario — no solo esta (ver docstring del módulo)."""
        client = TestClient(app)
        row = _row()
        inactive_user = _user(is_active=False)

        with patch("api.routers.auth.get_by_hash", return_value=row), \
             patch("api.routers.auth.get_user_by_id", return_value=inactive_user), \
             patch("api.routers.auth.revoke_all_for_user") as mock_revoke_all, \
             patch("api.routers.auth.rotate") as mock_rotate, \
             patch("api.routers.auth.create_access_token") as mock_access:
            resp = client.post(
                "/api/v1/auth/refresh",
                cookies={"refresh_token": "old-plain-token"},
            )

        assert resp.status_code == 401
        mock_revoke_all.assert_called_once_with(row["user_id"])
        mock_rotate.assert_not_called()
        mock_access.assert_not_called()

        # Misma limpieza de cookie que la rama de token desconocido: sin
        # atarse al formato exacto de delete_cookie(), basta con comprobar
        # que ya no lleva el token viejo.
        set_cookie = resp.headers.get("set-cookie", "")
        assert "old-plain-token" not in set_cookie

    def test_refresh_with_revoked_token_detects_reuse_and_revokes_family(self):
        """El test más importante: reuso de un token ya rotado -> 401 Y se
        revoca la FAMILIA entera, no solo el token individual."""
        client = TestClient(app)
        stolen_row = _row(revoked_at=datetime.now(tz=timezone.utc))

        with patch("api.routers.auth.get_by_hash", return_value=stolen_row), \
             patch("api.routers.auth.revoke_family") as mock_revoke, \
             patch("api.routers.auth.rotate") as mock_rotate:
            resp = client.post(
                "/api/v1/auth/refresh",
                cookies={"refresh_token": "stolen-token"},
            )

        assert resp.status_code == 401
        mock_revoke.assert_called_once_with(stolen_row["family_id"])
        mock_rotate.assert_not_called()

    def test_refresh_with_expired_token_returns_401(self):
        client = TestClient(app)
        expired_row = _row(expires_at=datetime.now(tz=timezone.utc) - timedelta(days=1))

        with patch("api.routers.auth.get_by_hash", return_value=expired_row), \
             patch("api.routers.auth.rotate") as mock_rotate:
            resp = client.post(
                "/api/v1/auth/refresh",
                cookies={"refresh_token": "expired-token"},
            )

        assert resp.status_code == 401
        mock_rotate.assert_not_called()


# =========================================================================== #
# POST /api/v1/auth/logout                                                      #
# =========================================================================== #

class TestLogoutEndpoint:

    def test_logout_revokes_family_and_returns_204(self):
        client = TestClient(app)
        row = _row()
        with patch("api.routers.auth.get_by_hash", return_value=row), \
             patch("api.routers.auth.revoke_family") as mock_revoke:
            resp = client.post(
                "/api/v1/auth/logout",
                cookies={"refresh_token": "some-token"},
            )

        assert resp.status_code == 204
        mock_revoke.assert_called_once_with(row["family_id"])

    def test_logout_without_cookie_is_idempotent_204(self):
        """Sin cookie, /logout sigue devolviendo 204 (idempotente, no revela nada)."""
        client = TestClient(app)
        with patch("api.routers.auth.revoke_family") as mock_revoke:
            resp = client.post("/api/v1/auth/logout")

        assert resp.status_code == 204
        mock_revoke.assert_not_called()


# =========================================================================== #
# POST /api/v1/auth/login — flags de la cookie                                  #
# =========================================================================== #

class TestLoginSetsCookie:

    def test_login_sets_httponly_samesite_lax_no_domain_cookie(self):
        client = TestClient(app)
        fake_user = {
            "id": 1, "email": "test@example.com", "password_hash": "hashed",
            "is_active": True, "is_verified": True, "created_at": None,
        }

        with patch("api.routers.auth.get_user_by_email", return_value=fake_user), \
             patch("api.routers.auth.verify_password", return_value=True), \
             patch("api.routers.auth.create_access_token", return_value="fake.jwt.token"), \
             patch("api.routers.auth.create_refresh_token", return_value=("plain-refresh", _row())) as mock_create:
            resp = client.post(
                "/api/v1/auth/login",
                json={"email": "test@example.com", "password": "whatever123"},
            )

        assert resp.status_code == 200, resp.text
        assert resp.json()["access_token"] == "fake.jwt.token"
        mock_create.assert_called_once()

        set_cookie = resp.headers.get("set-cookie", "")
        assert "refresh_token=plain-refresh" in set_cookie
        lowered = set_cookie.lower()
        assert "httponly" in lowered
        assert "samesite=lax" in lowered
        assert "path=/api/v1/auth" in lowered
        assert "domain=" not in lowered


# =========================================================================== #
# Oráculo de temporización — POST /api/v1/auth/login y /register                #
# =========================================================================== #
#
# Estos tests comprueban el MECANISMO (qué se llama, cuántas veces), nunca
# el reloj: un test de tiempo real es inestable en CI. Ver la tarea que
# cierra el oráculo — register/login dejan de cortocircuitar el bcrypt según
# si el email existe.

class TestLoginTimingOracle:

    def test_unknown_email_calls_dummy_verify_not_real_verify(self):
        """Con email inexistente, el camino debe pagar un bcrypt igualmente
        — vía verify_password_dummy(), nunca verify_password() (no hay
        password_hash real con el que compararlo)."""
        client = TestClient(app)

        with patch("api.routers.auth.get_user_by_email", return_value=None), \
             patch("api.routers.auth.verify_password_dummy", return_value=False) as mock_dummy, \
             patch("api.routers.auth.verify_password") as mock_real:
            resp = client.post(
                "/api/v1/auth/login",
                json={"email": "nadie@example.com", "password": "whatever123"},
            )

        assert resp.status_code == 401
        mock_dummy.assert_called_once_with("whatever123")
        mock_real.assert_not_called()

    def test_existing_email_wrong_password_calls_real_verify_not_dummy(self):
        client = TestClient(app)
        fake_user = {
            "id": 1, "email": "test@example.com", "password_hash": "hashed",
            "is_active": True, "is_verified": True, "created_at": None,
        }

        with patch("api.routers.auth.get_user_by_email", return_value=fake_user), \
             patch("api.routers.auth.verify_password", return_value=False) as mock_real, \
             patch("api.routers.auth.verify_password_dummy") as mock_dummy:
            resp = client.post(
                "/api/v1/auth/login",
                json={"email": "test@example.com", "password": "wrongpass1"},
            )

        assert resp.status_code == 401
        mock_real.assert_called_once_with("wrongpass1", "hashed")
        mock_dummy.assert_not_called()

    def test_unknown_email_and_wrong_password_return_identical_response(self):
        """El 401 debe ser byte a byte idéntico exista o no el email —
        el mecanismo de arriba solo iguala el coste, no la respuesta (que
        ya era idéntica antes de esta tarea y no debe cambiar)."""
        client = TestClient(app)
        fake_user = {
            "id": 1, "email": "test@example.com", "password_hash": "hashed",
            "is_active": True, "is_verified": True, "created_at": None,
        }

        with patch("api.routers.auth.get_user_by_email", return_value=None), \
             patch("api.routers.auth.verify_password_dummy", return_value=False):
            resp_unknown = client.post(
                "/api/v1/auth/login",
                json={"email": "nadie@example.com", "password": "whatever123"},
            )

        with patch("api.routers.auth.get_user_by_email", return_value=fake_user), \
             patch("api.routers.auth.verify_password", return_value=False):
            resp_wrong_pw = client.post(
                "/api/v1/auth/login",
                json={"email": "test@example.com", "password": "wrongpass1"},
            )

        assert resp_unknown.status_code == resp_wrong_pw.status_code == 401
        assert resp_unknown.content == resp_wrong_pw.content

    def test_correct_password_still_logs_in(self):
        """El senuelo no debe interferir con el camino feliz."""
        client = TestClient(app)
        fake_user = {
            "id": 1, "email": "test@example.com", "password_hash": "hashed",
            "is_active": True, "is_verified": True, "created_at": None,
        }

        with patch("api.routers.auth.get_user_by_email", return_value=fake_user), \
             patch("api.routers.auth.verify_password", return_value=True), \
             patch("api.routers.auth.verify_password_dummy") as mock_dummy, \
             patch("api.routers.auth.create_access_token", return_value="fake.jwt.token"), \
             patch("api.routers.auth.create_refresh_token", return_value=("plain-refresh", _row())):
            resp = client.post(
                "/api/v1/auth/login",
                json={"email": "test@example.com", "password": "correctpass1"},
            )

        assert resp.status_code == 200, resp.text
        mock_dummy.assert_not_called()


# =========================================================================== #
# POST /api/v1/auth/login — cuenta desactivada (is_active=false)                #
# =========================================================================== #
#
# users.is_active existía en la BD pero /login nunca la consultaba: una
# cuenta desactivada iniciaba sesión con normalidad. Estos tests cubren el
# fix — ver docstring del módulo, sección "is_active — TRES SUPERFICIES".

class TestLoginDeactivatedAccount:

    def test_deactivated_account_with_correct_password_returns_401(self):
        client = TestClient(app)
        inactive_user = _user(is_active=False)

        with patch("api.routers.auth.get_user_by_email", return_value=inactive_user), \
             patch("api.routers.auth.verify_password", return_value=True), \
             patch("api.routers.auth.create_access_token") as mock_access, \
             patch("api.routers.auth.create_refresh_token") as mock_refresh:
            resp = client.post(
                "/api/v1/auth/login",
                json={"email": "test@example.com", "password": "correctpass1"},
            )

        assert resp.status_code == 401
        mock_access.assert_not_called()
        mock_refresh.assert_not_called()

    def test_deactivated_account_still_calls_verify_password(self):
        """El test que impide "optimizar" moviendo la comprobación de
        is_active ANTES del bcrypt: si alguien lo hiciera, este mock nunca se
        llamaría y el test fallaría."""
        client = TestClient(app)
        inactive_user = _user(is_active=False)

        with patch("api.routers.auth.get_user_by_email", return_value=inactive_user), \
             patch("api.routers.auth.verify_password", return_value=True) as mock_verify, \
             patch("api.routers.auth.create_access_token"), \
             patch("api.routers.auth.create_refresh_token"):
            resp = client.post(
                "/api/v1/auth/login",
                json={"email": "test@example.com", "password": "correctpass1"},
            )

        assert resp.status_code == 401
        mock_verify.assert_called_once_with("correctpass1", inactive_user["password_hash"])

    def test_deactivated_account_and_wrong_password_return_identical_response(self):
        """El 401 de "cuenta desactivada, contraseña correcta" debe ser byte
        a byte idéntico al de "cuenta activa, contraseña incorrecta" — lo
        contrario sería un oráculo de enumeración nuevo."""
        client = TestClient(app)
        inactive_user = _user(is_active=False)
        active_user = _user(is_active=True)

        with patch("api.routers.auth.get_user_by_email", return_value=inactive_user), \
             patch("api.routers.auth.verify_password", return_value=True), \
             patch("api.routers.auth.create_access_token"), \
             patch("api.routers.auth.create_refresh_token"):
            resp_deactivated = client.post(
                "/api/v1/auth/login",
                json={"email": "test@example.com", "password": "correctpass1"},
            )

        with patch("api.routers.auth.get_user_by_email", return_value=active_user), \
             patch("api.routers.auth.verify_password", return_value=False):
            resp_wrong_pw = client.post(
                "/api/v1/auth/login",
                json={"email": "test@example.com", "password": "wrongpass1"},
            )

        assert resp_deactivated.status_code == resp_wrong_pw.status_code == 401
        assert resp_deactivated.content == resp_wrong_pw.content

    def test_active_account_with_correct_password_still_logs_in(self):
        """Caso feliz: el fix no debe afectar a una cuenta activa."""
        client = TestClient(app)
        active_user = _user(is_active=True)

        with patch("api.routers.auth.get_user_by_email", return_value=active_user), \
             patch("api.routers.auth.verify_password", return_value=True), \
             patch("api.routers.auth.create_access_token", return_value="fake.jwt.token"), \
             patch("api.routers.auth.create_refresh_token", return_value=("plain-refresh", _row())):
            resp = client.post(
                "/api/v1/auth/login",
                json={"email": "test@example.com", "password": "correctpass1"},
            )

        assert resp.status_code == 200, resp.text
        assert resp.json()["access_token"] == "fake.jwt.token"


class TestRegisterTimingOracle:
    """Paso 4 del cierre de enumeración de /register: la respuesta es
    siempre 202 con el mismo cuerpo fijo, exista o no el email — ver
    docstring de api/routers/auth.py, sección REGISTRO."""

    def test_existing_email_still_hashes_password_before_notice(self):
        """hash_password() debe pagarse ANTES de mirar si el email existe,
        no evitarse por el camino "email ya existe"."""
        client = TestClient(app)
        existing_user = {
            "id": 1, "email": "test@example.com", "password_hash": "hashed",
            "is_active": True, "is_verified": True, "created_at": None,
        }

        with patch("api.routers.auth.get_user_by_email", return_value=existing_user), \
             patch("api.routers.auth.hash_password", return_value="new-hash") as mock_hash, \
             patch("api.routers.auth.create_user") as mock_create, \
             patch("api.routers.auth.claim_register_notice_slot", return_value=True), \
             patch("api.routers.auth.send_email"):
            resp = client.post(
                "/api/v1/auth/register",
                json={"email": "test@example.com", "password": "whatever123"},
            )

        assert resp.status_code == 202
        mock_hash.assert_called_once_with("whatever123")
        mock_create.assert_not_called()

    def test_new_email_returns_202_with_fixed_body_and_creates_user(self):
        client = TestClient(app)
        with patch("api.routers.auth.get_user_by_email", return_value=None), \
             patch("api.routers.auth.hash_password", return_value="new-hash") as mock_hash, \
             patch("api.routers.auth.create_user") as mock_create:
            resp = client.post(
                "/api/v1/auth/register",
                json={"email": "new@example.com", "password": "whatever123"},
            )

        assert resp.status_code == 202, resp.text
        mock_hash.assert_called_once_with("whatever123")
        mock_create.assert_called_once_with("new@example.com", "new-hash")

    def test_new_email_and_existing_email_responses_are_byte_identical(self):
        """El test que define la tarea: ningún camino de /register debe ser
        distinguible desde fuera — mismo status, mismo cuerpo byte a byte."""
        client = TestClient(app)
        existing_user = {
            "id": 1, "email": "test@example.com", "password_hash": "hashed",
            "is_active": True, "is_verified": True, "created_at": None,
        }

        with patch("api.routers.auth.get_user_by_email", return_value=None), \
             patch("api.routers.auth.hash_password", return_value="new-hash"), \
             patch("api.routers.auth.create_user"):
            resp_new = client.post(
                "/api/v1/auth/register",
                json={"email": "new@example.com", "password": "whatever123"},
            )

        with patch("api.routers.auth.get_user_by_email", return_value=existing_user), \
             patch("api.routers.auth.hash_password", return_value="new-hash"), \
             patch("api.routers.auth.claim_register_notice_slot", return_value=True), \
             patch("api.routers.auth.send_email"):
            resp_existing = client.post(
                "/api/v1/auth/register",
                json={"email": "test@example.com", "password": "whatever123"},
            )

        assert resp_new.status_code == resp_existing.status_code == 202
        assert resp_new.content == resp_existing.content

    def test_new_email_does_not_send_any_email(self):
        """Cuenta nueva: sin verificar, sin correo — el usuario pide su
        código desde /verify-email/request."""
        client = TestClient(app)
        with patch("api.routers.auth.get_user_by_email", return_value=None), \
             patch("api.routers.auth.hash_password", return_value="new-hash"), \
             patch("api.routers.auth.create_user"), \
             patch("api.routers.auth.send_email") as mock_send:
            resp = client.post(
                "/api/v1/auth/register",
                json={"email": "new@example.com", "password": "whatever123"},
            )

        assert resp.status_code == 202
        mock_send.assert_not_called()

    def test_existing_email_does_not_update_password_or_create_user(self):
        client = TestClient(app)
        existing_user = {
            "id": 1, "email": "test@example.com", "password_hash": "old-hash",
            "is_active": True, "is_verified": True, "created_at": None,
        }

        with patch("api.routers.auth.get_user_by_email", return_value=existing_user), \
             patch("api.routers.auth.hash_password", return_value="new-hash"), \
             patch("api.routers.auth.create_user") as mock_create, \
             patch("api.routers.auth.claim_register_notice_slot", return_value=True), \
             patch("api.routers.auth.send_email"):
            resp = client.post(
                "/api/v1/auth/register",
                json={"email": "test@example.com", "password": "whatever123"},
            )

        assert resp.status_code == 202
        mock_create.assert_not_called()

    def test_existing_email_queues_account_exists_notice(self):
        client = TestClient(app)
        existing_user = {
            "id": 1, "email": "test@example.com", "password_hash": "hashed",
            "is_active": True, "is_verified": True, "created_at": None,
        }

        with patch("api.routers.auth.get_user_by_email", return_value=existing_user), \
             patch("api.routers.auth.hash_password", return_value="new-hash"), \
             patch("api.routers.auth.claim_register_notice_slot", return_value=True) as mock_claim, \
             patch("api.routers.auth.send_email") as mock_send:
            resp = client.post(
                "/api/v1/auth/register",
                json={"email": "test@example.com", "password": "whatever123"},
            )

        assert resp.status_code == 202
        mock_claim.assert_called_once_with(1)
        mock_send.assert_called_once()
        assert mock_send.call_args.args[0] == "test@example.com"

    def test_existing_email_within_cooldown_does_not_send_notice_and_response_unchanged(self):
        """claim_register_notice_slot devuelve False (aviso enviado hace
        menos de una hora): no se manda correo, y la respuesta sigue siendo
        la misma constante -- el freno contra el bombardeo de buzón no debe
        ser observable desde fuera."""
        client = TestClient(app)
        existing_user = {
            "id": 1, "email": "test@example.com", "password_hash": "hashed",
            "is_active": True, "is_verified": True, "created_at": None,
        }

        with patch("api.routers.auth.get_user_by_email", return_value=existing_user), \
             patch("api.routers.auth.hash_password", return_value="new-hash"), \
             patch("api.routers.auth.claim_register_notice_slot", return_value=False), \
             patch("api.routers.auth.send_email") as mock_send:
            resp = client.post(
                "/api/v1/auth/register",
                json={"email": "test@example.com", "password": "whatever123"},
            )

        assert resp.status_code == 202
        assert resp.json() == {"detail": "Registro recibido. Verifica tu email para activar la cuenta."}
        mock_send.assert_not_called()

    def test_registering_existing_email_twice_sends_notice_only_once(self):
        """claim_register_notice_slot() encapsula el freno de una hora
        (UPDATE condicional atómico en api/auth/db.py) -- aquí, mockeado a
        nivel de router, se simula esa segunda llamada devolviendo False."""
        client = TestClient(app)
        existing_user = {
            "id": 1, "email": "test@example.com", "password_hash": "hashed",
            "is_active": True, "is_verified": True, "created_at": None,
        }

        with patch("api.routers.auth.get_user_by_email", return_value=existing_user), \
             patch("api.routers.auth.hash_password", return_value="new-hash"), \
             patch("api.routers.auth.claim_register_notice_slot", side_effect=[True, False]), \
             patch("api.routers.auth.send_email") as mock_send:
            resp1 = client.post(
                "/api/v1/auth/register",
                json={"email": "test@example.com", "password": "whatever123"},
            )
            resp2 = client.post(
                "/api/v1/auth/register",
                json={"email": "test@example.com", "password": "whatever123"},
            )

        assert resp1.status_code == resp2.status_code == 202
        assert resp1.content == resp2.content
        mock_send.assert_called_once()
