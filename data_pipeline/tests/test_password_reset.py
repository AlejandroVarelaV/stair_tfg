"""
tests/test_password_reset.py
================================
Tests del flujo de recuperación de contraseña por código de 6 dígitos
(POST /password-reset/request y POST /password-reset/confirm).

Todo mockeado a nivel de api.routers.auth.<funcion> (mismo patrón que
test_auth_refresh.py) — ningún test toca BD real ni envía email de verdad.

Cada test crea su propio TestClient(app) en vez de compartir uno a nivel de
módulo, siguiendo el mismo patrón que el resto de la suite de auth.

Ejecutar:
  pytest data_pipeline/tests/test_password_reset.py -v
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.main import app

_RESET_ERROR_DETAIL = "Código inválido o expirado."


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


def _code_row(**overrides) -> dict:
    row = {
        "id":             1,
        "user_id":        1,
        "code_hash":      "hashed-code",
        "issued_at":      datetime.now(tz=timezone.utc),
        "expires_at":     datetime.now(tz=timezone.utc) + timedelta(minutes=10),
        "used_at":        None,
        "invalidated_at": None,
        "attempts":       0,
    }
    row.update(overrides)
    return row


# =========================================================================== #
# POST /api/v1/auth/password-reset/request                                      #
# =========================================================================== #

class TestPasswordResetRequestEndpoint:

    def test_unknown_email_returns_202_same_body_as_existing_email(self):
        client = TestClient(app)

        with patch("api.routers.auth.verify_captcha", return_value=True), \
             patch("api.routers.auth.get_user_by_email", return_value=None):
            resp_unknown = client.post(
                "/api/v1/auth/password-reset/request",
                json={"email": "nobody@example.com", "captcha_token": "tok"},
            )

        with patch("api.routers.auth.verify_captcha", return_value=True), \
             patch("api.routers.auth.get_user_by_email", return_value=_user()), \
             patch("api.routers.auth.count_issued_last_hour", return_value=0), \
             patch("api.routers.auth.create_code", return_value=("123456", _code_row())), \
             patch("api.routers.auth.send_email"):
            resp_known = client.post(
                "/api/v1/auth/password-reset/request",
                json={"email": "test@example.com", "captcha_token": "tok"},
            )

        assert resp_unknown.status_code == 202
        assert resp_known.status_code == 202
        assert resp_unknown.json() == resp_known.json()

    def test_invalid_captcha_returns_400(self):
        client = TestClient(app)
        with patch("api.routers.auth.verify_captcha", return_value=False), \
             patch("api.routers.auth.get_user_by_email") as mock_get_user:
            resp = client.post(
                "/api/v1/auth/password-reset/request",
                json={"email": "test@example.com", "captcha_token": "bad"},
            )

        assert resp.status_code == 400
        mock_get_user.assert_not_called()

    def test_requesting_new_code_calls_create_code_again(self):
        """create_code() (api/auth/reset_db.py) invalida, en su propia
        transacción, el código vivo anterior antes de crear el nuevo -- ver
        su docstring. Aquí, mockeado a nivel de router (sin BD real, mismo
        patrón que el resto de la suite), solo se comprueba que cada
        petición de código dispara una llamada a create_code."""
        client = TestClient(app)
        with patch("api.routers.auth.verify_captcha", return_value=True), \
             patch("api.routers.auth.get_user_by_email", return_value=_user()), \
             patch("api.routers.auth.count_issued_last_hour", return_value=0), \
             patch("api.routers.auth.create_code", return_value=("111111", _code_row())) as mock_create, \
             patch("api.routers.auth.send_email"):
            client.post("/api/v1/auth/password-reset/request", json={"email": "test@example.com"})
            client.post("/api/v1/auth/password-reset/request", json={"email": "test@example.com"})

        assert mock_create.call_count == 2

    def test_fourth_request_within_hour_does_not_issue_code_but_returns_202(self):
        client = TestClient(app)
        with patch("api.routers.auth.verify_captcha", return_value=True), \
             patch("api.routers.auth.get_user_by_email", return_value=_user()), \
             patch("api.routers.auth.count_issued_last_hour", return_value=3), \
             patch("api.routers.auth.create_code") as mock_create, \
             patch("api.routers.auth.send_email") as mock_send:
            resp = client.post(
                "/api/v1/auth/password-reset/request",
                json={"email": "test@example.com"},
            )

        assert resp.status_code == 202
        mock_create.assert_not_called()
        mock_send.assert_not_called()


# =========================================================================== #
# POST /api/v1/auth/password-reset/confirm                                      #
# =========================================================================== #

class TestPasswordResetConfirmEndpoint:

    def test_correct_code_updates_password_and_revokes_refresh_tokens(self):
        client = TestClient(app)
        row = _code_row()
        with patch("api.routers.auth.get_user_by_email", return_value=_user()), \
             patch("api.routers.auth.get_active_by_user", return_value=row), \
             patch("api.routers.auth.verify_reset_code", return_value=True), \
             patch("api.routers.auth.mark_used") as mock_mark_used, \
             patch("api.routers.auth.update_password") as mock_update_password, \
             patch("api.routers.auth.hash_password", return_value="new-hash"), \
             patch("api.routers.auth.invalidate_all_for_user") as mock_invalidate_all, \
             patch("api.routers.auth.revoke_all_for_user") as mock_revoke_all:
            resp = client.post(
                "/api/v1/auth/password-reset/confirm",
                json={"email": "test@example.com", "code": "123456", "new_password": "newpass123"},
            )

        assert resp.status_code == 204, resp.text
        mock_mark_used.assert_called_once_with(row["id"])
        mock_update_password.assert_called_once_with(1, "new-hash")
        mock_invalidate_all.assert_called_once_with(1)
        mock_revoke_all.assert_called_once_with(1)

    def test_wrong_code_increments_attempts_and_returns_generic_400(self):
        client = TestClient(app)
        row = _code_row(attempts=1)
        with patch("api.routers.auth.get_user_by_email", return_value=_user()), \
             patch("api.routers.auth.get_active_by_user", return_value=row), \
             patch("api.routers.auth.verify_reset_code", return_value=False), \
             patch("api.routers.auth.increment_attempts", return_value=2) as mock_incr, \
             patch("api.routers.auth.invalidate") as mock_invalidate:
            resp = client.post(
                "/api/v1/auth/password-reset/confirm",
                json={"email": "test@example.com", "code": "000000", "new_password": "newpass123"},
            )

        assert resp.status_code == 400
        assert resp.json()["detail"] == _RESET_ERROR_DETAIL
        mock_incr.assert_called_once_with(row["id"])
        mock_invalidate.assert_not_called()

    def test_fifth_failed_attempt_invalidates_code(self):
        client = TestClient(app)
        row = _code_row(attempts=4)
        with patch("api.routers.auth.get_user_by_email", return_value=_user()), \
             patch("api.routers.auth.get_active_by_user", return_value=row), \
             patch("api.routers.auth.verify_reset_code", return_value=False), \
             patch("api.routers.auth.increment_attempts", return_value=5), \
             patch("api.routers.auth.invalidate") as mock_invalidate:
            resp = client.post(
                "/api/v1/auth/password-reset/confirm",
                json={"email": "test@example.com", "code": "000000", "new_password": "newpass123"},
            )

        assert resp.status_code == 400
        mock_invalidate.assert_called_once_with(row["id"])

    def test_expired_code_returns_generic_400(self):
        client = TestClient(app)
        row = _code_row(expires_at=datetime.now(tz=timezone.utc) - timedelta(minutes=1))
        with patch("api.routers.auth.get_user_by_email", return_value=_user()), \
             patch("api.routers.auth.get_active_by_user", return_value=row), \
             patch("api.routers.auth.verify_reset_code") as mock_verify:
            resp = client.post(
                "/api/v1/auth/password-reset/confirm",
                json={"email": "test@example.com", "code": "123456", "new_password": "newpass123"},
            )

        assert resp.status_code == 400
        assert resp.json()["detail"] == _RESET_ERROR_DETAIL
        mock_verify.assert_not_called()

    def test_already_used_code_is_not_active_and_returns_generic_400(self):
        """used_at no NULL => get_active_by_user (filtro WHERE used_at IS
        NULL en BD) no la devuelve como codigo vivo: un codigo usado no
        vale una segunda vez."""
        client = TestClient(app)
        with patch("api.routers.auth.get_user_by_email", return_value=_user()), \
             patch("api.routers.auth.get_active_by_user", return_value=None) as mock_active:
            resp = client.post(
                "/api/v1/auth/password-reset/confirm",
                json={"email": "test@example.com", "code": "123456", "new_password": "newpass123"},
            )

        assert resp.status_code == 400
        assert resp.json()["detail"] == _RESET_ERROR_DETAIL
        mock_active.assert_called_once_with(1)

    def test_unknown_email_returns_generic_400(self):
        client = TestClient(app)
        with patch("api.routers.auth.get_user_by_email", return_value=None), \
             patch("api.routers.auth.get_active_by_user") as mock_active:
            resp = client.post(
                "/api/v1/auth/password-reset/confirm",
                json={"email": "nobody@example.com", "code": "123456", "new_password": "newpass123"},
            )

        assert resp.status_code == 400
        assert resp.json()["detail"] == _RESET_ERROR_DETAIL
        mock_active.assert_not_called()


# =========================================================================== #
# Contenido del email                                                           #
# =========================================================================== #

class TestPasswordResetEmailTemplate:

    def test_email_body_and_subject_contain_no_url(self):
        from api.email.templates import password_reset_email

        subject, text = password_reset_email("123456", 10)

        assert "http" not in text.lower()
        assert "http" not in subject.lower()
        assert "123456" in text
