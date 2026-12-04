"""
tests/test_register_captcha.py
=================================
Tests del captcha obligatorio en POST /api/v1/auth/register.

Todo mockeado a nivel de api.routers.auth.<funcion> (mismo patrón que
test_password_reset.py y test_auth_refresh.py) — ningún test toca BD real
ni envía email de verdad. El captcha debe cortar la petición ANTES de
hash_password() y de get_user_by_email(): ver docstring de
api/routers/auth.py, sección REGISTRO.

Ejecutar:
  pytest data_pipeline/tests/test_register_captcha.py -v
"""

from __future__ import annotations

import os
import sys
from unittest.mock import patch

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.main import app

_REGISTER_RESPONSE = {"detail": "Registro recibido. Verifica tu email para activar la cuenta."}


def _user(**overrides) -> dict:
    user = {
        "id": 1, "email": "test@example.com", "password_hash": "hashed",
        "is_active": True, "is_verified": True, "created_at": None,
    }
    user.update(overrides)
    return user


class TestRegisterInvalidCaptcha:

    def test_invalid_captcha_with_new_email_returns_400_and_touches_nothing(self):
        """Captcha inválido + email nuevo: 400, ninguna fila creada en
        users, hash_password NUNCA se llama (el captcha corta antes) y no
        se manda ningún correo."""
        client = TestClient(app)

        with patch("api.routers.auth.verify_captcha", return_value=False), \
             patch("api.routers.auth.hash_password") as mock_hash, \
             patch("api.routers.auth.get_user_by_email") as mock_get_user, \
             patch("api.routers.auth.create_user") as mock_create, \
             patch("api.routers.auth.send_email") as mock_send:
            resp = client.post(
                "/api/v1/auth/register",
                json={"email": "new@example.com", "password": "whatever123", "captcha_token": "bad"},
            )

        assert resp.status_code == 400
        mock_hash.assert_not_called()
        mock_get_user.assert_not_called()
        mock_create.assert_not_called()
        mock_send.assert_not_called()

    def test_invalid_captcha_with_existing_email_returns_400_and_sends_no_notice(self):
        """Captcha inválido + email existente: 400, no se toca el freno de
        aviso (claim_register_notice_slot) ni se manda el correo de
        pre-secuestro de cuenta -- el captcha corta antes de llegar ahí."""
        client = TestClient(app)
        existing_user = _user()

        with patch("api.routers.auth.verify_captcha", return_value=False), \
             patch("api.routers.auth.hash_password") as mock_hash, \
             patch("api.routers.auth.get_user_by_email", return_value=existing_user) as mock_get_user, \
             patch("api.routers.auth.claim_register_notice_slot") as mock_claim, \
             patch("api.routers.auth.send_email") as mock_send:
            resp = client.post(
                "/api/v1/auth/register",
                json={"email": "test@example.com", "password": "whatever123", "captcha_token": "bad"},
            )

        assert resp.status_code == 400
        mock_hash.assert_not_called()
        mock_get_user.assert_not_called()
        mock_claim.assert_not_called()
        mock_send.assert_not_called()

    def test_invalid_captcha_responses_are_byte_identical_new_vs_existing_email(self):
        """El 400 de captcha inválido no debe distinguir email nuevo de
        email existente -- mismo criterio que el resto de la suite de
        enumeración de cuentas."""
        client = TestClient(app)
        existing_user = _user()

        with patch("api.routers.auth.verify_captcha", return_value=False), \
             patch("api.routers.auth.hash_password"), \
             patch("api.routers.auth.get_user_by_email") as mock_get_user_new:
            resp_new = client.post(
                "/api/v1/auth/register",
                json={"email": "new@example.com", "password": "whatever123", "captcha_token": "bad"},
            )

        with patch("api.routers.auth.verify_captcha", return_value=False), \
             patch("api.routers.auth.hash_password"), \
             patch("api.routers.auth.get_user_by_email", return_value=existing_user) as mock_get_user_existing:
            resp_existing = client.post(
                "/api/v1/auth/register",
                json={"email": "test@example.com", "password": "whatever123", "captcha_token": "bad"},
            )

        assert resp_new.status_code == resp_existing.status_code == 400
        assert resp_new.content == resp_existing.content
        mock_get_user_new.assert_not_called()
        mock_get_user_existing.assert_not_called()


class TestRegisterValidCaptcha:

    def test_valid_captcha_with_new_email_still_returns_202_and_creates_user(self):
        """Camino feliz (regresión): con captcha válido, /register sigue
        devolviendo el mismo cuerpo 202 y creando la cuenta nueva."""
        client = TestClient(app)

        with patch("api.routers.auth.verify_captcha", return_value=True), \
             patch("api.routers.auth.get_user_by_email", return_value=None), \
             patch("api.routers.auth.hash_password", return_value="new-hash") as mock_hash, \
             patch("api.routers.auth.create_user") as mock_create:
            resp = client.post(
                "/api/v1/auth/register",
                json={"email": "new@example.com", "password": "whatever123", "captcha_token": "good"},
            )

        assert resp.status_code == 202, resp.text
        assert resp.json() == _REGISTER_RESPONSE
        mock_hash.assert_called_once_with("whatever123")
        mock_create.assert_called_once_with("new@example.com", "new-hash")
