"""
tests/test_auth_dependencies.py
==================================
Tests de api.auth.dependencies.get_current_user — la tercera superficie de
is_active (ver docstring de api/routers/auth.py, sección "is_active — TRES
SUPERFICIES"). get_current_user ya consultaba la BD en cada petición y ya
comprobaba is_active antes de la tarea que cierra login/refresh; estos tests
documentan y fijan ese comportamiento preexistente para que una regresión
futura (p.ej. cachear el usuario y saltarse la consulta) no pase inadvertida.

Se llama a la función de la dependencia directamente (no vía TestClient):
get_current_user no depende de request/response, solo de las credenciales
Bearer ya parseadas por HTTPBearer, así que un test unitario es más simple
que montar un endpoint protegido de verdad.

Ejecutar:
  pytest data_pipeline/tests/test_auth_dependencies.py -v
"""

from __future__ import annotations

import os
import sys
from unittest.mock import patch

import jwt
import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.auth.dependencies import get_current_user
from api.auth.security import create_access_token


def _user(**overrides) -> dict:
    user = {
        "id": 1, "email": "test@example.com", "password_hash": "hashed",
        "is_active": True, "is_verified": True, "created_at": None,
    }
    user.update(overrides)
    return user


def _credentials(token: str) -> HTTPAuthorizationCredentials:
    return HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)


class TestGetCurrentUserDeactivatedAccount:

    def test_valid_token_of_deactivated_user_is_rejected(self):
        token = create_access_token(subject="1")
        with patch("api.auth.dependencies.get_user_by_id", return_value=_user(is_active=False)):
            with pytest.raises(HTTPException) as exc_info:
                get_current_user(credentials=_credentials(token))

        assert exc_info.value.status_code == 401

    def test_valid_token_of_active_user_is_accepted(self):
        token = create_access_token(subject="1")
        active_user = _user(is_active=True)
        with patch("api.auth.dependencies.get_user_by_id", return_value=active_user):
            result = get_current_user(credentials=_credentials(token))

        assert result == active_user
