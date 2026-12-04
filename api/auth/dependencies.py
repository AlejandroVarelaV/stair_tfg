"""
api/auth/dependencies.py
=========================
Dependencia FastAPI para proteger endpoints con JWT (header
`Authorization: Bearer <token>`).
"""

from __future__ import annotations

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from api.auth.db import get_user_by_id
from api.auth.security import decode_access_token

_bearer_scheme = HTTPBearer(auto_error=True)

_CREDENTIALS_EXCEPTION = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Credenciales inválidas o expiradas.",
    headers={"WWW-Authenticate": "Bearer"},
)


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(_bearer_scheme),
) -> dict:
    token = credentials.credentials
    try:
        payload = decode_access_token(token)
    except jwt.PyJWTError:
        raise _CREDENTIALS_EXCEPTION

    user_id = payload.get("sub")
    if user_id is None:
        raise _CREDENTIALS_EXCEPTION

    user = get_user_by_id(int(user_id))
    if user is None or not user["is_active"]:
        raise _CREDENTIALS_EXCEPTION

    return user


def get_verified_user(current_user: dict = Depends(get_current_user)) -> dict:
    """Igual que get_current_user, pero además exige email verificado.

    Solo para endpoints de cómputo (/optimize, /retrain — ver
    api/routers/optimization.py y api/routers/models.py). NO se aplica a
    status, historial o cancelación de jobs ya lanzados: el usuario conserva
    el control de un job propio pase lo que pase con su estado de
    verificación.

    El detail estructurado (no un string) es obligatorio: el frontend
    necesita distinguir este 403 de cualquier otro para poder mostrar la
    pantalla de verificación en vez de un error genérico.
    """
    if not current_user["is_verified"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error": "email_not_verified",
                "message": "Verifica tu email para poder lanzar esta operación.",
            },
        )
    return current_user
