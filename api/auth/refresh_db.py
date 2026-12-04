"""
api/auth/refresh_db.py
========================
Acceso a la tabla `refresh_tokens` (migración 038_refresh_tokens.sql). SQL
crudo vía SQLAlchemy, siguiendo el mismo patrón que api/auth/db.py.

Nunca se persiste ni se loguea el token en claro — solo su hash (ver
api/auth/security.py:hash_refresh_token). El texto en claro solo existe de
paso, en el valor de retorno de create_refresh_token()/rotate(), para poder
mandarlo en la cookie.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from api.auth.security import (
    REFRESH_EXPIRE_DAYS,
    generate_refresh_token,
    hash_refresh_token,
)

DB_URL = os.getenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/sp500")

_engine: Engine = create_engine(DB_URL, pool_pre_ping=True)

_COLUMNS = (
    "id, user_id, token_hash, family_id, issued_at, expires_at, "
    "revoked_at, replaced_by, user_agent, ip"
)


def create_refresh_token(
    user_id: int,
    family_id: Optional[uuid.UUID] = None,
    user_agent: Optional[str] = None,
    ip: Optional[str] = None,
) -> tuple[str, dict]:
    """Crea un refresh token nuevo. family_id=None => sesión nueva (uuid4
    generado aquí). Devuelve (token_en_claro, fila) — el texto en claro es
    la única vez que existe fuera de la cookie del cliente."""
    token = generate_refresh_token()
    token_hash = hash_refresh_token(token)
    fam = family_id or uuid.uuid4()
    expires_at = datetime.now(timezone.utc) + timedelta(days=REFRESH_EXPIRE_DAYS)

    with _engine.begin() as conn:
        row = conn.execute(
            text(
                f"""
                INSERT INTO refresh_tokens
                    (user_id, token_hash, family_id, expires_at, user_agent, ip)
                VALUES
                    (:user_id, :token_hash, :family_id, :expires_at, :user_agent, :ip)
                RETURNING {_COLUMNS}
                """
            ),
            {
                "user_id":    user_id,
                "token_hash": token_hash,
                "family_id":  str(fam),
                "expires_at": expires_at,
                "user_agent": user_agent,
                "ip":         ip,
            },
        ).mappings().first()
    return token, dict(row)


def get_by_hash(token_hash: str) -> Optional[dict]:
    with _engine.connect() as conn:
        row = conn.execute(
            text(f"SELECT {_COLUMNS} FROM refresh_tokens WHERE token_hash = :h"),
            {"h": token_hash},
        ).mappings().first()
    return dict(row) if row else None


def rotate(
    old_row: dict,
    user_agent: Optional[str] = None,
    ip: Optional[str] = None,
) -> tuple[str, dict]:
    """Rota old_row: crea un token nuevo en la MISMA family_id que old_row,
    y marca old_row como revoked_at=now() + replaced_by=<id del nuevo>. Una
    sola transacción: si algo falla a mitad, no queda ni el nuevo huérfano
    ni el viejo revocado sin sucesor."""
    token = generate_refresh_token()
    token_hash = hash_refresh_token(token)
    expires_at = datetime.now(timezone.utc) + timedelta(days=REFRESH_EXPIRE_DAYS)

    with _engine.begin() as conn:
        new_row = conn.execute(
            text(
                f"""
                INSERT INTO refresh_tokens
                    (user_id, token_hash, family_id, expires_at, user_agent, ip)
                VALUES
                    (:user_id, :token_hash, :family_id, :expires_at, :user_agent, :ip)
                RETURNING {_COLUMNS}
                """
            ),
            {
                "user_id":    old_row["user_id"],
                "token_hash": token_hash,
                "family_id":  str(old_row["family_id"]),
                "expires_at": expires_at,
                "user_agent": user_agent,
                "ip":         ip,
            },
        ).mappings().first()

        conn.execute(
            text(
                "UPDATE refresh_tokens SET revoked_at = now(), replaced_by = :new_id "
                "WHERE id = :old_id"
            ),
            {"new_id": new_row["id"], "old_id": old_row["id"]},
        )

    return token, dict(new_row)


def revoke_family(family_id) -> int:
    """Revoca (revoked_at=now()) todas las filas vivas de una familia.
    Devuelve cuántas filas revocó."""
    with _engine.begin() as conn:
        result = conn.execute(
            text(
                "UPDATE refresh_tokens SET revoked_at = now() "
                "WHERE family_id = :fid AND revoked_at IS NULL"
            ),
            {"fid": str(family_id)},
        )
        return result.rowcount


def revoke_all_for_user(user_id: int) -> int:
    """Revoca todas las familias vivas de un usuario, sin importar la
    family_id — se usa al confirmar un reset de contraseña, donde toda
    sesión abierta debe morir independientemente de en qué dispositivo se
    inició. Devuelve cuántas filas revocó."""
    with _engine.begin() as conn:
        result = conn.execute(
            text(
                "UPDATE refresh_tokens SET revoked_at = now() "
                "WHERE user_id = :user_id AND revoked_at IS NULL"
            ),
            {"user_id": user_id},
        )
        return result.rowcount
