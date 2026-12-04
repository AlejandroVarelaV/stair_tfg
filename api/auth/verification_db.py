"""
api/auth/verification_db.py
==============================
Acceso a la tabla `email_verification_codes` (migración
043_email_verification_codes.sql). SQL crudo vía SQLAlchemy, siguiendo el
mismo patrón que api/auth/reset_db.py.

El código en claro nunca se persiste ni se loguea — solo su hash (ver
api/auth/security.py:hash_verification_code). El texto en claro solo existe
de paso, en el valor de retorno de create_code(), para poder enviarlo por
email.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine

from api.auth.security import (
    EMAIL_VERIFICATION_TTL_MINUTES,
    generate_verification_code,
    hash_verification_code,
)

DB_URL = os.getenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/sp500")

_engine: Engine = create_engine(DB_URL, pool_pre_ping=True)

_COLUMNS = (
    "id, user_id, code_hash, issued_at, expires_at, used_at, "
    "invalidated_at, attempts"
)


def create_code(user_id: int) -> tuple[str, dict]:
    """Invalida los códigos vivos previos de user_id y crea uno nuevo, en la
    misma transacción — un usuario tiene como mucho un código vivo a la vez.
    Devuelve (codigo_en_claro, fila): el texto en claro es la única vez que
    existe fuera del email enviado."""
    code = generate_verification_code()
    code_hash = hash_verification_code(code)
    expires_at = datetime.now(timezone.utc) + timedelta(minutes=EMAIL_VERIFICATION_TTL_MINUTES)

    with _engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE email_verification_codes SET invalidated_at = now() "
                "WHERE user_id = :user_id AND used_at IS NULL AND invalidated_at IS NULL"
            ),
            {"user_id": user_id},
        )
        row = conn.execute(
            text(
                f"""
                INSERT INTO email_verification_codes (user_id, code_hash, expires_at)
                VALUES (:user_id, :code_hash, :expires_at)
                RETURNING {_COLUMNS}
                """
            ),
            {"user_id": user_id, "code_hash": code_hash, "expires_at": expires_at},
        ).mappings().first()

    return code, dict(row)


def get_active_by_user(user_id: int) -> Optional[dict]:
    with _engine.connect() as conn:
        row = conn.execute(
            text(
                f"SELECT {_COLUMNS} FROM email_verification_codes "
                "WHERE user_id = :user_id AND used_at IS NULL AND invalidated_at IS NULL"
            ),
            {"user_id": user_id},
        ).mappings().first()
    return dict(row) if row else None


def increment_attempts(code_id: int) -> int:
    """Incrementa attempts y devuelve el contador ya incrementado."""
    with _engine.begin() as conn:
        row = conn.execute(
            text(
                "UPDATE email_verification_codes SET attempts = attempts + 1 "
                "WHERE id = :code_id RETURNING attempts"
            ),
            {"code_id": code_id},
        ).mappings().first()
    return row["attempts"]


def invalidate(code_id: int) -> None:
    with _engine.begin() as conn:
        conn.execute(
            text("UPDATE email_verification_codes SET invalidated_at = now() WHERE id = :code_id"),
            {"code_id": code_id},
        )


def mark_used(code_id: int, conn: Optional[Connection] = None) -> None:
    """`conn` opcional: si se pasa una conexión ya abierta (en transacción),
    la reutiliza sin hacer commit propio — para que el llamante pueda
    componerla con otra escritura (p.ej. verificar al usuario) en la misma
    transacción. Sin `conn`, se comporta como antes (transacción propia)."""
    stmt = text("UPDATE email_verification_codes SET used_at = now() WHERE id = :code_id")
    if conn is not None:
        conn.execute(stmt, {"code_id": code_id})
        return
    with _engine.begin() as owned_conn:
        owned_conn.execute(stmt, {"code_id": code_id})


def count_issued_last_hour(user_id: int) -> int:
    with _engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT count(*) AS n FROM email_verification_codes "
                "WHERE user_id = :user_id AND issued_at > now() - interval '1 hour'"
            ),
            {"user_id": user_id},
        ).mappings().first()
    return row["n"]
