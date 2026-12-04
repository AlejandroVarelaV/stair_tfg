"""
api/auth/db.py
===============
Acceso a la tabla `users` (migración 031_users.sql). SQL crudo vía SQLAlchemy,
siguiendo el mismo patrón que api/routers/data.py (create_engine + DB_URL).
"""

from __future__ import annotations

import os
from typing import Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine

DB_URL = os.getenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/sp500")

_engine: Engine = create_engine(DB_URL, pool_pre_ping=True)


def get_user_by_email(email: str) -> Optional[dict]:
    with _engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT id, email, password_hash, is_active, is_verified, created_at "
                "FROM users WHERE email = :email"
            ),
            {"email": email},
        ).mappings().first()
    return dict(row) if row else None


def get_user_by_id(user_id: int) -> Optional[dict]:
    with _engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT id, email, password_hash, is_active, is_verified, created_at "
                "FROM users WHERE id = :user_id"
            ),
            {"user_id": user_id},
        ).mappings().first()
    return dict(row) if row else None


def create_user(email: str, password_hash: str) -> dict:
    with _engine.begin() as conn:
        row = conn.execute(
            text(
                "INSERT INTO users (email, password_hash) VALUES (:email, :password_hash) "
                "RETURNING id, email, password_hash, is_active, is_verified, created_at"
            ),
            {"email": email, "password_hash": password_hash},
        ).mappings().first()
    return dict(row)


def update_password(user_id: int, password_hash: str) -> None:
    with _engine.begin() as conn:
        conn.execute(
            text("UPDATE users SET password_hash = :password_hash WHERE id = :user_id"),
            {"password_hash": password_hash, "user_id": user_id},
        )


def claim_register_notice_slot(user_id: int) -> bool:
    """Reclama, de forma atómica, el derecho a enviar el aviso de
    pre-secuestro de cuenta (ver api/email/templates.py y
    api/routers/auth.py::register). Devuelve True y actualiza
    last_register_notice_at a NOW() solo si esa columna era NULL o tenía
    más de una hora; en caso contrario no escribe nada y devuelve False.

    El UPDATE condicional en una sola sentencia (en vez de un SELECT seguido
    de un UPDATE) evita una carrera entre dos registros concurrentes contra
    el mismo email: con SELECT+UPDATE separados, dos peticiones podrían leer
    ambas "hace más de una hora" antes de que ninguna escriba, y enviar dos
    avisos."""
    with _engine.begin() as conn:
        row = conn.execute(
            text(
                "UPDATE users SET last_register_notice_at = now() "
                "WHERE id = :user_id "
                "AND (last_register_notice_at IS NULL "
                "OR last_register_notice_at < now() - interval '1 hour') "
                "RETURNING id"
            ),
            {"user_id": user_id},
        ).first()
    return row is not None


def set_verified(user_id: int, conn: Optional[Connection] = None) -> None:
    """`conn` opcional: si se pasa una conexión ya abierta (en transacción),
    la reutiliza sin hacer commit propio — usado por POST /verify-email/confirm
    (api/routers/auth.py) para que este UPDATE y verification_db.mark_used()
    ocurran en la misma transacción: si el proceso muriera entre medias, el
    código no debe quedar "usado" sin que la cuenta llegara a verificarse.
    Sin `conn`, se comporta como una escritura autocontenida normal."""
    stmt = text("UPDATE users SET is_verified = true WHERE id = :user_id")
    if conn is not None:
        conn.execute(stmt, {"user_id": user_id})
        return
    with _engine.begin() as owned_conn:
        owned_conn.execute(stmt, {"user_id": user_id})
