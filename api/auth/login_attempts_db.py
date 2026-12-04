"""
api/auth/login_attempts_db.py
==============================
Acceso a la tabla `login_attempts` (migración 045_login_attempts.sql):
freno de fuerza bruta en POST /login. SQL crudo vía SQLAlchemy, mismo
patrón que api/auth/verification_db.py.

A diferencia de email_verification_codes y password_reset_codes, esta
tabla NO cuelga de users por FK: hay que contar intentos también contra
emails que pueden no existir (ver docstring de api/routers/auth.py). La
clave de todo lo de aquí es email_hash — HMAC-SHA256 de
api/auth/security.py:hash_login_attempt_email —, nunca el email en claro
de alguien que puede no estar registrado.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from api.auth.security import LOGIN_FAILURE_WINDOW_MINUTES

DB_URL = os.getenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/sp500")

_engine: Engine = create_engine(DB_URL, pool_pre_ping=True)

# Purga por antigüedad, no por número de filas -- ver docstring del módulo
# de api/routers/auth.py: si se purgara al superar N filas, sería el propio
# atacante quien decide cuándo se dispara la limpieza, y podría usarla para
# borrar justo los contadores que le estorban.
_PURGE_OLDER_THAN_HOURS = 24


def count_recent_failures(email_hash: str) -> int:
    """Fallos de `email_hash` en los últimos LOGIN_FAILURE_WINDOW_MINUTES
    minutos -- el contador que decide si /login responde 429."""
    with _engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT count(*) AS n FROM login_attempts "
                "WHERE email_hash = :email_hash "
                "AND attempted_at > now() - make_interval(mins => :window_minutes)"
            ),
            {"email_hash": email_hash, "window_minutes": LOGIN_FAILURE_WINDOW_MINUTES},
        ).mappings().first()
    return row["n"]


def record_failure(email_hash: str) -> None:
    """Inserta el fallo y purga, en la MISMA transacción, las filas de más
    de _PURGE_OLDER_THAN_HOURS horas -- así la tabla se mantiene acotada sin
    proceso aparte, y el trabajo de purga es proporcional a lo que ya se
    está escribiendo (ver docstring del módulo de api/routers/auth.py)."""
    with _engine.begin() as conn:
        conn.execute(
            text("INSERT INTO login_attempts (email_hash) VALUES (:email_hash)"),
            {"email_hash": email_hash},
        )
        conn.execute(
            text(
                "DELETE FROM login_attempts "
                "WHERE attempted_at < now() - make_interval(hours => :hours)"
            ),
            {"hours": _PURGE_OLDER_THAN_HOURS},
        )


def clear_failures(email_hash: str) -> None:
    """Borra los fallos de `email_hash` -- se llama tras un login correcto,
    para que un acierto no deje el contador "medio lleno" esperando a
    expirar solo."""
    with _engine.begin() as conn:
        conn.execute(
            text("DELETE FROM login_attempts WHERE email_hash = :email_hash"),
            {"email_hash": email_hash},
        )


def oldest_failure_at(email_hash: str) -> Optional[datetime]:
    """`attempted_at` del fallo más antiguo DENTRO de la ventana vigente --
    no el más antiguo de toda la tabla -- para que el Retry-After de /login
    cuente hasta que ese fallo salga de la ventana, no hasta que caduque
    toda la tabla."""
    with _engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT min(attempted_at) AS oldest FROM login_attempts "
                "WHERE email_hash = :email_hash "
                "AND attempted_at > now() - make_interval(mins => :window_minutes)"
            ),
            {"email_hash": email_hash, "window_minutes": LOGIN_FAILURE_WINDOW_MINUTES},
        ).mappings().first()
    return row["oldest"]
