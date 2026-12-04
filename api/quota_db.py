"""
api/quota_db.py
================
Cuota diaria por usuario y endpoint (migración 046_endpoint_quota.sql).

Usada por POST /backtest/run y POST /analysis/backtest-summary (ver
api/routers/backtest.py y api/routers/analysis.py): ambos son endpoints
costosos (carga de modelo + inferencia sobre toda la matriz de features, o
una llamada de pago a la API de Groq) protegidos solo por autenticación —
sin un límite adicional, un usuario autenticado (incluso verificado, sin
mala intención) podría agotar CPU del backend o la cuota de un tercero
repitiendo la llamada en bucle.

RESERVA ATÓMICA: la fila (user_id, endpoint, quota_date) se crea o
incrementa con un único INSERT ... ON CONFLICT DO UPDATE ... WHERE
count < :limit RETURNING count — misma sentencia bajo cualquier nivel de
concurrencia, sin SELECT-then-UPDATE (que sería vulnerable a una carrera
TOCTOU entre dos requests del mismo usuario). Que la sentencia no devuelva
fila (RETURNING vacío) es la señal de "cuota agotada" — ver reserve().

QUOTA_DATE ES SIEMPRE UTC: se calcula en Python con datetime.now(timezone.
utc).date(), no con CURRENT_DATE de Postgres (que depende del TZ de la
sesión/servidor) — así el corte de medianoche es el mismo
independientemente de dónde corra el backend o cómo esté configurado el
TZ de la conexión. seconds_until_midnight_utc() usa el mismo reloj para
que el Retry-After del 429 sea coherente con cuándo la cuota realmente
se resetea.
"""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

DB_URL = os.getenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/sp500")

_engine: Engine = create_engine(DB_URL, pool_pre_ping=True)

# Purga por antigüedad, no por número de filas — mismo motivo que
# login_attempts (api/auth/login_attempts_db.py): si se purgara al superar
# N filas, el propio volumen de tráfico decidiría cuándo se dispara la
# limpieza. Se ejecuta en la MISMA transacción que cada reserva.
_PURGE_OLDER_THAN_DAYS = 7


def today_utc() -> date:
    """Fecha UTC actual — única fuente de verdad para quota_date en todo
    este módulo (reserve() y seconds_until_midnight_utc() la comparten)."""
    return datetime.now(timezone.utc).date()


def reserve(user_id: int, endpoint: str, limit: int) -> bool:
    """
    Reserva atómicamente un uso de `endpoint` para `user_id` en el día UTC
    actual.

    Devuelve True si la reserva tuvo éxito (cuota disponible tras esta
    llamada), False si la cuota diaria ya estaba agotada (>= limit) — en
    ese caso NO se incrementa el contador.

    Purga, en la MISMA transacción, las filas de más de
    _PURGE_OLDER_THAN_DAYS días — la tabla se mantiene acotada sin proceso
    de limpieza aparte, igual que login_attempts.
    """
    quota_date = today_utc()
    with _engine.begin() as conn:
        row = conn.execute(
            text(
                """
                INSERT INTO endpoint_quota (user_id, endpoint, quota_date, count)
                VALUES (:user_id, :endpoint, :quota_date, 1)
                ON CONFLICT (user_id, endpoint, quota_date)
                DO UPDATE SET count = endpoint_quota.count + 1
                WHERE endpoint_quota.count < :limit
                RETURNING count
                """
            ),
            {
                "user_id":    user_id,
                "endpoint":   endpoint,
                "quota_date": quota_date,
                "limit":      limit,
            },
        ).fetchone()

        conn.execute(
            text("DELETE FROM endpoint_quota WHERE quota_date < :cutoff"),
            {"cutoff": quota_date - timedelta(days=_PURGE_OLDER_THAN_DAYS)},
        )

    return row is not None


def release(user_id: int, endpoint: str) -> None:
    """
    Devuelve una unidad de cuota reservada tras un fallo 5xx en la
    ejecución (item 7, tanda backend 2): si `reserve()` tuvo éxito pero la
    petición terminó en error del SERVIDOR (no del cliente -- un 4xx sí
    consume cuota, es un uso real que el usuario ya hizo), no es justo que
    ese intento fallido cuente contra el límite diario del usuario.

    UPDATE simple (no INSERT ... ON CONFLICT: la fila ya existe porque
    reserve() la creó/incrementó antes) que nunca baja de 0 -- protege
    contra una doble liberación accidental o una carrera con otra reserva
    concurrente que ya haya vuelto a incrementar el contador.
    """
    quota_date = today_utc()
    with _engine.begin() as conn:
        conn.execute(
            text(
                """
                UPDATE endpoint_quota
                SET count = GREATEST(count - 1, 0)
                WHERE user_id = :user_id AND endpoint = :endpoint
                  AND quota_date = :quota_date
                """
            ),
            {"user_id": user_id, "endpoint": endpoint, "quota_date": quota_date},
        )


def seconds_until_midnight_utc() -> int:
    """Segundos desde ahora (UTC) hasta la próxima medianoche UTC — usado
    como Retry-After del 429 por cuota diaria agotada."""
    now = datetime.now(timezone.utc)
    tomorrow_midnight = datetime.combine(
        now.date() + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc
    )
    return max(1, int((tomorrow_midnight - now).total_seconds()))
