"""
api/jobs/queue.py
===================
Cola de jobs FIFO genérica (tabla `jobs`, migración 032). Claim atómico
multi-worker vía `FOR UPDATE SKIP LOCKED`.

UBICACIÓN: api/jobs/ (no data_pipeline/jobs/) porque esta cola es
infraestructura de la capa API —está enlazada a `users` (api/auth) y sus
consumidores son endpoints FastAPI (Fase 3: /optimize y /retrain encolarán
aquí) y un worker standalone (scripts/run_job_worker.py)—, no lógica de
feature engineering / entrenamiento, que es lo que vive en data_pipeline/.
Sigue el mismo patrón de acceso que api/auth/db.py: SQLAlchemy engine +
`text()`, jsonb serializado con `json.dumps` y `CAST(:param AS jsonb)`
(precedente: data_pipeline/tasks/briefing.py).

Esta fase NO conecta /optimize ni /retrain a esta cola (Fase 3). Los
handlers que consumen esta cola en scripts/run_job_worker.py son dummies.
"""

from __future__ import annotations

import json
import os
from typing import Any, Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

DB_URL = os.getenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/sp500")

_engine: Engine = create_engine(DB_URL, pool_pre_ping=True)

VALID_KINDS = ("optimize", "retrain")

# Anti-DoS: jobs activos (queued+running) simultáneos por usuario. Configurable
# vía env var para tests/staging. Un job (optimize o retrain) satura 1-2
# cores (ver single-thread en run_job_worker.py), así que encolar varios en
# paralelo para el mismo usuario no acelera nada — se procesan en FIFO por
# un único worker a la vez — pero 1 resultaba demasiado restrictivo para un
# flujo normal de trabajo (varios optimize + su retrain correspondiente
# encolados de antemano); 5 da margen sin abrir la puerta a acumular una
# cola ilimitada.
MAX_ACTIVE_JOBS_PER_USER = int(os.getenv("MAX_ACTIVE_JOBS_PER_USER", "5"))

_ACTIVE_STATUSES = ("queued", "running")


class QueueLimitError(Exception):
    """El usuario ya tiene el máximo de jobs activos (queued/running) permitido."""


class UnverifiedUserError(Exception):
    """El usuario no tiene el email verificado (users.is_verified=false).

    Defensa en profundidad: los endpoints que encolan (hoy solo /retrain, ver
    api/routers/models.py) ya exigen Depends(get_verified_user) antes de
    llegar aquí, pero esta comprobación protege también a llamantes futuros
    que encolen sin pasar por ese router."""


def enqueue(user_id: int, kind: str, params: dict) -> int:
    """Encola un job nuevo. Devuelve el id asignado.

    Raises
    ------
    ValueError
        Si `kind` no es válido.
    UnverifiedUserError
        Si el usuario no tiene el email verificado — no se inserta la fila.
    QueueLimitError
        Si el usuario ya tiene MAX_ACTIVE_JOBS_PER_USER jobs activos
        (queued/running) — no se inserta la fila. El límite es por usuario,
        no global: otros usuarios pueden encolar sin verse afectados.
    """
    if kind not in VALID_KINDS:
        raise ValueError(f"kind inválido: {kind!r}. Debe ser uno de {VALID_KINDS}.")

    with _engine.begin() as conn:
        # Advisory lock keyed por user_id: serializa enqueue() concurrentes
        # del MISMO usuario (evita TOCTOU entre el COUNT y el INSERT) sin
        # bloquear a otros usuarios. Se libera solo al hacer commit/rollback
        # de esta transacción (pg_advisory_xact_lock).
        conn.execute(text("SELECT pg_advisory_xact_lock(:user_id)"), {"user_id": user_id})

        # Lectura por clave primaria, coste despreciable — ver UnverifiedUserError.
        is_verified = conn.execute(
            text("SELECT is_verified FROM users WHERE id = :user_id"),
            {"user_id": user_id},
        ).scalar_one_or_none()

        if not is_verified:
            raise UnverifiedUserError(
                f"user_id={user_id} no tiene el email verificado; no se puede encolar."
            )

        active = conn.execute(
            text(
                """
                SELECT COUNT(*) FROM jobs
                WHERE owner_user_id = :user_id AND status = ANY(:active_statuses)
                """
            ),
            {"user_id": user_id, "active_statuses": list(_ACTIVE_STATUSES)},
        ).scalar_one()

        if active >= MAX_ACTIVE_JOBS_PER_USER:
            raise QueueLimitError(
                f"user_id={user_id} ya tiene {active} job(s) activo(s) "
                f"(queued/running); el máximo permitido es {MAX_ACTIVE_JOBS_PER_USER}. "
                "Espera a que termine o falle antes de encolar otro."
            )

        row = conn.execute(
            text(
                """
                INSERT INTO jobs (owner_user_id, kind, params)
                VALUES (:user_id, :kind, CAST(:params AS jsonb))
                RETURNING id
                """
            ),
            {"user_id": user_id, "kind": kind, "params": json.dumps(params)},
        ).fetchone()

    return int(row[0])


def get_job(job_id: int) -> Optional[dict]:
    """Devuelve un job por id, o None si no existe. Solo lectura (no claim).

    Usado por handle_retrain (caso B) para validar el optimize_job_id
    referenciado antes de heredar sus best_params/DSR.
    """
    sql = text(
        """
        SELECT id, owner_user_id, kind, status, params, result, error_message,
               worker_id, heartbeat_at, created_at, started_at, finished_at
        FROM jobs
        WHERE id = :job_id
        """
    )
    with _engine.connect() as conn:
        row = conn.execute(sql, {"job_id": job_id}).mappings().first()
    return dict(row) if row else None


def claim_next(worker_id: str) -> Optional[dict]:
    """
    Reclama de forma atómica el job 'queued' más antiguo y lo pasa a 'running'.

    FOR UPDATE SKIP LOCKED garantiza que, con N workers ejecutando esta misma
    consulta en paralelo, cada fila candidata solo puede ser tomada por uno
    de ellos: los demás saltan las filas ya bloqueadas en vez de esperar o
    competir por la misma. Es una única sentencia (SELECT+UPDATE+RETURNING),
    así que la comprobación y la transición de estado son atómicas.
    """
    sql = text(
        """
        UPDATE jobs
        SET status = 'running',
            worker_id = :worker_id,
            started_at = now(),
            heartbeat_at = now()
        WHERE id = (
            SELECT id FROM jobs
            WHERE status = 'queued'
            ORDER BY created_at
            FOR UPDATE SKIP LOCKED
            LIMIT 1
        )
        RETURNING id, owner_user_id, kind, status, params, result, error_message,
                  worker_id, heartbeat_at, created_at, started_at, finished_at
        """
    )
    with _engine.begin() as conn:
        row = conn.execute(sql, {"worker_id": worker_id}).mappings().first()
    return dict(row) if row else None


def mark_running(job_id: int, worker_id: str) -> None:
    """Transición manual a 'running' (claim_next ya hace esto atómicamente;
    se expone por separado para transiciones explícitas fuera del claim)."""
    sql = text(
        """
        UPDATE jobs
        SET status = 'running', worker_id = :worker_id,
            started_at = now(), heartbeat_at = now()
        WHERE id = :job_id
        """
    )
    with _engine.begin() as conn:
        conn.execute(sql, {"job_id": job_id, "worker_id": worker_id})


def mark_done(job_id: int, result: dict) -> None:
    sql = text(
        """
        UPDATE jobs
        SET status = 'done', result = CAST(:result AS jsonb), finished_at = now()
        WHERE id = :job_id
        """
    )
    with _engine.begin() as conn:
        conn.execute(sql, {"job_id": job_id, "result": json.dumps(result)})


def mark_failed(job_id: int, error_message: str) -> None:
    sql = text(
        """
        UPDATE jobs
        SET status = 'failed', error_message = :error_message, finished_at = now()
        WHERE id = :job_id
        """
    )
    with _engine.begin() as conn:
        conn.execute(sql, {"job_id": job_id, "error_message": error_message})


def mark_cancelled(job_id: int) -> None:
    sql = text(
        """
        UPDATE jobs
        SET status = 'cancelled', finished_at = now()
        WHERE id = :job_id
        """
    )
    with _engine.begin() as conn:
        conn.execute(sql, {"job_id": job_id})


def request_cancel(job_id: int, owner_user_id: int) -> None:
    """Marca cancel_requested=true en un job 'running' propio (migración 039).

    El endpoint que llama a esto ya valida ownership y status en Python
    antes de invocar esta función; el WHERE owner_user_id aquí es defensa
    en profundidad, no la única comprobación. No cambia `status` — solo el
    worker, al comprobar el flag en su próximo checkpoint, lo pasa a
    'cancelled' (ver scripts/run_job_worker.py).
    """
    sql = text(
        """
        UPDATE jobs
        SET cancel_requested = true
        WHERE id = :job_id AND owner_user_id = :owner_user_id
        """
    )
    with _engine.begin() as conn:
        conn.execute(sql, {"job_id": job_id, "owner_user_id": owner_user_id})


def heartbeat(job_id: int, worker_id: str) -> None:
    """Actualiza heartbeat_at=now() para un job en curso. No-op si el job
    ya no pertenece a ese worker (p.ej. fue recuperado por requeue_stale)."""
    sql = text(
        """
        UPDATE jobs
        SET heartbeat_at = now()
        WHERE id = :job_id AND worker_id = :worker_id AND status = 'running'
        """
    )
    with _engine.begin() as conn:
        conn.execute(sql, {"job_id": job_id, "worker_id": worker_id})


def list_jobs_for_user(user_id: int) -> list[dict]:
    """Jobs de un usuario, más recientes primero. Para el futuro endpoint de listado."""
    sql = text(
        """
        SELECT id, owner_user_id, kind, status, params, result, error_message,
               worker_id, heartbeat_at, created_at, started_at, finished_at
        FROM jobs
        WHERE owner_user_id = :user_id
        ORDER BY created_at DESC
        """
    )
    with _engine.connect() as conn:
        rows = conn.execute(sql, {"user_id": user_id}).mappings().all()
    return [dict(r) for r in rows]


def requeue_stale(timeout_seconds: int) -> list[int]:
    """
    Devuelve a 'queued' los jobs 'running' cuyo heartbeat_at lleva más de
    `timeout_seconds` sin actualizarse (worker caído/colgado). Devuelve los
    ids recuperados.
    """
    sql = text(
        """
        UPDATE jobs
        SET status = 'queued', worker_id = NULL, started_at = NULL, heartbeat_at = NULL
        WHERE status = 'running'
          AND heartbeat_at < now() - make_interval(secs => :timeout_seconds)
        RETURNING id
        """
    )
    with _engine.begin() as conn:
        rows = conn.execute(sql, {"timeout_seconds": timeout_seconds}).fetchall()
    return [int(r[0]) for r in rows]
