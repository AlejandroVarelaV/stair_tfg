"""
data_pipeline/tests/test_monthly_retrain_lock.py
===================================================
Prueba de la exclusión mutua entre scripts/monthly_retrain.py (reentreno
mensual de los 80 modelos públicos) y scripts/run_job_worker.py (cola de
jobs de usuario), especificada en el bloque C de la Fase 0.

Cubre:
  - Regresión de C2: pg_advisory_lock(classid, objid) (2 enteros) vive en un
    espacio de claves distinto al de pg_advisory_lock(bigint) (1 entero) —
    la forma que ya usa api/jobs/queue.py::enqueue() con user_id como clave.
    Si compartieran espacio, un id de usuario que coincidiera numéricamente
    con RETRAIN_LOCK_CLASSID bloquearía el enqueue de ese usuario (o el
    reentreno) por accidente.
  - Prueba de aceptación de C: con el lock tomado (simulando el reentreno
    mensual en curso), un job encolado se queda 'queued' sin tocar — nunca
    'failed' — y se ejecuta hasta 'done' en cuanto el lock se libera.

Requiere un Postgres real en DATABASE_URL (ver conftest.py: default
"postgresql:///market_data" para desarrollo local). Si no hay conexión,
los tests se omiten (pytest.skip) en vez de fallar — mismo patrón que
test_shap.py::TestApiIntegration.db_txn.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, text


def _db_engine():
    db_url = os.environ.get("DATABASE_URL", "postgresql:///market_data")
    try:
        engine = create_engine(db_url, pool_pre_ping=True)
        with engine.connect() as probe:
            probe.execute(text("SELECT 1"))
        return engine
    except Exception as exc:  # pragma: no cover - depende del entorno
        pytest.skip(f"No se puede conectar a la BD de test: {exc}")


@pytest.fixture
def db_engine():
    engine = _db_engine()
    yield engine
    engine.dispose()


# ============================================================================ #
# C2 — espacio de claves de 2 enteros separado del de 1 bigint                  #
# ============================================================================ #


class TestAdvisoryLockKeyspaceSeparation:
    def test_two_int_lock_does_not_collide_with_same_numeric_bigint_lock(self, db_engine):
        """
        Prueba cruzada de sesiones (no basta con la misma conexión: los
        advisory locks de sesión son reentrantes dentro de una misma
        conexión, así que reutilizar una sola conexión daría un falso
        positivo). Sesión A toma el lock de 1 bigint con el mismo número
        que RETRAIN_LOCK_CLASSID; sesión B no puede tomar ESE lock (hay
        contención real), pero sí puede tomar el lock de 2 enteros
        (RETRAIN_LOCK_CLASSID, RETRAIN_LOCK_OBJID) — prueba de que no
        colisionan.
        """
        from scripts.retrain_lock import RETRAIN_LOCK_CLASSID, RETRAIN_LOCK_OBJID

        conn_a = db_engine.connect()
        conn_b = db_engine.connect()
        try:
            a1 = conn_a.execute(
                text("SELECT pg_try_advisory_lock(:n)"), {"n": RETRAIN_LOCK_CLASSID}
            ).scalar()
            assert a1 is True

            b1 = conn_b.execute(
                text("SELECT pg_try_advisory_lock(:n)"), {"n": RETRAIN_LOCK_CLASSID}
            ).scalar()
            assert b1 is False, (
                "Contención esperada: A ya tiene el lock de 1 bigint con ese número."
            )

            b2 = conn_b.execute(
                text("SELECT pg_try_advisory_lock(:c, :o)"),
                {"c": RETRAIN_LOCK_CLASSID, "o": RETRAIN_LOCK_OBJID},
            ).scalar()
            assert b2 is True, (
                "El lock de 2 enteros (classid, objid) no debería colisionar "
                "con el lock de 1 bigint que usa el mismo número — si esta "
                "aserción falla, RETRAIN_LOCK_CLASSID comparte espacio de "
                "claves con pg_advisory_xact_lock(user_id) de queue.py."
            )
            conn_b.execute(
                text("SELECT pg_advisory_unlock(:c, :o)"),
                {"c": RETRAIN_LOCK_CLASSID, "o": RETRAIN_LOCK_OBJID},
            )
        finally:
            conn_a.execute(text("SELECT pg_advisory_unlock(:n)"), {"n": RETRAIN_LOCK_CLASSID})
            conn_a.close()
            conn_b.close()


# ============================================================================ #
# C — worker respeta el lock: job en cola nunca se marca failed                 #
# ============================================================================ #


def _insert_queued_retrain_job(engine, owner_user_id: int = 1) -> int:
    with engine.begin() as conn:
        row = conn.execute(
            text(
                "INSERT INTO jobs (owner_user_id, kind, params) "
                "VALUES (:uid, 'retrain', '{}'::jsonb) RETURNING id"
            ),
            {"uid": owner_user_id},
        ).fetchone()
    return int(row[0])


def _job_status(engine, job_id: int) -> str:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT status FROM jobs WHERE id = :id"), {"id": job_id}
        ).scalar_one()


def _delete_job(engine, job_id: int) -> None:
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM jobs WHERE id = :id"), {"id": job_id})


class TestWorkerRespectsRetrainLock:
    """
    Ejercita el código real de scripts/run_job_worker.py::_poll_once — no
    una reimplementación — para probar la exclusión mutua de extremo a
    extremo contra un Postgres real.
    """

    def test_job_stays_queued_while_lock_held_then_runs_after_release(self, db_engine):
        """
        claim_next() reclama el 'queued' más antiguo de TODA la tabla `jobs`
        (compartida con el resto de la suite) — si otro test dejó un job
        colgado, sería el primero en salir, no el nuestro. Se drena esa cola
        (con handlers stub, sin ML real) hasta ver salir específicamente
        nuestro job_id, en vez de asumir que _poll_once() lo devuelve en el
        primer intento — así el test es correcto tanto en aislamiento como
        dentro de la suite completa.
        """
        from scripts.retrain_lock import release, try_acquire
        from scripts.run_job_worker import _poll_once

        job_id = _insert_queued_retrain_job(db_engine)
        retrain_conn = db_engine.connect()
        worker_conn = db_engine.connect()
        try:
            # "monthly_retrain.py" sostiene el lock (conexión dedicada, como en producción)
            assert try_acquire(retrain_conn) is True

            # El worker sondea varias veces: nunca debe reclamar el job mientras
            # el lock está contendido.
            for _ in range(3):
                assert _poll_once(worker_conn, "test-worker") is None

            assert _job_status(db_engine, job_id) == "queued", (
                "El job no debía tocarse (ni pasar por 'running') mientras "
                "el reentreno mensual sostenía el lock."
            )

            # El reentreno mensual termina y libera el lock.
            release(retrain_conn)

            # Stubs de handlers: no queremos disparar ML real desde este test,
            # ni para nuestro job ni para uno ajeno que pudiera estar delante
            # en la cola FIFO compartida.
            stub_handlers = {
                "retrain": lambda job, worker_id: {"ok": True},
                "optimize": lambda job, worker_id: {"ok": True},
            }
            with patch.dict("scripts.run_job_worker.HANDLERS", stub_handlers):
                processed = None
                for _ in range(50):  # cota generosa frente a jobs ajenos colgados
                    processed = _poll_once(worker_conn, "test-worker")
                    if processed is not None and processed["id"] == job_id:
                        break
                    if processed is None:
                        break  # cola vacía y no era el nuestro: no debería pasar

            assert processed is not None and processed["id"] == job_id, (
                "Tras liberar el lock, el worker debía reclamar y procesar "
                f"nuestro job_id={job_id} (drenando antes cualquier job ajeno "
                "más antiguo en la cola compartida)."
            )
            assert _job_status(db_engine, job_id) == "done", (
                "El job debía completarse (nunca 'failed') tras liberar el lock."
            )
        finally:
            worker_conn.close()
            retrain_conn.close()
            _delete_job(db_engine, job_id)
