"""
api/backtest_concurrency.py
=============================
Límite de ejecuciones simultáneas de POST /backtest/run.

BacktestEngine es CPU-bound: coste de transacción, cálculo fiscal (tramos
IRPF), TWR/MWR (brentq) y, para strategy_name='model_signal', la
reconstrucción completa de la matriz de inferencia
(_reconstruct_inference_X) más la predicción del modelo. Sin límite, N
backtests concurrentes podrían saturar la CPU del backend a la vez que el
reentreno mensual (scripts/monthly_retrain.py) o los jobs de la cola de
usuario (scripts/run_job_worker.py) — el mismo tipo de problema de memoria/
CPU compartida que motivó scripts/retrain_lock.py, pero en el eje de CPU en
vez de RAM y en el endpoint síncrono en vez de un job en background.

MECANISMO — replica el patrón de scripts/retrain_lock.py (léase antes de
tocar este fichero):

  - pg_try_advisory_lock(classid, objid), NO pg_try_advisory_xact_lock: el
    lock debe sobrevivir toda la ejecución del backtest (puede tardar
    varios segundos), más allá de cualquier commit/rollback individual que
    ocurra mientras tanto en otras conexiones.
  - Conexión DEDICADA, fuera de cualquier pool de SQLAlchemy: si la
    conexión física volviera al pool entre medias, Postgres podría
    reasignarla a otra petición y el lock desaparecería sin previo aviso.
  - Espacio de N objid (uno por slot de concurrencia, N=MAX_CONCURRENT_
    BACKTESTS): a diferencia de retrain_lock.py (un único slot exclusivo),
    aquí puede haber más de una ejecución simultánea permitida — se
    prueban los objid 1..N en orden y se toma el primero libre.

CLASSID PROPIO — 729002, distinto de RETRAIN_LOCK_CLASSID=729001
(scripts/retrain_lock.py). Un classid distinto no colisiona con otro
aunque ambos usen los mismos objid: (classid, objid) es la clave completa
del lock de 2 enteros. Cualquier otro subsistema que necesite un advisory
lock de 2 enteros debe elegir un classid distinto tanto a 729001 como a
729002. (El espacio de 2 enteros tampoco colisiona con el de 1 bigint que
usa api/jobs/queue.py::enqueue() vía pg_advisory_xact_lock(user_id) — ver
el docstring de scripts/retrain_lock.py y su test de regresión en
data_pipeline/tests/test_monthly_retrain_lock.py.)
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator, Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine

DB_URL = os.getenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/sp500")

BACKTEST_LOCK_CLASSID = 729002

MAX_CONCURRENT_BACKTESTS: int = int(os.getenv("MAX_CONCURRENT_BACKTESTS", "1"))

_engine: Engine = create_engine(DB_URL, pool_pre_ping=True)


@contextmanager
def try_acquire_slot() -> Iterator[Optional[Connection]]:
    """
    Intenta tomar uno de los MAX_CONCURRENT_BACKTESTS slots disponibles
    (objid 1..N sobre BACKTEST_LOCK_CLASSID).

    Yields la Connection dedicada que sostiene el lock si tuvo éxito, o
    None si los N slots están ocupados (llamador debe responder 429). La
    conexión se libera (unlock + close) automáticamente al salir del
    bloque `with`, incluso si el cuerpo lanza una excepción.

    Uso:
        with try_acquire_slot() as slot:
            if slot is None:
                raise HTTPException(429, ...)  # "busy"
            ...ejecutar el backtest...
    """
    conn = _engine.connect()
    acquired_objid: Optional[int] = None
    try:
        for objid in range(1, MAX_CONCURRENT_BACKTESTS + 1):
            got = conn.execute(
                text("SELECT pg_try_advisory_lock(:classid, :objid)"),
                {"classid": BACKTEST_LOCK_CLASSID, "objid": objid},
            ).scalar()
            if got:
                acquired_objid = objid
                break

        if acquired_objid is None:
            yield None
            return

        yield conn
    finally:
        if acquired_objid is not None:
            try:
                conn.execute(
                    text("SELECT pg_advisory_unlock(:classid, :objid)"),
                    {"classid": BACKTEST_LOCK_CLASSID, "objid": acquired_objid},
                )
            finally:
                conn.close()
        else:
            conn.close()
