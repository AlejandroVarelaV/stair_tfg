"""
scripts/retrain_lock.py
========================
Advisory lock compartido entre scripts/monthly_retrain.py (reentreno mensual
de los 80 modelos públicos) y scripts/run_job_worker.py (cola de jobs de
usuario), para exclusión mutua en memoria: con 2.8 GB disponibles en el
droplet y picos medidos de 744 MB solo para los modelos secuenciales, un
reentreno de los 80 slots corriendo en paralelo con un job LSTM/GRU de
usuario es un OOM.

FORMA DE DOS ENTEROS, NO DE UN BIGINT:
  api/jobs/queue.py ya usa pg_advisory_xact_lock(user_id) — la forma de un
  solo bigint, con ids de usuario como clave. Si este lock reutilizara esa
  forma, compartiría el espacio de claves de esos ids: una colisión numérica
  entre RETRAIN_LOCK_ID y un id de usuario real bloquearía el reentreno o el
  enqueue de ese usuario por accidente. pg_advisory_lock(classid, objid) vive
  en un espacio de claves separado del de un solo bigint, así que no hay
  colisión posible con los locks por-usuario de queue.py.

SESIÓN, NO TRANSACCIÓN — Y CONEXIÓN DEDICADA:
  Se usan pg_try_advisory_lock / pg_advisory_unlock (no la variante _xact_).
  El lock debe sobrevivir horas de entrenamiento, más allá de cualquier
  commit/rollback individual: la variante _xact_lock se liberaría en el
  primer COMMIT de cualquier transacción en esa conexión, dejando el
  reentreno desprotegido sin que nadie se entere — el fallo se manifestaría
  como OOM más tarde, no como error inmediato.
  Por el mismo motivo, la conexión que sostiene el lock debe ser DEDICADA
  y vivir fuera de cualquier pool de SQLAlchemy: si esa conexión física
  vuelve al pool entre medias (p.ej. dentro de un `with engine.begin()`),
  Postgres puede reasignarla a otra petición y el lock de sesión desaparece
  con ella sin previo aviso. Los llamadores de este módulo deben abrir una
  Connection propia (p.ej. `create_engine(DB_URL).connect()`) y mantenerla
  abierta durante todo el tiempo que necesiten el lock.
"""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.engine import Connection

# classid/objid fijos del lock de exclusión reentreno-mensual vs cola de
# jobs. Espacio de nombres propio: cualquier otro subsistema que necesite un
# advisory lock de 2 enteros debe elegir un classid distinto a este.
RETRAIN_LOCK_CLASSID = 729001
RETRAIN_LOCK_OBJID = 1


def try_acquire(conn: Connection) -> bool:
    """No bloqueante. True si esta conexión obtuvo el lock."""
    return bool(
        conn.execute(
            text("SELECT pg_try_advisory_lock(:classid, :objid)"),
            {"classid": RETRAIN_LOCK_CLASSID, "objid": RETRAIN_LOCK_OBJID},
        ).scalar()
    )


def release(conn: Connection) -> None:
    """Libera el lock si esta conexión lo tenía. Seguro llamarlo sin tenerlo
    (Postgres devuelve FALSE y loguea un WARNING server-side, no lanza)."""
    conn.execute(
        text("SELECT pg_advisory_unlock(:classid, :objid)"),
        {"classid": RETRAIN_LOCK_CLASSID, "objid": RETRAIN_LOCK_OBJID},
    )
