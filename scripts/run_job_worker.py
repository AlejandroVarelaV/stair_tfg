#!/usr/bin/env python3
"""scripts/run_job_worker.py — worker apátrida de la cola `jobs` (migración 032).

USO:
    export DATABASE_URL=postgresql:///market_data
    python scripts/run_job_worker.py

DISEÑO:
    - Un worker, un job a la vez (concurrencia=1). Para más throughput se
      lanzan más procesos de este mismo script — el claim atómico
      (FOR UPDATE SKIP LOCKED, ver api/jobs/queue.py::claim_next) garantiza
      que nunca compiten por el mismo job.
    - Al arrancar, recupera jobs 'running' huérfanos (worker anterior caído)
      con requeue_stale(timeout_seconds=600).
    - handle_optimize: ML REAL — corre un estudio Optuna de verdad vía
      data_pipeline/ml/run_optuna_study.py (RF/XGBoost, reg/clf).
    - handle_retrain: dispatcher caso A (hiperparámetros manuales, sin
      Optuna previo) / caso B (hereda best_params+DSR de un optimize propio).
    - Si un handler lanza, el job se marca 'failed' con el traceback y el
      worker sigue vivo procesando el siguiente job.
    - SIGINT (Ctrl+C): no se hace rollback del job en curso (heartbeat_at
      quedará desactualizado y requeue_stale lo recuperará más tarde); solo
      se loguea la interrupción y se sale limpiamente.
"""
from __future__ import annotations

import logging
import os

# Este worker apunta a máquinas de 1-2 cores: forzar single-thread en las
# librerías nativas de álgebra lineal ANTES de que numpy/sklearn/xgboost se
# importen (deferred imports dentro de run_optuna_study/optuna_objectives).
# No se toca optuna_objectives.py (compartido con el endpoint /optimize) —
# esto solo restringe el proceso de este worker vía variables de entorno.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import signal
import socket
import sys
import time
import traceback
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import create_engine

from api.jobs.queue import DB_URL, claim_next, get_job, heartbeat, mark_done, mark_failed, requeue_stale
from scripts.retrain_lock import try_acquire as try_acquire_retrain_lock
from scripts.retrain_lock import release as release_retrain_lock

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("job_worker")

POLL_INTERVAL_SECONDS = 5
STALE_TIMEOUT_SECONDS = 600
HEARTBEAT_MIN_INTERVAL_SECONDS = 15


def handle_optimize(job: dict, worker_id: str) -> dict:
    """
    Ejecuta un estudio Optuna real (RF/XGBoost, regresión/clasificación) y
    devuelve best_params + Deflated Sharpe Ratio (DSR). Ver
    data_pipeline/ml/run_optuna_study.py para el detalle del cálculo.

    ValueError (modelo no optimizable via Optuna) propaga tal cual — el
    bucle principal lo captura y marca el job como 'failed' con el mensaje.
    """
    from data_pipeline.ml.run_optuna_study import run_optuna_study  # noqa: PLC0415

    params = job["params"] or {}
    model_name = params.get("model_name")
    if not model_name:
        raise ValueError("job 'optimize' requiere 'model_name' en params.")

    last_heartbeat = [time.monotonic()]

    def _on_trial() -> None:
        now = time.monotonic()
        if now - last_heartbeat[0] >= HEARTBEAT_MIN_INTERVAL_SECONDS:
            heartbeat(job["id"], worker_id)
            last_heartbeat[0] = now

    result = run_optuna_study(
        model_name=model_name,
        granularity=params.get("granularity", "daily"),
        horizon=params.get("horizon", 5),
        task_type=params.get("task_type", "regression"),
        n_trials=params.get("n_trials", 20),
        db_url=DB_URL,
        user_id=job["owner_user_id"],
        on_trial=_on_trial,
    )
    heartbeat(job["id"], worker_id)
    return result


def handle_retrain(job: dict, worker_id: str) -> dict:
    """
    Dispatcher de retrain — bifurca por la forma de job['params']:
      - 'hyperparams' presente y NO 'optimize_job_id' → CASO A (manual):
        ver _handle_retrain_manual.
      - 'optimize_job_id' presente y NO 'hyperparams'  → CASO B (hereda de
        un optimize propio): ver _handle_retrain_from_optimize.
      - ambos o ninguno → ValueError (combinación ambigua/incompleta).

    Caso C (endpoint síncrono de modelos base) queda fuera de alcance.
    """
    params = job["params"] or {}
    has_optimize = bool(params.get("optimize_job_id"))
    has_hyperparams = params.get("hyperparams") is not None

    if has_optimize and has_hyperparams:
        raise ValueError(
            "job 'retrain' ambiguo: params trae 'optimize_job_id' y 'hyperparams' a la vez. "
            "Usa 'optimize_job_id' para heredar hiperparámetros de un optimize propio (caso B), "
            "o 'hyperparams' para elegirlos a mano (caso A) — nunca ambos."
        )
    if has_hyperparams:
        return _handle_retrain_manual(job, worker_id)
    if has_optimize:
        return _handle_retrain_from_optimize(job, worker_id)
    raise ValueError(
        "job 'retrain' requiere 'optimize_job_id' (caso B) o 'hyperparams' (caso A) en params."
    )


def _handle_retrain_manual(job: dict, worker_id: str) -> dict:
    """
    Retrain CASO A: entrena el modelo FINAL con hiperparámetros elegidos a
    mano por el usuario (sin optimización Optuna previa), lo serializa en
    la ruta de usuario y registra un model_run PRIVADO con optuna_dsr=NULL,
    source_optimize_job_id=NULL y run_tag='manual' (marca positiva de
    "sin optimización" — ver 035_run_tag_manual.sql).

    Alcance: solo xgboost, xgboost_clf, random_forest, random_forest_clf
    (los mismos que Optuna sabe tunear) — ver
    data_pipeline.ml.hyperparam_validation.MANUAL_RETRAIN_MODELS.

    Params esperados en job['params']:
        hyperparams : dict — hiperparámetros del modelo, validados contra
            el espacio de búsqueda de Optuna para ese modelo (rango y tipo).
        model_name  : str  — uno de MANUAL_RETRAIN_MODELS.
        granularity, horizon, task_type — opcionales (defaults: 'daily', 5,
            el task_type fijo del modelo).

    ValueError (propagada tal cual — el bucle principal marca el job
    'failed' con el mensaje) si:
      - falta 'model_name'.
      - model_name no admite retrain manual en esta versión.
      - task_type no coincide con el task_type fijo del modelo.
      - algún hiperparámetro no es configurable, está fuera de rango, o
        tiene un tipo incorrecto (ver hyperparam_validation.validate_hyperparams).
    """
    from data_pipeline.ml.hyperparam_validation import validate_hyperparams  # noqa: PLC0415
    from data_pipeline.ml.models.registry import get_model, get_model_class  # noqa: PLC0415
    from data_pipeline.ml.serialization import store_model_artifact  # noqa: PLC0415
    from data_pipeline.ml.training import train_and_evaluate, _register_model_run  # noqa: PLC0415

    params = job["params"] or {}
    owner_user_id = job["owner_user_id"]

    model_name = params.get("model_name")
    hyperparams = params.get("hyperparams") or {}
    granularity = params.get("granularity", "daily")
    horizon = params.get("horizon", 5)

    if not model_name:
        raise ValueError("job 'retrain' (caso A) requiere 'model_name' en params.")

    task_type = params.get("task_type") or get_model_class(model_name).task_type

    validate_hyperparams(model_name, task_type, hyperparams)

    heartbeat(job["id"], worker_id)

    model = get_model(model_name, **hyperparams)
    training_result = train_and_evaluate(
        model=model,
        db_url=DB_URL,
        ticker="SPY",
        granularity=granularity,
        horizon=horizon,
        model_dir=f"models/users/{owner_user_id}/",
        serialize=True,
        run_tag="manual",
    )
    # Sin optimización previa: DSR no aplica (NULL) y los hiperparámetros
    # son los del usuario, no unos "best_params" heredados.
    training_result.hpo_dsr = None
    training_result.best_hyperparams = hyperparams

    model_run_id = _register_model_run(
        db_url=DB_URL,
        result=training_result,
        status="ok",
        owner_user_id=owner_user_id,
        source_optimize_job_id=None,
    )
    heartbeat(job["id"], worker_id)

    artifact_stored = False
    artifact_size_bytes = None
    if model_run_id is not None and training_result.model_path:
        try:
            artifact_size_bytes = store_model_artifact(
                db_url=DB_URL,
                model_run_id=model_run_id,
                model_path=training_result.model_path,
            )
            artifact_stored = True
        except Exception as exc:
            logger.error(
                "No se pudo persistir el artifact en BD para model_run_id=%s: %s. "
                "El modelo sigue disponible en disco: %s",
                model_run_id,
                exc,
                training_result.model_path,
            )

    return {
        "model_run_id": model_run_id,
        "model_path": training_result.model_path,
        "training_source": "manual",
        "hyperparams": hyperparams,
        "artifact_stored": artifact_stored,
        "artifact_size_bytes": artifact_size_bytes,
    }


def _handle_retrain_from_optimize(job: dict, worker_id: str) -> dict:
    """
    Retrain CASO B: entrena el modelo FINAL con los best_params de un
    optimize job propio ya terminado, lo serializa en la ruta de usuario
    y registra un model_run PRIVADO heredando el DSR trazado de ese
    optimize job.

    Reutiliza tal cual el núcleo de entrenamiento ya probado por
    scripts/retrain_all_production_models.py (data_pipeline/ml/training.py:
    get_model + train_and_evaluate + _register_model_run) — no hay lógica
    de entrenamiento nueva aquí, solo orquestación y herencia de DSR.

    Params esperados en job['params']:
        optimize_job_id : int  — job 'optimize' propio ya 'done'.
        model_name, granularity, horizon, task_type — deben coincidir
        exactamente con los del optimize_job_id referenciado.

    ValueError (propagada tal cual — el bucle principal marca el job
    'failed' con el traceback) si:
      - faltan optimize_job_id o model_name en params.
      - optimize_job_id no existe.
      - optimize_job_id no es kind='optimize'.
      - optimize_job_id no está status='done'.
      - optimize_job_id pertenece a OTRO owner_user_id (un usuario no
        puede heredar el optimize de otro).
      - el combo (model_name, granularity, horizon, task_type) del retrain
        no coincide con el del optimize_job_id.
      - el optimize_job_id no tiene 'best_params' en su result (estudio
        sin trials válidos).
    """
    from data_pipeline.ml.models.registry import get_model  # noqa: PLC0415
    from data_pipeline.ml.serialization import store_model_artifact  # noqa: PLC0415
    from data_pipeline.ml.training import train_and_evaluate, _register_model_run  # noqa: PLC0415

    params = job["params"] or {}
    owner_user_id = job["owner_user_id"]

    optimize_job_id = params.get("optimize_job_id")
    model_name = params.get("model_name")
    granularity = params.get("granularity", "daily")
    horizon = params.get("horizon", 5)
    task_type = params.get("task_type", "regression")

    if not optimize_job_id or not model_name:
        raise ValueError("job 'retrain' requiere 'optimize_job_id' y 'model_name' en params.")

    source_job = get_job(int(optimize_job_id))
    if source_job is None:
        raise ValueError(f"optimize_job_id={optimize_job_id} no existe.")
    if source_job["kind"] != "optimize":
        raise ValueError(
            f"optimize_job_id={optimize_job_id} no es kind='optimize' "
            f"(es '{source_job['kind']}')."
        )
    if source_job["status"] != "done":
        raise ValueError(
            f"optimize_job_id={optimize_job_id} no está 'done' "
            f"(status='{source_job['status']}')."
        )
    if source_job["owner_user_id"] != owner_user_id:
        raise ValueError(
            f"optimize_job_id={optimize_job_id} pertenece a otro usuario "
            f"(owner={source_job['owner_user_id']}); un usuario no puede "
            f"heredar el optimize de otro (retrain solicitado por owner={owner_user_id})."
        )

    src_params = source_job["params"] or {}
    combo_mismatch = (
        src_params.get("model_name") != model_name
        or src_params.get("granularity") != granularity
        or src_params.get("horizon") != horizon
        or src_params.get("task_type") != task_type
    )
    if combo_mismatch:
        raise ValueError(
            f"El combo del retrain (model={model_name}, granularity={granularity}, "
            f"horizon={horizon}, task_type={task_type}) no coincide con el del "
            f"optimize_job_id={optimize_job_id} (model={src_params.get('model_name')}, "
            f"granularity={src_params.get('granularity')}, horizon={src_params.get('horizon')}, "
            f"task_type={src_params.get('task_type')})."
        )

    result_src = source_job["result"] or {}
    best_params = result_src.get("best_params")
    if not best_params:
        raise ValueError(
            f"optimize_job_id={optimize_job_id} no tiene 'best_params' en su result "
            "(estudio sin trials válidos)."
        )
    dsr_inherited = result_src.get("dsr")
    # Inputs agregados del DSR heredado (dsr_inputs, migración 036) — vienen
    # de la OPTIMIZACIÓN (result_src), no del fit final de este retrain.
    # sr_obs_session (no sharpe_is) es el input real usado por dsr_from_annualized.
    dsr_sr_obs_inherited   = result_src.get("sr_obs_session")
    dsr_sr_std_inherited   = result_src.get("sr_std_annualized")
    dsr_skew_inherited     = result_src.get("skew")
    dsr_kurt_inherited     = result_src.get("kurt")
    dsr_t_obs_inherited    = result_src.get("t_obs")
    dsr_n_trials_inherited = result_src.get("dsr_n_trials")

    heartbeat(job["id"], worker_id)

    model = get_model(model_name, **best_params)
    training_result = train_and_evaluate(
        model=model,
        db_url=DB_URL,
        ticker="SPY",
        granularity=granularity,
        horizon=horizon,
        model_dir=f"models/users/{owner_user_id}/",
        serialize=True,
        run_tag="default",
    )
    # DSR y best_hyperparams heredados del optimize job, no recalculados
    # aquí: train_and_evaluate() con use_hpo=False (default) solo rellena
    # estos campos cuando corre su propia HPO anidada, que no es el caso
    # aquí (el modelo ya se instanció con best_params vía get_model()).
    # Sin este override quedarían None/NULL en model_runs pese a que el
    # modelo entrenado SÍ usa esos hiperparámetros.
    training_result.hpo_dsr = dsr_inherited
    training_result.dsr_sr_obs = dsr_sr_obs_inherited
    training_result.dsr_sr_std = dsr_sr_std_inherited
    training_result.dsr_skew = dsr_skew_inherited
    training_result.dsr_kurt = dsr_kurt_inherited
    training_result.dsr_t_obs = dsr_t_obs_inherited
    training_result.dsr_n_trials = dsr_n_trials_inherited
    training_result.best_hyperparams = best_params

    model_run_id = _register_model_run(
        db_url=DB_URL,
        result=training_result,
        status="ok",
        owner_user_id=owner_user_id,
        source_optimize_job_id=int(optimize_job_id),
    )
    heartbeat(job["id"], worker_id)

    # Copia del .pkl a model_artifacts (migración 034): el disco del worker
    # no es accesible desde el droplet que sirve /predictions/model en
    # producción; la BD es la fuente de verdad compartida. El disco sigue
    # siendo el destino primario de save_model() (backup/cache).
    artifact_stored = False
    artifact_size_bytes = None
    if model_run_id is not None and training_result.model_path:
        try:
            artifact_size_bytes = store_model_artifact(
                db_url=DB_URL,
                model_run_id=model_run_id,
                model_path=training_result.model_path,
            )
            artifact_stored = True
        except Exception as exc:
            logger.error(
                "No se pudo persistir el artifact en BD para model_run_id=%s: %s. "
                "El modelo sigue disponible en disco: %s",
                model_run_id,
                exc,
                training_result.model_path,
            )

    return {
        "model_run_id": model_run_id,
        "model_path": training_result.model_path,
        "dsr_inherited": dsr_inherited,
        "source_optimize_job_id": int(optimize_job_id),
        "source_study_name": result_src.get("study_name"),
        "source_sharpe_is": result_src.get("sharpe_is"),
        "source_dsr_n_trials": result_src.get("dsr_n_trials"),
        "artifact_stored": artifact_stored,
        "artifact_size_bytes": artifact_size_bytes,
    }


HANDLERS = {
    "optimize": handle_optimize,
    "retrain":  handle_retrain,
}


def _raise_keyboard_interrupt(signum, frame):
    raise KeyboardInterrupt


def _poll_once(lock_conn, worker_id: str) -> Optional[dict]:
    """
    Un ciclo del worker: intenta el advisory lock compartido con
    scripts/monthly_retrain.py, y solo si lo obtiene reclama y procesa
    como mucho un job de la cola.

    Devuelve el dict del job procesado (con su status ya actualizado en
    BD), o None si no se procesó ninguno — bien porque el lock estaba
    contendido (el reentreno mensual lo tiene: no se toca la cola, el job
    se queda 'queued' tal cual, sin pasar por 'running'), bien porque la
    cola estaba vacía.

    Extraído de main() para poder testear la exclusión mutua con el
    reentreno mensual sin levantar el proceso completo (ver
    data_pipeline/tests/test_monthly_retrain_lock.py).
    """
    if not try_acquire_retrain_lock(lock_conn):
        return None

    job = None
    try:
        job = claim_next(worker_id)
        if job is not None:
            logger.info(f"job {job['id']} ({job['kind']}) reclamado por {worker_id}")
            try:
                handler = HANDLERS[job["kind"]]
                result = handler(job, worker_id)
            except KeyboardInterrupt:
                raise
            except Exception:
                tb = traceback.format_exc()
                mark_failed(job["id"], tb)
                logger.error(f"job {job['id']} FAILED:\n{tb}")
            else:
                mark_done(job["id"], result)
                logger.info(f"job {job['id']} DONE — result={result}")
    finally:
        # Soltar siempre el lock tras el intento (con o sin job), para no
        # dejar bloqueado el reentreno mensual mientras el worker está
        # inactivo entre sondeos.
        release_retrain_lock(lock_conn)

    return job


def main() -> None:
    worker_id = f"{socket.gethostname()}:{os.getpid()}"
    logger.info(f"worker {worker_id} arrancando")

    signal.signal(signal.SIGINT, _raise_keyboard_interrupt)

    requeued = requeue_stale(STALE_TIMEOUT_SECONDS)
    if requeued:
        logger.info(f"requeue_stale recuperó {len(requeued)} job(s) huérfanos: {requeued}")

    # Conexión DEDICADA (fuera de cualquier pool de usar-y-soltar) para el
    # advisory lock compartido con scripts/monthly_retrain.py — ver
    # scripts/retrain_lock.py para el porqué (lock de SESIÓN, no de
    # transacción). pool_size=1/max_overflow=0 garantiza que sea siempre la
    # misma conexión física durante toda la vida del proceso worker.
    lock_engine = create_engine(DB_URL, pool_size=1, max_overflow=0)
    lock_conn = lock_engine.connect()

    try:
        while True:
            job = _poll_once(lock_conn, worker_id)
            if job is None:
                time.sleep(POLL_INTERVAL_SECONDS)

    except KeyboardInterrupt:
        logger.warning(
            f"worker {worker_id} interrumpido por SIGINT. "
            "Si había un job en curso, quedará 'running' con heartbeat_at desactualizado "
            "hasta que otro worker lo recupere vía requeue_stale."
        )
        sys.exit(0)
    finally:
        lock_conn.close()
        lock_engine.dispose()


if __name__ == "__main__":
    main()
