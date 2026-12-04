"""
api/workers.py
===============
Gestión de jobs de reentrenamiento en background.

RETIRADO de POST /retrain: api/routers/models.py ya no importa create_job,
get_job ni run_retrain_job de este módulo — /retrain encola en la tabla
`jobs` (api/jobs/queue.py) y lo procesa scripts/run_job_worker.py. Este
módulo se conserva porque data_pipeline/tests/test_hpo.py
(TestWorkersRunRetrainJob) y test_gru.py siguen importando run_retrain_job
directamente para testear su firma/comportamiento en aislamiento. Si esos
tests se retiran o se migran, este archivo puede borrarse entero.

DISEÑO:
  FastAPI BackgroundTasks ejecuta las tareas en el mismo proceso,
  en un thread separado. Para el TFG esto es suficiente: un solo
  ticker, pocos modelos, y la UI solo necesita saber si el job
  terminó o falló.

  En producción real se reemplazaría por Celery + Redis o el
  scheduler de Prefect. El contrato del job_store (dict en memoria)
  permanece igual — solo cambia el backend de ejecución.

ESTRUCTURA DEL JOB_STORE:
  {
    job_id: {
      "status":       "queued" | "running" | "done" | "error",
      "model_name":   str,
      "ticker":       str,
      "granularity":  str,
      "horizon":      int,
      "progress":     float | None,
      "result":       dict | None,   # disponible cuando status="done"
      "error":        str | None,    # disponible cuando status="error"
      "started_at":   str | None,
      "completed_at": str | None,
    }
  }

LIMITACIÓN CONOCIDA:
  El store es en memoria — se pierde si la API se reinicia.
  Para el TFG es aceptable: el usuario solo necesita el resultado
  durante la sesión activa. El modelo entrenado queda en disco
  independientemente del store.
"""

from __future__ import annotations

import logging
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# Store global de jobs — protegido con lock para acceso concurrente
_job_store: Dict[str, Dict[str, Any]] = {}
_store_lock = threading.Lock()


# =========================================================================== #
# API pública del store                                                         #
# =========================================================================== #


def create_job(
    model_name: str,
    ticker: str,
    granularity: str,
    horizon: int,
) -> str:
    """
    Crea un nuevo job en estado 'queued' y devuelve su job_id.

    Parameters
    ----------
    model_name : str
    ticker : str
    granularity : str
    horizon : int

    Returns
    -------
    str
        UUID del job.
    """
    job_id = str(uuid.uuid4())
    with _store_lock:
        _job_store[job_id] = {
            "status":       "queued",
            "model_name":   model_name,
            "ticker":       ticker,
            "granularity":  granularity,
            "horizon":      horizon,
            "progress":     None,
            "result":       None,
            "error":        None,
            "started_at":   None,
            "completed_at": None,
        }
    logger.info("Job creado: %s (%s|%s|%s|h=%d)", job_id, model_name, ticker, granularity, horizon)
    return job_id


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    """
    Devuelve el estado actual de un job.

    Returns
    -------
    dict or None
        None si el job_id no existe.
    """
    with _store_lock:
        return dict(_job_store.get(job_id, {})) or None


def _update_job(job_id: str, **fields: Any) -> None:
    """Actualiza campos del job de forma thread-safe."""
    with _store_lock:
        if job_id in _job_store:
            _job_store[job_id].update(fields)


# =========================================================================== #
# Tarea de reentrenamiento (ejecutada por BackgroundTasks)                     #
# =========================================================================== #


def run_retrain_job(
    job_id: str,
    model_name: str,
    ticker: str,
    granularity: str,
    horizon: int,
    task_type: str,
    n_splits: int,
    model_params: Dict[str, Any],
    db_url: str,
    model_dir: str,
    use_hpo: bool = False,
    hpo_n_trials: int = 50,
    run_tag: Optional[str] = None,
) -> None:
    """
    Ejecuta el reentrenamiento completo de un modelo en background.

    Llamada por FastAPI BackgroundTasks — no bloquea la respuesta HTTP.
    Actualiza el job_store en cada fase para que el cliente pueda
    consultar el progreso con GET /api/v1/models/retrain/{job_id}.

    Flujo:
      1. Marcar job como 'running'.
      2. Instanciar modelo con get_model().
      3. Aplicar model_params con set_params() si se proporcionaron.
      4. Llamar a train_and_evaluate() (incluye serialización).
      5. Marcar job como 'done' con el resultado.
      6. En caso de error: marcar como 'error' con el mensaje.

    Parameters
    ----------
    job_id : str
    model_name : str
    ticker : str
    granularity : str
    horizon : int
    task_type : str
    n_splits : int
    model_params : dict
        Hiperparámetros a aplicar con set_params() antes de entrenar.
    db_url : str
    model_dir : str
    """
    _update_job(
        job_id,
        status="running",
        started_at=datetime.now(tz=timezone.utc).isoformat(),
        progress=0.0,
    )
    logger.info("Job %s iniciado: %s|%s|%s|h=%d", job_id, model_name, ticker, granularity, horizon)

    try:
        from data_pipeline.ml.models.registry import get_model    # noqa: PLC0415
        from data_pipeline.ml.training import train_and_evaluate  # noqa: PLC0415

        # ── 1. Instanciar modelo ─────────────────────────────────────── #
        model = get_model(model_name)

        # Propagar task_type si el modelo lo soporta
        if hasattr(model, "task_type") and task_type != model.task_type:
            try:
                model.set_params(task_type=task_type)
            except (ValueError, AttributeError):
                pass  # algunos modelos (baseline) no tienen task_type

        # ── 2. Aplicar hiperparámetros del usuario ───────────────────── #
        if model_params:
            try:
                model.set_params(**model_params)
                logger.info("Job %s: set_params aplicado: %s", job_id, model_params)
            except ValueError as exc:
                # Parámetro fuera de rango — abortar con mensaje claro
                _update_job(
                    job_id,
                    status="error",
                    error=f"Hiperparámetro inválido: {exc}",
                    completed_at=datetime.now(tz=timezone.utc).isoformat(),
                )
                logger.warning("Job %s abortado por parámetro inválido: %s", job_id, exc)
                return

        _update_job(job_id, progress=0.1)

        # ── 3. Entrenar y evaluar ────────────────────────────────────── #
        from data_pipeline.ml.ml_contract import (  # noqa: PLC0415
            FEATURE_COLS_BY_MODEL,
            NAN_PASSTHROUGH_COLS_BY_MODEL,
            IMPUTATION_MECHANISM_BY_MODEL,
        )
        result = train_and_evaluate(
            model=model,
            db_url=db_url,
            ticker=ticker,
            granularity=granularity,
            horizon=horizon,
            feature_cols=FEATURE_COLS_BY_MODEL.get(model_name),
            nan_passthrough_cols=NAN_PASSTHROUGH_COLS_BY_MODEL.get(model_name, []),
            imputation_mechanism=IMPUTATION_MECHANISM_BY_MODEL.get(model_name, "none"),
            n_splits=n_splits,
            model_dir=model_dir,
            serialize=True,
            use_hpo=use_hpo,
            hpo_n_trials=hpo_n_trials,
            run_tag=run_tag,
        )

        _update_job(job_id, progress=0.9)

        # ── 4. Persistir en BD: model_runs + SHAP + permutation + period metrics ──── #
        try:
            from data_pipeline.ml.training import (  # noqa: PLC0415
                _register_model_run,
                _save_shap_importance,
                _save_period_metrics,
                insert_permutation_importance,                          # ← NUEVO
            )
            run_id = _register_model_run(db_url=db_url, result=result, status="ok")
            _save_shap_importance(
                db_url=db_url,
                model_run_id=run_id,
                ticker=ticker,
                model_name=model_name,
                task_type=model.task_type,
                fold_shap_data=result.fold_shap_data,
            )
            # ── NUEVO: permutation importance para LSTM/GRU (Breiman 2001) ── #
            if getattr(result, "permutation_importance_data", None):
                insert_permutation_importance(
                    db_url=db_url,
                    model_run_id=run_id,
                    ticker=ticker,
                    model_name=model_name,
                    task_type=model.task_type,
                    importances=result.permutation_importance_data,
                )
                logger.info(
                    "Job %s: permutation importance guardada (%d features).",
                    job_id,
                    len(result.permutation_importance_data),
                )
            _save_period_metrics(
                db_url=db_url,
                model_run_id=run_id,
                model_name=model_name,
                ticker=ticker,
                period_metrics=result.period_metrics,
            )
        except Exception as db_exc:
            logger.warning(
                "Job %s: error al persistir en BD (SHAP/period metrics). "
                "El modelo pkl fue guardado correctamente. Error: %s",
                job_id, db_exc,
            )
        _update_job(job_id, progress=1.0)
        # ── 5. Marcar como completado ────────────────────────────────── #
        result_payload = {
            "directional_acc":  result.directional_acc,
            "oos_metrics":      result.oos_metrics,
            "n_folds":          result.n_folds_completed,
            "n_train_samples":  result.n_train_samples,
            "model_path":       result.model_path,
            "trained_at":       result.trained_at,
        }
        _update_job(
            job_id,
            status="done",
            result=result_payload,
            completed_at=datetime.now(tz=timezone.utc).isoformat(),
        )
        logger.info(
            "Job %s completado: dir_acc=%.4f, model_path=%s",
            job_id,
            result.directional_acc,
            result.model_path,
        )

    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        _update_job(
            job_id,
            status="error",
            error=error_msg,
            completed_at=datetime.now(tz=timezone.utc).isoformat(),
        )
        logger.error("Job %s fallido: %s", job_id, error_msg, exc_info=True)
