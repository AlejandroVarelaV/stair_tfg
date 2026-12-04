"""
api/routers/optimization.py
=============================
Endpoints de optimización de hiperparámetros con Optuna + persistencia BD.

ENDPOINTS:
  POST   /api/v1/models/optimize               → lanzar job de optimización
  GET    /api/v1/models/optimize/{job_id}/status → estado + progreso
  DELETE /api/v1/models/optimize/{job_id}      → cancelar job
  GET    /api/v1/models/optimize/history        → últimos 20 jobs del usuario
  GET    /api/v1/models/optimize/study/trials   → historial de trials para chart
  GET    /api/v1/models/optimize/study/best_params → mejores hiperparámetros del estudio
  DELETE /api/v1/models/optimize/study          → destruir estudio completo (empezar de cero)

SALVAGUARDAS ANTI-DoS:
  - Máximo 1 job activo por usuario autenticado (owner_user_id).
  - Máximo 2 jobs activos globales (configurable en settings.yaml).
  - HTTP 429 con Retry-After estimado si se excede algún límite.
  - Timeout por estudio: 60 min. Timeout por trial: 5 min.
  - cancel_requested: flag cooperativo leído por el thread en cada trial.

AISLAMIENTO POR USUARIO:
  Todos los endpoints requieren autenticación (get_current_user). El estudio
  Optuna se nombra "{model}_{gran}_{horizon}d_{task}_u{user_id}" — cada
  usuario tiene su propio estudio, sin acceso a los de otros. Los estudios
  globales antiguos (sin sufijo _u) quedan huérfanos: ningún path los nombra.

ARQUITECTURA:
  ThreadPoolExecutor(max_workers=MAX_CONCURRENT_GLOBAL) gestionado como
  estado de módulo. Es CPU-bound (Optuna/sklearn), no IO-bound, por lo que
  threads son apropiados. El executor se inicializa en el primer request
  (lazy) para compatibilidad con el ciclo de vida de FastAPI.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from api.auth.dependencies import get_current_user, get_verified_user
from api.training_guard import require_training_enabled

# Top-level imports for study functions — needed so tests can mock via
# `api.routers.optimization.<name>` without patching the inner module directly.
try:
    from data_pipeline.ml.optuna_studies import (  # noqa: E402
        get_or_create_study,
        get_best_params_from_study,
        get_study_name,
    )
except ImportError:  # allow import without optuna installed
    get_or_create_study = None      # type: ignore[assignment]
    get_best_params_from_study = None  # type: ignore[assignment]
    get_study_name = None           # type: ignore[assignment]

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Optimization"])

# Mensaje idéntico exista o no el job: un job_id mal formado (posible intento
# de inyección en el CAST a UUID) y uno inexistente deben ser indistinguibles
# desde fuera, sin reflejar la entrada del usuario en la respuesta.
_JOB_NOT_FOUND = HTTPException(status_code=404, detail="Job no encontrado.")


def _parse_job_id(job_id: str) -> uuid.UUID:
    """Valida que job_id es un UUID bien formado antes de tocar la BD.

    Evita que un valor arbitrario llegue a un CAST(:jid AS UUID) en Postgres,
    que lanzaría un DataError cuyo texto (incluye la query y los parámetros)
    no debe llegar nunca al cliente.
    """
    try:
        return uuid.UUID(job_id)
    except ValueError:
        raise _JOB_NOT_FOUND from None

# ---------------------------------------------------------------------------
# Configuración desde entorno (override en tests con env vars)
# ---------------------------------------------------------------------------

DB_URL = os.getenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/sp500")

# Estos valores se leen del entorno; en producción se sobreescriben con
# los de settings.yaml cargados al inicio de la API.
MAX_CONCURRENT_GLOBAL: int     = int(os.getenv("OPTUNA_MAX_CONCURRENT_GLOBAL",  "2"))
MAX_CONCURRENT_SESSION: int    = int(os.getenv("OPTUNA_MAX_CONCURRENT_SESSION", "1"))
DEFAULT_N_TRIALS: int          = int(os.getenv("OPTUNA_DEFAULT_N_TRIALS",       "50"))
MAX_N_TRIALS: int              = int(os.getenv("OPTUNA_MAX_N_TRIALS",          "100"))
STUDY_TIMEOUT_MINUTES: int     = int(os.getenv("OPTUNA_STUDY_TIMEOUT_MINUTES",  "60"))
TRIAL_TIMEOUT_SECONDS: int     = int(os.getenv("OPTUNA_TRIAL_TIMEOUT_SECONDS", "300"))

# ---------------------------------------------------------------------------
# ThreadPoolExecutor singleton
# ---------------------------------------------------------------------------

_executor_lock = threading.Lock()
_executor: Optional[ThreadPoolExecutor] = None


def _get_executor() -> ThreadPoolExecutor:
    """Inicialización lazy del executor — thread-safe."""
    global _executor
    if _executor is None:
        with _executor_lock:
            if _executor is None:
                _executor = ThreadPoolExecutor(max_workers=MAX_CONCURRENT_GLOBAL)
                logger.info(
                    "OptimizationExecutor: ThreadPoolExecutor(max_workers=%d) creado.",
                    MAX_CONCURRENT_GLOBAL,
                )
    return _executor


# ---------------------------------------------------------------------------
# Schemas de entrada / salida
# ---------------------------------------------------------------------------

class OptimizeRequest(BaseModel):
    model_name:  str  = Field(description="Modelo a optimizar. Debe ser arbóreo.")
    granularity: str  = Field(default="daily",      description="daily|weekly|monthly.")
    horizon:     int  = Field(default=5, ge=1, le=252, description="Horizonte en días.")
    task_type:   str  = Field(default="regression", description="regression|classification.")
    n_trials:    int  = Field(default=DEFAULT_N_TRIALS, ge=1, description="Trials Optuna.")


class OptimizeJobResponse(BaseModel):
    job_id:  str
    status:  str
    message: str


class OptimizeStatusResponse(BaseModel):
    job_id:                    str
    status:                    str
    n_trials_done:             int
    n_trials_total:            Optional[int]
    n_trials_study_at_start:   int = 0
    n_trials_this_session:     int = 0
    best_sharpe:               Optional[float]
    estimated_remaining_sec:   Optional[int]
    started_at:                str
    elapsed_sec:               Optional[int]
    error_message:             Optional[str]


class StudyTrialItem(BaseModel):
    number:      int
    value:       Optional[float]
    state:       str
    best_so_far: Optional[float]


class StudyTrialsResponse(BaseModel):
    study_name:  str
    n_trials:    int
    best_value:  Optional[float]
    trials:      List[StudyTrialItem]


class StudyBestParamsResponse(BaseModel):
    study_name:  str
    params:      dict
    best_value:  float
    n_trials:    int


class StudyDeleteResponse(BaseModel):
    deleted:          bool
    study_name:       str
    n_trials_removed: int


class OptimizeHistoryItem(BaseModel):
    job_id:        str
    model_name:    str
    granularity:   str
    horizon:       int
    task_type:     str
    status:        str
    n_trials_done: int
    best_sharpe:   Optional[float]
    started_at:    str
    finished_at:   Optional[str]


# ---------------------------------------------------------------------------
# Helpers BD
# ---------------------------------------------------------------------------

# Single shared engine — connection pool reused across all requests in this module.
# pool_pre_ping validates connections before use (handles server-side timeouts).
_engine: Engine = create_engine(DB_URL, pool_pre_ping=True)


def _get_storage_url() -> str:
    """URL de RDBStorage apuntando al schema optuna_studies."""
    return f"{DB_URL}?options=-c%20search_path%3Doptuna_studies"


def _count_study_trials(model_name: str, granularity: str, horizon: int, task_type: str, user_id: int) -> int:
    """Cuenta los trials actuales de un estudio. Devuelve 0 si no existe."""
    try:
        from data_pipeline.ml.optuna_studies import get_study_name  # noqa: PLC0415
        from optuna.storages import RDBStorage  # noqa: PLC0415
        import optuna  # noqa: PLC0415

        study_name = get_study_name(model_name, granularity, horizon, task_type, user_id=user_id)
        storage = RDBStorage(url=_get_storage_url())
        study = optuna.load_study(study_name=study_name, storage=storage)
        return len(study.trials)
    except Exception:
        return 0


def _count_active_for_study(model_name: str, granularity: str, horizon: int, task_type: str, user_id: int) -> int:
    """Cuenta jobs activos (pending/running) para el combo model/gran/horizon/task
    Y dueño. Con estudios por-usuario, el estudio que escribe un job es
    "{combo}_u{owner_user_id}" — un job de OTRO usuario en el mismo combo
    escribe en un estudio Optuna distinto y no supone riesgo de concurrencia
    para el estudio propio, así que no debe bloquear su borrado."""
    sql = text(
        "SELECT COUNT(*) FROM optuna_jobs "
        "WHERE model_name=:m AND granularity=:g AND horizon=:h AND task_type=:t "
        "AND owner_user_id=:uid AND status IN ('pending','running')"
    )
    with _engine.connect() as conn:
        return int(conn.execute(sql, {
            "m": model_name, "g": granularity, "h": horizon, "t": task_type, "uid": user_id,
        }).scalar() or 0)


def _count_active_for_user(user_id: int) -> int:
    sql = text(
        "SELECT COUNT(*) FROM optuna_jobs "
        "WHERE owner_user_id = :uid AND status IN ('pending','running')"
    )
    with _engine.connect() as conn:
        return int(conn.execute(sql, {"uid": user_id}).scalar() or 0)


def _count_active_global() -> int:
    sql = text(
        "SELECT COUNT(*) FROM optuna_jobs "
        "WHERE status IN ('pending','running')"
    )
    with _engine.connect() as conn:
        return int(conn.execute(sql, {}).scalar() or 0)


def _estimate_retry_after() -> int:
    """Estima segundos hasta que se libere un slot (heurística conservadora)."""
    return STUDY_TIMEOUT_MINUTES * 60 // 2


def _insert_job(
    owner_user_id: int, model_name: str, granularity: str,
    horizon: int, task_type: str, n_trials: int,
    n_trials_study_at_start: int = 0,
) -> str:
    sql = text(
        """
        INSERT INTO optuna_jobs
            (owner_user_id, model_name, granularity, horizon, task_type,
             status, n_trials_total, n_trials_study_at_start)
        VALUES
            (:uid, :model, :gran, :horizon, :task, 'pending', :n_trials, :snap)
        RETURNING job_id::TEXT
        """
    )
    with _engine.begin() as conn:
        row = conn.execute(sql, {
            "uid": owner_user_id, "model": model_name, "gran": granularity,
            "horizon": horizon, "task": task_type, "n_trials": n_trials,
            "snap": n_trials_study_at_start,
        }).fetchone()
    return row[0]


def _update_job(job_id: str, **fields) -> None:
    """Actualiza campos de optuna_jobs (solo los pasados como kwargs)."""
    if not fields:
        return
    set_clauses = ", ".join(f"{k} = :{k}" for k in fields)
    sql = text(f"UPDATE optuna_jobs SET {set_clauses} WHERE job_id = CAST(:job_id AS UUID)")
    with _engine.begin() as conn:
        conn.execute(sql, {"job_id": job_id, **fields})


def _get_job_row(job_id: str) -> Optional[dict]:
    sql = text(
        """
        SELECT job_id::TEXT, status, n_trials_done, n_trials_total,
               best_sharpe, started_at, finished_at, error_message,
               estimated_remaining_sec, cancel_requested,
               n_trials_study_at_start, owner_user_id
        FROM optuna_jobs
        WHERE job_id = CAST(:jid AS UUID)
        """
    )
    with _engine.connect() as conn:
        row = conn.execute(sql, {"jid": job_id}).fetchone()
    if row is None:
        return None
    snap = int(row[10]) if row[10] is not None else 0
    n_done = int(row[2])
    return {
        "job_id":                    row[0],
        "status":                    row[1],
        "n_trials_done":             n_done,
        "n_trials_total":            row[3],
        "best_sharpe":               float(row[4]) if row[4] is not None else None,
        "started_at":                row[5].isoformat() if row[5] else None,
        "finished_at":               row[6].isoformat() if row[6] else None,
        "error_message":             row[7],
        "estimated_remaining_sec":   row[8],
        "cancel_requested":          row[9],
        "n_trials_study_at_start":   snap,
        "n_trials_this_session":     max(0, n_done - snap),
        "owner_user_id":             row[11],
    }


# ---------------------------------------------------------------------------
# Thread de optimización
# ---------------------------------------------------------------------------

def _run_optimize_job(
    job_id: str,
    model_name: str,
    granularity: str,
    horizon: int,
    task_type: str,
    n_trials: int,
    user_id: int,
) -> None:
    """
    Ejecuta el estudio Optuna en un thread del executor.

    Actualiza optuna_jobs en cada trial para que el polling del frontend
    vea progreso en tiempo real. Respeta cancel_requested con polling
    cooperativo entre trials.
    """
    _update_job(job_id, status="running")
    logger.info("Job %s: Optuna iniciado — %s/%s/h%d/%s, n_trials=%d",
                job_id, model_name, granularity, horizon, task_type, n_trials)

    try:
        from data_pipeline.ml.optuna_objectives import get_objective  # noqa: PLC0415
        from data_pipeline.ml.optuna_studies import get_or_create_study  # noqa: PLC0415
        from data_pipeline.ml.ml_contract import load_feature_matrix  # noqa: PLC0415
        from data_pipeline.ml.metrics_sharpe import _ANNUALIZATION_BY_GRANULARITY  # noqa: PLC0415

        # ── Cargar datos de entrenamiento ────────────────────────────────── #
        X, y, _dates = load_feature_matrix(
            db_url=DB_URL,
            ticker="SPY",
            granularity=granularity,
            horizon=horizon,
        )

        objective_fn = get_objective(model_name)
        study = get_or_create_study(
            model_name=model_name,
            granularity=granularity,
            horizon=horizon,
            task_type=task_type,
            db_url=DB_URL,
            user_id=user_id,
        )

        # ── Trial callback: actualiza BD + comprueba cancelación ─────────── #
        trial_times: List[float] = []
        trial_start: List[float] = [time.monotonic()]

        def _after_trial(study, trial) -> None:
            elapsed_trial = time.monotonic() - trial_start[0]
            trial_times.append(elapsed_trial)
            trial_start[0] = time.monotonic()

            n_done = len([t for t in study.trials if t.state.name in ("COMPLETE", "PRUNED")])
            best = study.best_value if study.best_trial else None
            remaining = None
            if trial_times and n_trials > n_done:
                avg_t = sum(trial_times) / len(trial_times)
                remaining = int(avg_t * (n_trials - n_done))

            _update_job(
                job_id,
                n_trials_done=n_done,
                best_sharpe=round(best, 6) if best is not None else None,
                estimated_remaining_sec=remaining,
            )

            # Cancelación cooperativa: chequear flag entre trials
            job_row = _get_job_row(job_id)
            if job_row and job_row.get("cancel_requested"):
                study.stop()
                logger.info("Job %s: cancelación solicitada — deteniendo estudio.", job_id)

        import optuna  # noqa: PLC0415
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        study.optimize(
            lambda trial: objective_fn(trial, X, y, horizon, _ANNUALIZATION_BY_GRANULARITY[granularity]),
            n_trials=n_trials,
            timeout=STUDY_TIMEOUT_MINUTES * 60,
            callbacks=[_after_trial],
            show_progress_bar=False,
        )

        # ── Determinar estado final ───────────────────────────────────────── #
        job_row = _get_job_row(job_id)
        if job_row and job_row.get("cancel_requested"):
            final_status = "cancelled"
        else:
            elapsed_study = sum(trial_times)
            final_status = "timeout" if elapsed_study >= STUDY_TIMEOUT_MINUTES * 60 else "done"

        best_final = study.best_value if study.best_trial else None
        n_done_final = len([t for t in study.trials if t.state.name in ("COMPLETE", "PRUNED")])

        _update_job(
            job_id,
            status=final_status,
            n_trials_done=n_done_final,
            best_sharpe=round(best_final, 6) if best_final is not None else None,
            finished_at=datetime.now(tz=timezone.utc),
            estimated_remaining_sec=0,
        )
        logger.info(
            "Job %s: %s — n_trials_done=%d, best_sharpe=%s",
            job_id, final_status, n_done_final, best_final,
        )

    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        logger.error("Job %s: FAILED — %s", job_id, error_msg, exc_info=True)
        _update_job(
            job_id,
            status="failed",
            error_message=error_msg[:500],
            finished_at=datetime.now(tz=timezone.utc),
        )


# ---------------------------------------------------------------------------
# POST /optimize
# ---------------------------------------------------------------------------

_OPTUNA_SUPPORTED_MODELS = {"xgboost", "xgboost_clf", "random_forest", "random_forest_clf"}


@router.post(
    "/optimize",
    response_model=OptimizeJobResponse,
    status_code=202,
    summary="Lanzar optimización de hiperparámetros con Optuna",
    responses={
        202: {"description": "Job lanzado."},
        429: {"description": "Rate limit excedido."},
        422: {"description": "Modelo no soportado o parámetros inválidos."},
    },
)
def launch_optimization(
    request: OptimizeRequest,
    current_user: dict = Depends(get_verified_user),
) -> OptimizeJobResponse:
    """
    Lanza un job de optimización Optuna en background (ThreadPoolExecutor).

    Salvaguardas:
      - 1 activo por usuario autenticado.
      - 2 activos globales.
      - Retorna HTTP 429 con Retry-After si se excede algún límite.
    """
    require_training_enabled()
    uid = current_user["id"]

    if request.model_name not in _OPTUNA_SUPPORTED_MODELS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Modelo '{request.model_name}' no es optimizable via Optuna. "
                f"Soportados: {sorted(_OPTUNA_SUPPORTED_MODELS)}."
            ),
        )

    n_trials = min(request.n_trials, MAX_N_TRIALS)

    # ── Rate limiting por usuario ─────────────────────────────────────────── #
    try:
        active_user = _count_active_for_user(uid)
    except Exception as exc:
        logger.error("Rate limit check (user) failed: %s", exc)
        raise HTTPException(status_code=503, detail="BD no disponible.") from exc

    if active_user >= MAX_CONCURRENT_SESSION:
        raise HTTPException(
            status_code=429,
            headers={"Retry-After": str(_estimate_retry_after())},
            detail={
                "error": "rate_limit_exceeded",
                "reason": "max_per_user",
                "retry_after_sec": _estimate_retry_after(),
            },
        )

    # ── Rate limiting global ─────────────────────────────────────────────── #
    try:
        active_global = _count_active_global()
    except Exception as exc:
        logger.error("Rate limit check (global) failed: %s", exc)
        raise HTTPException(status_code=503, detail="BD no disponible.") from exc

    if active_global >= MAX_CONCURRENT_GLOBAL:
        raise HTTPException(
            status_code=429,
            headers={"Retry-After": str(_estimate_retry_after())},
            detail={
                "error": "rate_limit_exceeded",
                "reason": "max_global",
                "retry_after_sec": _estimate_retry_after(),
            },
        )

    # ── Crear job en BD y lanzar thread ──────────────────────────────────── #
    # Contar trials acumulados en el estudio antes de crear el job.
    # Si el estudio no existe aún, devuelve 0.
    snap = _count_study_trials(
        request.model_name, request.granularity, request.horizon, request.task_type,
        user_id=uid,
    )

    try:
        job_id = _insert_job(
            owner_user_id=uid,
            model_name=request.model_name,
            granularity=request.granularity,
            horizon=request.horizon,
            task_type=request.task_type,
            n_trials=n_trials,
            n_trials_study_at_start=snap,
        )
    except Exception as exc:
        logger.error("No se pudo insertar job en BD: %s", exc)
        raise HTTPException(status_code=503, detail="Error al crear job.") from exc

    _get_executor().submit(
        _run_optimize_job,
        job_id=job_id,
        model_name=request.model_name,
        granularity=request.granularity,
        horizon=request.horizon,
        task_type=request.task_type,
        n_trials=n_trials,
        user_id=uid,
    )

    logger.info(
        "Job %s lanzado: %s/%s/h%d/%s, owner=%s, n_trials=%d",
        job_id, request.model_name, request.granularity, request.horizon,
        request.task_type, uid, n_trials,
    )

    return OptimizeJobResponse(
        job_id=job_id,
        status="pending",
        message=(
            f"Optimización de '{request.model_name}' ({request.granularity}, "
            f"h={request.horizon}) lanzada con {n_trials} trials. "
            f"Consulta el estado en GET /api/v1/models/optimize/{job_id}/status"
        ),
    )


# ---------------------------------------------------------------------------
# GET /optimize/{job_id}/status
# ---------------------------------------------------------------------------

@router.get(
    "/optimize/{job_id}/status",
    response_model=OptimizeStatusResponse,
    summary="Estado de un job de optimización",
    responses={404: {"description": "job_id no encontrado."}},
)
def optimize_status(
    job_id: str,
    current_user: dict = Depends(get_current_user),
) -> OptimizeStatusResponse:
    """Devuelve el estado actual del job: pending|running|done|failed|timeout|cancelled."""
    _parse_job_id(job_id)

    try:
        row = _get_job_row(job_id)
    except Exception as exc:
        logger.error("optimize_status: fallo consultando job %s: %s", job_id, exc, exc_info=True)
        raise HTTPException(status_code=503, detail="BD no disponible.") from exc

    if row is None or row["owner_user_id"] != current_user["id"]:
        raise _JOB_NOT_FOUND

    elapsed_sec = None
    if row["started_at"]:
        try:
            started = datetime.fromisoformat(row["started_at"])
            elapsed_sec = int((datetime.now(tz=timezone.utc) - started).total_seconds())
        except Exception:
            pass

    return OptimizeStatusResponse(
        job_id=row["job_id"],
        status=row["status"],
        n_trials_done=row["n_trials_done"],
        n_trials_total=row["n_trials_total"],
        n_trials_study_at_start=row.get("n_trials_study_at_start", 0),
        n_trials_this_session=row.get("n_trials_this_session", 0),
        best_sharpe=row["best_sharpe"],
        estimated_remaining_sec=row["estimated_remaining_sec"],
        started_at=row["started_at"] or "",
        elapsed_sec=elapsed_sec,
        error_message=row["error_message"],
    )


# ---------------------------------------------------------------------------
# DELETE /optimize/study  — destroy study completely (start from scratch)
# Must be declared BEFORE DELETE /optimize/{job_id} so FastAPI matches the
# literal path "study" before the parameterized {job_id} capture.
# ---------------------------------------------------------------------------

@router.delete(
    "/optimize/study",
    response_model=StudyDeleteResponse,
    summary="Destruir estudio Optuna completo (empezar desde cero)",
    description=(
        "Elimina el estudio Optuna y todos sus trials acumulados. "
        "Acción irreversible. La confirmación es responsabilidad del frontend."
    ),
    responses={
        200: {"description": "Estudio eliminado."},
        404: {"description": "El estudio no existe."},
        409: {"description": "Hay un job activo usando el estudio — cancelarlo primero."},
    },
)
def delete_study(
    model_name:  str = Query(description="Nombre del modelo."),
    granularity: str = Query(default="daily"),
    horizon:     int = Query(default=5, ge=1, le=252),
    task_type:   str = Query(default="regression"),
    current_user: dict = Depends(get_current_user),
) -> StudyDeleteResponse:
    """
    Destruye el estudio Optuna para el combo dado.

    No se puede usar mientras haya un job activo (status running/pending)
    porque Optuna lanzaría una excepción de concurrencia.
    """
    from optuna.storages import RDBStorage  # noqa: PLC0415
    import optuna  # noqa: PLC0415

    uid = current_user["id"]
    study_name = get_study_name(model_name, granularity, horizon, task_type, user_id=uid)

    # Verificar que no hay jobs activos propios para este combo
    try:
        active = _count_active_for_study(model_name, granularity, horizon, task_type, user_id=uid)
        if active > 0:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Hay {active} job(s) activo(s) para este estudio. "
                    "Cancélalos antes de eliminar el estudio."
                ),
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("No se pudo verificar jobs activos: %s", exc)

    # Cargar para contar trials, luego eliminar
    try:
        storage = RDBStorage(url=_get_storage_url())
        study = optuna.load_study(study_name=study_name, storage=storage)
        n_trials = len(study.trials)
    except Exception as exc:
        logger.warning("Estudio '%s' no encontrado: %s", study_name, exc, exc_info=True)
        raise HTTPException(
            status_code=404,
            detail=f"Estudio '{study_name}' no encontrado.",
        ) from exc

    try:
        optuna.delete_study(study_name=study_name, storage=RDBStorage(url=_get_storage_url()))
    except Exception as exc:
        logger.error("Error eliminando estudio '%s': %s", study_name, exc, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error eliminando estudio '{study_name}'.",
        ) from exc

    logger.info("Estudio '%s' eliminado (%d trials).", study_name, n_trials)
    return StudyDeleteResponse(
        deleted=True,
        study_name=study_name,
        n_trials_removed=n_trials,
    )


# ---------------------------------------------------------------------------
# DELETE /optimize/{job_id}
# ---------------------------------------------------------------------------

@router.delete(
    "/optimize/{job_id}",
    summary="Cancelar job de optimización",
    responses={
        200: {"description": "Cancelación solicitada."},
        404: {"description": "job_id no encontrado."},
        409: {"description": "El job ya está en estado terminal."},
    },
)
def cancel_optimization(
    job_id: str,
    current_user: dict = Depends(get_current_user),
) -> dict:
    """
    Solicita la cancelación cooperativa del job.

    Activa cancel_requested=True. El thread lo comprueba entre trials y
    detiene el estudio. El status cambia a 'cancelled' cuando el thread
    lo detecta (puede tardar hasta el tiempo de un trial, máx 5 min).
    """
    _parse_job_id(job_id)

    try:
        row = _get_job_row(job_id)
    except Exception as exc:
        logger.error("cancel_optimization: fallo consultando job %s: %s", job_id, exc, exc_info=True)
        raise HTTPException(status_code=503, detail="BD no disponible.") from exc

    if row is None or row["owner_user_id"] != current_user["id"]:
        raise _JOB_NOT_FOUND

    if row["status"] not in ("pending", "running"):
        raise HTTPException(
            status_code=409,
            detail=f"Job '{job_id}' ya está en estado terminal '{row['status']}'.",
        )

    try:
        _update_job(job_id, cancel_requested=True)
    except Exception as exc:
        logger.error("cancel_optimization: fallo actualizando job %s: %s", job_id, exc, exc_info=True)
        raise HTTPException(status_code=503, detail="BD no disponible.") from exc

    return {"job_id": job_id, "message": "Cancelación solicitada. El job se detendrá al terminar el trial actual."}


# ---------------------------------------------------------------------------
# GET /optimize/history
# ---------------------------------------------------------------------------

@router.get(
    "/optimize/history",
    response_model=List[OptimizeHistoryItem],
    summary="Historial de jobs del usuario",
)
def optimize_history(
    limit: int      = Query(default=20, ge=1, le=100),
    current_user: dict = Depends(get_current_user),
) -> List[OptimizeHistoryItem]:
    """Devuelve los últimos `limit` jobs del usuario autenticado, ordenados por started_at desc."""
    sql = text(
        """
        SELECT job_id::TEXT, model_name, granularity, horizon, task_type,
               status, n_trials_done, best_sharpe,
               started_at, finished_at
        FROM optuna_jobs
        WHERE owner_user_id = :uid
        ORDER BY started_at DESC
        LIMIT :lim
        """
    )
    try:
        with _engine.connect() as conn:
            rows = conn.execute(sql, {"uid": current_user["id"], "lim": limit}).fetchall()
    except Exception as exc:
        logger.error("optimize_history: fallo consultando BD: %s", exc, exc_info=True)
        raise HTTPException(status_code=503, detail="BD no disponible.") from exc

    return [
        OptimizeHistoryItem(
            job_id=r[0],
            model_name=r[1],
            granularity=r[2],
            horizon=r[3],
            task_type=r[4],
            status=r[5],
            n_trials_done=r[6],
            best_sharpe=float(r[7]) if r[7] is not None else None,
            started_at=r[8].isoformat() if r[8] else "",
            finished_at=r[9].isoformat() if r[9] else None,
        )
        for r in rows
    ]


# ---------------------------------------------------------------------------
# GET /optimize/study/trials  — trial history for convergence chart
# NOTE: FastAPI resolves literal routes before parameterized, so this
#       does NOT conflict with GET /optimize/{job_id}/status.
# ---------------------------------------------------------------------------

@router.get(
    "/optimize/study/trials",
    response_model=StudyTrialsResponse,
    summary="Historial de trials de un estudio Optuna",
    description=(
        "Devuelve el array de trials para el gráfico de convergencia. "
        "Incluye state=PRUNED (value=null) para visualizar trials podados."
    ),
    responses={404: {"description": "El estudio no existe todavía."}},
)
def get_study_trials(
    model_name:  str = Query(description="Nombre del modelo."),
    granularity: str = Query(default="daily"),
    horizon:     int = Query(default=5, ge=1, le=252),
    task_type:   str = Query(default="regression"),
    current_user: dict = Depends(get_current_user),
) -> StudyTrialsResponse:
    """Devuelve el historial de trials del estudio para el chart de convergencia.

    Solo LEE: si el estudio no existe todavia no lo crea (evita estudios
    vacios fantasma por cada combo navegado).
    """
    try:
        from optuna.storages import RDBStorage  # noqa: PLC0415
        import optuna  # noqa: PLC0415

        study_name = get_study_name(model_name, granularity, horizon, task_type, user_id=current_user["id"])
        storage = RDBStorage(url=_get_storage_url())
        study = optuna.load_study(study_name=study_name, storage=storage)
    except Exception as exc:
        logger.warning(
            "get_study_trials: estudio no encontrado para %s/%s/h%d/%s: %s",
            model_name, granularity, horizon, task_type, exc, exc_info=True,
        )
        raise HTTPException(
            status_code=404,
            detail=f"Estudio no encontrado para {model_name}/{granularity}/h{horizon}/{task_type}.",
        ) from exc

    trials_data: List[StudyTrialItem] = []
    best_so_far: float = float("-inf")

    for t in study.trials:
        v = t.value if t.value is not None else None
        if v is not None and v > best_so_far:
            best_so_far = v
        trials_data.append(StudyTrialItem(
            number=t.number,
            value=v,
            state=t.state.name,
            best_so_far=best_so_far if best_so_far > float("-inf") else None,
        ))

    best_val: Optional[float] = None
    try:
        if study.best_trial:
            best_val = study.best_value
    except Exception:
        pass

    return StudyTrialsResponse(
        study_name=study.study_name,
        n_trials=len(study.trials),
        best_value=best_val,
        trials=trials_data,
    )


# ---------------------------------------------------------------------------
# GET /optimize/study/best_params
# ---------------------------------------------------------------------------

@router.get(
    "/optimize/study/best_params",
    response_model=StudyBestParamsResponse,
    summary="Mejores hiperparámetros del estudio Optuna",
    responses={404: {"description": "No hay estudio o no tiene trials completos."}},
)
def get_study_best_params(
    model_name:  str = Query(description="Nombre del modelo."),
    granularity: str = Query(default="daily"),
    horizon:     int = Query(default=5, ge=1, le=252),
    task_type:   str = Query(default="regression"),
    current_user: dict = Depends(get_current_user),
) -> StudyBestParamsResponse:
    """Devuelve los mejores hiperparámetros del estudio para cargar en el editor."""
    uid = current_user["id"]
    params = get_best_params_from_study(model_name, granularity, horizon, task_type, DB_URL, user_id=uid)
    if params is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No hay hiperparámetros optimizados para "
                f"{model_name}/{granularity}/h{horizon}/{task_type}. "
                "Lanza una optimización primero."
            ),
        )

    # Solo LEE: no crear estudio si por alguna razon no se puede cargar
    # (params ya confirmo que el estudio existe con trials completos).
    try:
        from optuna.storages import RDBStorage  # noqa: PLC0415
        import optuna  # noqa: PLC0415

        study_name = get_study_name(model_name, granularity, horizon, task_type, user_id=uid)
        storage = RDBStorage(url=_get_storage_url())
        _study = optuna.load_study(study_name=study_name, storage=storage)
        best_val = _study.best_value
        n_trials = len(_study.trials)
        study_name = _study.study_name
    except Exception:
        best_val = 0.0
        n_trials = 0
        study_name = get_study_name(model_name, granularity, horizon, task_type, user_id=uid)

    return StudyBestParamsResponse(
        study_name=study_name,
        params=params,
        best_value=best_val,
        n_trials=n_trials,
    )
