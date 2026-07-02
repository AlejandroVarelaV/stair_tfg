"""
api/routers/models.py
======================
Endpoints de gestión y reentrenamiento de modelos ML.

ENDPOINTS:
  GET  /api/v1/models/list
  GET  /api/v1/models/performance
  POST /api/v1/models/retrain
  GET  /api/v1/models/retrain/{job_id}
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional

import numpy as np

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from api.schemas import (
    ModelInfo,
    ModelListResponse,
    ModelPerformanceItem,
    ModelPerformanceResponse,
    ModelPeriodPerformance,
    ModelShapImportanceResponse,
    PerformanceByPeriodResponse,
    PeriodPerformanceItem,
    RetrainJobResponse,
    RetrainRequest,
    RetrainStatusResponse,
    ShapFeature,
)
from api.training_guard import require_training_enabled
from api.workers import create_job, get_job, run_retrain_job

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Models"])

# ---------------------------------------------------------------------------
# Configuración leída del entorno (override en tests con env vars)
# ---------------------------------------------------------------------------
DB_URL    = os.getenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/sp500")
MODEL_DIR = os.getenv("MODEL_DIR", "models/")

# Single shared engine — connection pool reused across all requests in this module.
# pool_pre_ping validates connections before use (handles server-side timeouts).
_engine: Engine = create_engine(DB_URL, pool_pre_ping=True)


# =========================================================================== #
# GET /list                                                                     #
# =========================================================================== #


@router.get(
    "/list",
    response_model=ModelListResponse,
    summary="Lista de modelos disponibles",
    description=(
        "Devuelve todos los modelos registrados en MODEL_REGISTRY con su metadata "
        "estática (task_type, hiperparámetros por defecto). "
        "Usar para poblar el selector de modelos del dashboard."
    ),
)
def list_models() -> ModelListResponse:
    """
    Lista todos los modelos disponibles en el registro.

    No requiere parámetros. No hace llamadas a la base de datos.
    Respuesta instantánea — resultado de MODEL_REGISTRY.
    """
    from data_pipeline.ml.models.registry import list_models as _list_models  # noqa: PLC0415

    raw = _list_models()
    models = [ModelInfo(**m) for m in raw]
    return ModelListResponse(total=len(models), models=models)


# =========================================================================== #
# GET /performance                                                              #
# =========================================================================== #


@router.get(
    "/performance",
    response_model=ModelPerformanceResponse,
    summary="Comparativa de métricas OOS",
    description=(
        "Devuelve la tabla comparativa de directional_accuracy y métricas OOS "
        "de los modelos desplegados (is_deployed=TRUE) para los criterios dados. "
        "Ordenada por oos_sharpe descendente. "
        "Usar para el panel de comparativa de modelos del dashboard."
    ),
)
def model_performance(
    ticker:      str = Query(default="SPY", description="Activo financiero."),
    granularity: str = Query(default="daily", description="daily | weekly | monthly."),
    horizon:     int = Query(default=1, ge=1, le=252, description="Horizonte de predicción."),
) -> ModelPerformanceResponse:
    """
    Lee de model_runs (is_deployed=TRUE) para el slot ticker/granularity/horizon.
    Una fila por modelo, incluyendo baseline_mean. Sin cargar ningún pkl.
    Slots sin desplegados → n_models=0, models=[].
    """
    query = text("""
        SELECT
            model_name, task_type,
            trained_at, n_train_samples,
            directional_acc,
            oos_sharpe, oos_mae, oos_rmse, oos_r2,
            oos_roc_auc, oos_f1, oos_mcc,
            oos_brier_score, oos_accuracy,
            oos_brier_score_raw, oos_brier_score_calibrated,
            oos_recall_bearish,
            run_tag, is_deployed, is_degenerate, low_signal, is_calibrated
        FROM model_runs
        WHERE ticker      = :ticker
          AND granularity = :granularity
          AND horizon     = :horizon
          AND is_deployed = TRUE
          AND status      = 'ok'
        ORDER BY oos_sharpe DESC NULLS LAST
    """)

    try:
        with _engine.connect() as conn:
            rows = conn.execute(
                query,
                {"ticker": ticker, "granularity": granularity, "horizon": horizon},
            ).fetchall()
    except Exception as exc:
        logger.error("Error consultando model_runs para performance: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    items = []
    for row in rows:
        # Build oos_metrics dict with the same keys the pkl-based path used.
        # NULL values are omitted (same behaviour as before).
        def _f(v):  # noqa: E731
            return float(v) if v is not None else None

        raw = {
            "sharpe_ratio_oos":        _f(row.oos_sharpe),
            "directional_accuracy":    _f(row.directional_acc),
            "mae":                     _f(row.oos_mae),
            "rmse":                    _f(row.oos_rmse),
            "r2":                      _f(row.oos_r2),
            "roc_auc":                 _f(row.oos_roc_auc),
            "f1":                      _f(row.oos_f1),
            "mcc":                     _f(row.oos_mcc),
            "brier_score":             _f(row.oos_brier_score),
            "accuracy":                _f(row.oos_accuracy),
            "brier_score_raw":         _f(row.oos_brier_score_raw),
            "brier_score_calibrated":  _f(row.oos_brier_score_calibrated),
            "recall_bearish":          _f(row.oos_recall_bearish),
        }
        oos_metrics = {k: v for k, v in raw.items() if v is not None}

        trained_at_str = (
            row.trained_at.isoformat()
            if hasattr(row.trained_at, "isoformat")
            else str(row.trained_at)
        )

        items.append(ModelPerformanceItem(
            model_name=row.model_name,
            task_type=row.task_type,
            directional_acc=float(row.directional_acc) if row.directional_acc is not None else 0.0,
            oos_metrics=oos_metrics,
            trained_at=trained_at_str,
            n_train_samples=row.n_train_samples or 0,
            run_tag=row.run_tag,
            is_deployed=row.is_deployed,
            is_degenerate=row.is_degenerate,
            low_signal=row.low_signal,
            is_calibrated=row.is_calibrated,
        ))

    best = items[0].model_name if items else None
    return ModelPerformanceResponse(
        ticker=ticker,
        granularity=granularity,
        horizon=horizon,
        n_models=len(items),
        models=items,
        best_model=best,
    )


# =========================================================================== #
# POST /retrain                                                                 #
# =========================================================================== #


@router.post(
    "/retrain",
    response_model=RetrainJobResponse,
    status_code=202,
    summary="Lanzar reentrenamiento en background",
    description=(
        "Inicia el reentrenamiento de un modelo específico con los parámetros "
        "indicados. La respuesta es inmediata (<200ms) con un job_id. "
        "Consulta el estado con GET /api/v1/models/retrain/{job_id}."
    ),
    responses={
        202: {"description": "Job lanzado correctamente."},
        422: {"description": "Parámetros inválidos (model_name, granularity, horizon, etc.)."},
    },
)
def retrain_model(
    request: RetrainRequest,
    background_tasks: BackgroundTasks,
) -> RetrainJobResponse:
    """
    Lanza el reentrenamiento en un BackgroundTask de FastAPI.

    El job se registra en el job_store en estado 'queued' y se devuelve
    el job_id al cliente antes de que empiece el entrenamiento.
    El entrenamiento real ocurre en background (mismo proceso, thread separado).
    """
    require_training_enabled()
    job_id = create_job(
        model_name=request.model_name,
        ticker=request.ticker,
        granularity=request.granularity,
        horizon=request.horizon,
    )

    background_tasks.add_task(
        run_retrain_job,
        job_id=job_id,
        model_name=request.model_name,
        ticker=request.ticker,
        granularity=request.granularity,
        horizon=request.horizon,
        task_type=request.task_type,
        n_splits=request.n_splits,
        model_params=request.params,
        db_url=DB_URL,
        model_dir=MODEL_DIR,
        use_hpo=request.use_hpo,
        hpo_n_trials=request.hpo_n_trials,
    )

    logger.info(
        "Reentrenamiento lanzado: job_id=%s, model=%s, ticker=%s, h=%d",
        job_id, request.model_name, request.ticker, request.horizon,
    )

    return RetrainJobResponse(
        job_id=job_id,
        model_name=request.model_name,
        ticker=request.ticker,
        granularity=request.granularity,
        horizon=request.horizon,
        status="queued",
        message=(
            f"Reentrenamiento de '{request.model_name}' para {request.ticker} "
            f"(h={request.horizon}d) lanzado. "
            f"Consulta el estado en GET /api/v1/models/retrain/{job_id}"
        ),
    )


# =========================================================================== #
# GET /{model_name}/feature-importance                                          #
# =========================================================================== #

_TREE_MODELS        = {"random_forest", "xgboost", "random_forest_clf", "xgboost_clf"}
_LINEAR_MODELS      = {"ridge", "lasso"}
_NO_FEATURE_MODELS  = {"baseline_mean"}
_PERMUTATION_MODELS = {"lstm", "gru"}


@router.get(
    "/{model_name}/feature-importance",
    response_model=ModelShapImportanceResponse,
    summary="Importancia de features (SHAP, coeficientes, permutation, o nula según familia)",
    description=(
        "Devuelve la importancia de las features para un modelo dado: "
        "SHAP para árboles, coeficientes normalizados para modelos lineales, "
        "permutation importance para lstm/gru, vacío para baseline. "
        "stacking_clf devuelve 404 (explicabilidad compuesta no implementada)."
    ),
    responses={
        404: {"description": "Modelo no soportado o sin datos de importancia."},
    },
)
def feature_importance(
    model_name: str,
    ticker: Optional[str] = Query(
        default=None,
        description="Filtrar por activo. None = todos los tickers.",
    ),
) -> ModelShapImportanceResponse:
    if model_name in _TREE_MODELS:
        return _feature_importance_db(model_name, ticker, method="shap")

    if model_name in _PERMUTATION_MODELS:
        return _feature_importance_db(model_name, ticker, method="permutation_importance")

    if model_name in _LINEAR_MODELS:
        return _feature_importance_linear(model_name, ticker or "SPY")

    if model_name in _NO_FEATURE_MODELS:
        return ModelShapImportanceResponse(
            model_name=model_name,
            ticker=ticker,
            method="no_features",
            n_folds_total=1,
            features=[],
        )

    raise HTTPException(
        status_code=404,
        detail=(
            f"Modelo '{model_name}' no soporta feature importance. "
            "Soportados: árboles (SHAP), lineales (coef), lstm/gru (permutation), "
            "baseline (nulo). stacking_clf: explicabilidad compuesta no implementada."
        ),
    )


def _feature_importance_db(
    model_name: str,
    ticker: Optional[str],
    method: str,
) -> ModelShapImportanceResponse:
    """
    Query genérica sobre model_shap_importance filtrada por method.
    Devuelve top 10 features promediadas sobre folds del run más reciente.
    Usada para SHAP (árboles) y permutation_importance (lstm/gru).
    """
    sql = text("""
        WITH latest_runs AS (
            SELECT DISTINCT ON (model_name, ticker)
                id
            FROM model_runs
            WHERE model_name = :model_name
              AND (:ticker IS NULL OR ticker = :ticker)
            ORDER BY model_name, ticker, created_at DESC
        )
        SELECT
            msi.feature_name,
            AVG(msi.mean_abs_shap)         AS avg_importance,
            COUNT(DISTINCT msi.fold_index) AS n_folds
        FROM model_shap_importance msi
        INNER JOIN latest_runs lr ON msi.model_run_id = lr.id
        WHERE msi.method = :method
        GROUP BY msi.feature_name
        ORDER BY avg_importance DESC
        LIMIT 10
    """)
    count_sql = text("""
        WITH latest_runs AS (
            SELECT DISTINCT ON (model_name, ticker)
                id
            FROM model_runs
            WHERE model_name = :model_name
              AND (:ticker IS NULL OR ticker = :ticker)
            ORDER BY model_name, ticker, created_at DESC
        )
        SELECT COUNT(DISTINCT msi.fold_index)
        FROM model_shap_importance msi
        INNER JOIN latest_runs lr ON msi.model_run_id = lr.id
        WHERE msi.method = :method
    """)

    try:
        params = {"model_name": model_name, "ticker": ticker, "method": method}
        with _engine.connect() as conn:
            rows      = conn.execute(sql,       params).fetchall()
            count_row = conn.execute(count_sql, params).fetchone()
    except Exception as exc:
        logger.error("Error consultando model_shap_importance (%s): %s", method, exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if not rows:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No se encontraron datos de importancia (method='{method}') "
                f"para '{model_name}'"
                + (f", ticker='{ticker}'" if ticker else "")
                + ". Reentrena el modelo para generar estos datos."
            ),
        )

    features = [
        ShapFeature(
            feature_name=row[0],
            mean_abs_shap=float(row[1]),
            rank=rank,
            n_folds=int(row[2]),
        )
        for rank, row in enumerate(rows, start=1)
    ]
    n_folds_total = int(count_row[0]) if count_row and count_row[0] else 0
    return ModelShapImportanceResponse(
        model_name=model_name,
        ticker=ticker,
        method=method,
        n_folds_total=n_folds_total,
        features=features,
    )


def _feature_importance_linear(
    model_name: str,
    ticker: str,
) -> ModelShapImportanceResponse:
    """
    Carga el modelo lineal serializado más reciente y devuelve |coef_|
    normalizados a [0, 1]. Prueba horizon=21, luego 5, luego 1 (daily).
    Para Lasso filtra coeficientes con |coef_| < 1e-8 antes de normalizar.
    """
    from data_pipeline.ml.serialization import get_best_model  # noqa: PLC0415

    model_obj = None
    for horizon in (21, 5, 1):
        try:
            model_obj, _meta = get_best_model(
                ticker=ticker,
                granularity="daily",
                horizon=horizon,
                model_name=model_name,
            )
            break
        except Exception:
            continue

    if model_obj is None:
        raise HTTPException(
            status_code=404,
            detail=f"No se encontró modelo entrenado de '{model_name}' para {ticker}.",
        )

    sk_model      = getattr(model_obj, "_model", None)
    feature_names = getattr(model_obj, "_feature_names", None)

    if sk_model is None or feature_names is None:
        raise HTTPException(
            status_code=500,
            detail=f"Modelo '{model_name}' cargado pero sin _model o _feature_names.",
        )

    coefs = np.abs(sk_model.coef_)
    names = list(feature_names)

    # Para Lasso filtramos los ≈0 (selección automática de Tibshirani 1996)
    if model_name == "lasso":
        mask  = coefs > 1e-8
        if not mask.any():
            return ModelShapImportanceResponse(
                model_name=model_name,
                ticker=ticker,
                method="linear_coefficients",
                n_folds_total=1,
                features=[],
            )
        coefs = coefs[mask]
        names = [n for n, m in zip(names, mask) if m]

    max_coef   = coefs.max() if coefs.max() > 0 else 1.0
    normalized = coefs / max_coef

    pairs = sorted(zip(names, normalized.tolist()), key=lambda x: -x[1])[:10]

    features = [
        ShapFeature(
            feature_name=fn,
            mean_abs_shap=float(c),
            rank=i + 1,
            n_folds=1,
        )
        for i, (fn, c) in enumerate(pairs)
    ]

    return ModelShapImportanceResponse(
        model_name=model_name,
        ticker=ticker,
        method="linear_coefficients",
        n_folds_total=1,
        features=features,
    )


# =========================================================================== #
# GET /performance/by-period                                                    #
# =========================================================================== #


@router.get(
    "/performance/by-period",
    response_model=PerformanceByPeriodResponse,
    summary="Rendimiento de modelos por régimen de mercado",
    description=(
        "Devuelve las métricas OOS de cada modelo desagregadas por año natural "
        "y por régimen de mercado nombrado (dotcom bust, GFC, COVID, etc.). "
        "Permite comparar la robustez de los modelos en distintos entornos de mercado. "
        "Los datos se generan durante el walk-forward y se almacenan en "
        "model_performance_by_period."
    ),
    responses={
        404: {"description": "No hay datos de periodos para los criterios dados."},
    },
)
def performance_by_period(
    ticker:      str = Query(default="SPY", description="Activo financiero."),
    granularity: str = Query(default="daily", description="daily | weekly | monthly."),
    horizon:     int = Query(default=1, ge=1, le=252, description="Horizonte de predicción."),
) -> PerformanceByPeriodResponse:
    """
    Carga métricas por periodo desde model_performance_by_period para los
    modelos que coincidan con ticker/granularity/horizon.

    Los periodos se calculan durante train_and_evaluate() y se guardan por
    retrain_all(). Si no hay datos (modelos no entrenados o migración 013
    no aplicada), devuelve 404.

    NOTA: model_runs y model_performance_by_period acumulan historia de todos
    los reentrenamientos. Esta query devuelve solo los datos del run más
    reciente por (model_name, ticker, granularity, horizon).
    """
    # DISTINCT ON requiere que las columnas del grupo preceden a created_at DESC
    # en ORDER BY para seleccionar el run más reciente de cada modelo.
    query = text(
        """
        WITH latest_runs AS (
            SELECT DISTINCT ON (model_name, ticker, granularity, horizon)
                id, model_name, ticker, granularity, horizon
            FROM model_runs
            WHERE ticker      = :ticker
              AND granularity = :granularity
              AND horizon     = :horizon
              AND status      = 'ok'
            ORDER BY model_name, ticker, granularity, horizon, created_at DESC
        )
        SELECT
            lr.model_name,
            mp.period_label,
            mp.period_type,
            mp.period_start::TEXT,
            mp.period_end::TEXT,
            mp.n_predictions,
            mp.directional_accuracy,
            mp.auc_roc,
            mp.mae,
            mp.mean_predicted,
            mp.mean_actual
        FROM latest_runs lr
        INNER JOIN model_performance_by_period mp ON mp.model_run_id = lr.id
        WHERE mp.n_predictions > 0
        ORDER BY lr.model_name, mp.period_type DESC, mp.period_start
        """
    )

    try:
        with _engine.connect() as conn:
            rows = conn.execute(
                query,
                {"ticker": ticker, "granularity": granularity, "horizon": horizon},
            ).fetchall()
    except Exception as exc:
        logger.error("Error al consultar model_performance_by_period: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if not rows:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No hay datos de periodos para ticker='{ticker}', "
                f"granularity='{granularity}', horizon={horizon}. "
                "Lanza un reentrenamiento con POST /api/v1/models/retrain "
                "o verifica que la migración 013 está aplicada."
            ),
        )

    # Agrupar por model_name
    from collections import defaultdict  # noqa: PLC0415
    grouped: dict = defaultdict(list)
    for row in rows:
        grouped[row[0]].append(
            PeriodPerformanceItem(
                period_label=row[1],
                period_type=row[2],
                period_start=row[3],
                period_end=row[4],
                n_predictions=row[5],
                directional_accuracy=row[6],
                auc_roc=row[7],
                mae=row[8],
                mean_predicted=row[9],
                mean_actual=row[10],
            )
        )

    models_out = [
        ModelPeriodPerformance(
            model_name=mn,
            ticker=ticker,
            horizon=horizon,
            periods=periods,
            n_periods=len(periods),
        )
        for mn, periods in sorted(grouped.items())
    ]

    return PerformanceByPeriodResponse(
        ticker=ticker,
        granularity=granularity,
        horizon=horizon,
        n_models=len(models_out),
        models=models_out,
    )


# =========================================================================== #
# GET /retrain/{job_id}                                                         #
# =========================================================================== #


@router.get(
    "/retrain/{job_id}",
    response_model=RetrainStatusResponse,
    summary="Estado de un job de reentrenamiento",
    description="Devuelve el estado actual del job: queued | running | done | error.",
    responses={404: {"description": "job_id no encontrado."}},
)
def retrain_status(job_id: str) -> RetrainStatusResponse:
    """
    Consulta el estado de un job de reentrenamiento por su job_id.

    Cuando status='done', el campo result incluye directional_acc,
    oos_metrics y model_path del modelo entrenado.
    """
    job = get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=404,
            detail=f"Job '{job_id}' no encontrado. "
                   "Puede que la API se haya reiniciado desde que se lanzó.",
        )

    return RetrainStatusResponse(
        job_id=job_id,
        model_name=job["model_name"],
        ticker=job["ticker"],
        status=job["status"],
        progress=job.get("progress"),
        result=job.get("result"),
        error=job.get("error"),
        started_at=job.get("started_at"),
        completed_at=job.get("completed_at"),
    )
