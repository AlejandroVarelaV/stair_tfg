"""
api/routers/predictions.py
============================
Endpoints de predicción de retornos.

ENDPOINTS:
  GET  /api/v1/predictions/latest
  GET  /api/v1/predictions/history
  GET  /api/v1/predictions/forward
  POST /api/v1/predictions/model
"""

from __future__ import annotations

import logging
import os
from datetime import date, datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from api.auth.dependencies import get_current_user
from api.schemas import (
    ClassificationPrediction,
    CombinedPredictionResponse,
    ForwardPredictionResponse,
    ForwardPredictionStep,
    ModelPredictionRequest,
    ModelPredictionResponse,
    ModelRunInfo,
    ModelRunPrediction,
    PredictionHistoryItem,
    PredictionHistoryResponse,
    PredictionResponse,
    PriceBar,
    RegressionPrediction,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Predictions"])

DB_URL    = os.getenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/sp500")
MODEL_DIR = os.getenv("MODEL_DIR", "models/")

_engine: Engine = create_engine(DB_URL, pool_pre_ping=True)

# Nº de barras recientes devueltas en el historial del gráfico.
_HISTORY_BARS = 120


# =========================================================================== #
# GET /latest                                                                   #
# =========================================================================== #


@router.get(
    "/latest",
    response_model=PredictionResponse,
    summary="Predicción más reciente",
    description=(
        "Devuelve la predicción más reciente del mejor modelo disponible "
        "para el activo, granularidad y horizonte dados. "
        "'Mejor' = mayor directional_accuracy OOS. "
        "Si se especifica model_name, usa ese modelo (versión más reciente entrenada)."
    ),
    responses={
        404: {"description": "No hay modelos entrenados para los criterios dados."},
        422: {"description": "Parámetros inválidos."},
    },
)
def get_latest_prediction(
    ticker:      str           = Query(default="SPY"),
    model_name:  str | None    = Query(default=None, description="None = mejor modelo disponible."),
    granularity: str           = Query(default="daily"),
    horizon:     int           = Query(default=1, ge=1, le=252),
    as_of_date:  date | None   = Query(default=None, description="Fecha de referencia. None = hoy."),
) -> PredictionResponse:
    """
    Carga el mejor modelo disponible y genera la predicción más reciente.

    Usa ml_contract.predict() para garantizar la misma lógica de
    as_of_date y n_steps que el resto del pipeline.
    """
    from data_pipeline.ml.exceptions import HorizonTooLargeError  # noqa: PLC0415
    from data_pipeline.ml.ml_contract import predict as contract_predict  # noqa: PLC0415
    from data_pipeline.ml.serialization import get_best_model  # noqa: PLC0415

    # ── Cargar el mejor modelo ───────────────────────────────────────── #
    try:
        model, metadata = get_best_model(
            ticker=ticker,
            granularity=granularity,
            horizon=horizon,
            model_name=model_name,
            model_dir=MODEL_DIR,
        )
    except (FileNotFoundError, ValueError) as exc:
        # FileNotFoundError de get_best_model() puede incluir la ruta completa
        # de MODEL_DIR y, en el peor caso, el texto de una excepción de joblib
        # al deserializar un .pkl corrupto — no es un mensaje "propio" seguro
        # de reflejar tal cual.
        logger.warning(
            "get_best_model() sin candidatos para %s/%s/h%d/%s: %s",
            ticker, granularity, horizon, model_name, exc, exc_info=True,
        )
        raise HTTPException(
            status_code=404,
            detail=f"No se encontró modelo entrenado para {ticker} (h={horizon}d).",
        )

    # ── Generar predicción vía ml_contract ───────────────────────────── #
    try:
        result_df = contract_predict(
            model=model,
            metadata=metadata.to_dict(),
            db_url=DB_URL,
            as_of_date=as_of_date,
            n_steps=1,
        )
    except HorizonTooLargeError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.error("Error en predict(): %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Error al generar predicción.")

    row = result_df.iloc[0]
    return PredictionResponse(
        ticker=ticker,
        model_name=metadata.model_name,
        granularity=granularity,
        horizon=horizon,
        task_type=metadata.task_type,
        prediction_date=row["prediction_date"],
        target_date=row["target_date"],
        predicted_return=float(row["predicted_return"]),
        directional_acc=metadata.directional_acc,
        trained_at=metadata.trained_at,
    )


# =========================================================================== #
# GET /history                                                                  #
# =========================================================================== #


@router.get(
    "/history",
    response_model=PredictionHistoryResponse,
    summary="Serie histórica de predicciones OOS",
    description=(
        "Reconstruye la serie histórica de predicciones out-of-sample "
        "del walk-forward del modelo. Permite visualizar cómo habría "
        "predicho el modelo en cada punto del pasado y compararlo "
        "con el retorno real."
    ),
    responses={
        404: {"description": "Modelo no encontrado."},
        422: {"description": "Rango de fechas inválido."},
    },
)
def get_prediction_history(
    ticker:      str  = Query(default="SPY"),
    model_name:  str  = Query(default="xgboost"),
    granularity: str  = Query(default="daily"),
    horizon:     int  = Query(default=1, ge=1, le=252),
    start:       date = Query(description="Inicio del rango histórico."),
    end:         date = Query(description="Fin del rango histórico."),
) -> PredictionHistoryResponse:
    """
    Genera predicciones históricas usando el modelo entrenado sobre
    cada punto del rango [start, end] con los datos disponibles hasta ese día.

    NOTA: Esto es una reconstrucción post-hoc con el modelo ya entrenado
    (no un walk-forward real). Para resultados OOS genuinos usar las
    métricas de /performance. Este endpoint es principalmente para
    visualización en el dashboard.
    """
    from data_pipeline.ml.ml_contract import _reconstruct_inference_X, apply_scaler_state  # noqa: PLC0415
    from data_pipeline.ml.serialization import get_best_model      # noqa: PLC0415

    if start >= end:
        raise HTTPException(status_code=422, detail="start debe ser anterior a end.")

    # ── Cargar modelo ────────────────────────────────────────────────── #
    try:
        model, metadata = get_best_model(
            ticker=ticker,
            granularity=granularity,
            horizon=horizon,
            model_name=model_name,
            model_dir=MODEL_DIR,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.warning(
            "get_best_model() sin candidatos para %s/%s/h%d/%s: %s",
            ticker, granularity, horizon, model_name, exc, exc_info=True,
        )
        raise HTTPException(
            status_code=404,
            detail=f"No se encontró modelo entrenado para {ticker} (h={horizon}d).",
        )

    # ── Cargar features en el rango ──────────────────────────────────── #
    # _reconstruct_inference_X y no load_feature_matrix: ridge/lasso/lstm/gru
    # tienen columnas *_available en feature_cols que no existen en la BD.
    try:
        X, y, dates = _reconstruct_inference_X(
            db_url=DB_URL,
            ticker=ticker,
            granularity=granularity,
            horizon=horizon,
            feature_cols=metadata.feature_cols,
            nan_passthrough_cols=metadata.nan_passthrough_cols,
            imputation_mechanism=metadata.imputation_mechanism,
            imputation_constants=metadata.imputation_constants,
        )
    except Exception as exc:
        logger.error("Error cargando features para history: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Error al cargar datos.")

    X = apply_scaler_state(X, metadata.scaler_state)

    # ── Filtrar por rango de fechas ──────────────────────────────────── #
    mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    if not mask.any():
        raise HTTPException(
            status_code=404,
            detail=f"No hay datos disponibles entre {start} y {end}.",
        )

    X_range = X.loc[mask]
    y_range = y.loc[mask]
    dates_range = dates[mask]

    # ── Generar predicciones batch ───────────────────────────────────── #
    try:
        preds = model.predict(X_range)
    except Exception as exc:
        logger.error("Error en model.predict() para history: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Error al predecir.")

    # ── Construir serie ──────────────────────────────────────────────── #
    y_vals = y_range.values
    series = []
    for i, (dt, pred, actual) in enumerate(zip(dates_range, preds, y_vals)):
        if np.isnan(actual):
            correct = None
        elif metadata.task_type == "classification":
            # S2: para clasificación pred es P(subida) ∈ [0,1] (LSTM) o etiqueta {0,1} (XGBoost).
            # np.sign(pred) siempre devuelve 1 para cualquier valor positivo, por lo que
            # la comparación sign(pred)==sign(actual) mide el % histórico de días alcistas
            # del SPY — no la calidad del modelo. La comparación correcta es:
            #   señal alcista (pred > 0.5) vs retorno real positivo (actual > 0).
            correct = bool((pred > 0.5) == (actual > 0))
        else:
            # Regresión: el signo del retorno predicho debe coincidir con el real.
            correct = bool(np.sign(pred) == np.sign(actual))

        series.append(PredictionHistoryItem(
            date=dt.date(),
            predicted_return=float(pred),
            actual_return=float(actual) if not np.isnan(actual) else None,
            correct_direction=correct,
        ))

    return PredictionHistoryResponse(
        ticker=ticker,
        model_name=metadata.model_name,
        granularity=granularity,
        horizon=horizon,
        start=start,
        end=end,
        n_points=len(series),
        series=series,
    )


# =========================================================================== #
# GET /forward                                                                  #
# =========================================================================== #


@router.get(
    "/forward",
    response_model=ForwardPredictionResponse,
    summary="Predicción multi-step hacia el futuro",
    description=(
        "Genera n_steps predicciones consecutivas desde hoy hasta un máximo de "
        "100 pasos. Para n_steps > 63 la respuesta incluye un warning explícito "
        "sobre baja fiabilidad estadística."
    ),
    responses={
        404: {"description": "No hay modelos entrenados para los criterios dados."},
        422: {"description": "Parámetros inválidos (n_steps > 100)."},
    },
)
def get_forward_predictions(
    ticker:      str           = Query(default="SPY"),
    model_name:  Optional[str] = Query(default=None, description="None = mejor modelo por directional_acc."),
    granularity: str           = Query(default="daily"),
    horizon:     int           = Query(default=1, ge=1, le=252),
    n_steps:     int           = Query(default=1, ge=1, le=100),
) -> ForwardPredictionResponse:
    """
    Genera n_steps predicciones consecutivas hacia el futuro.

    Usa iterated forecasting: el mismo modelo se aplica n_steps veces.
    A partir del paso 2, los features del futuro se aproximan con los del
    último día histórico disponible (congelación de features). La fiabilidad
    decrece con n_steps.

    Enfoque A — Iterated forecasting (implementado):
      El mismo modelo h-step se aplica n_steps veces. Los features se
      congelan en el último día real disponible. Limitación: a partir del
      paso 2 los features son un proxy estático del futuro.

    Enfoque B — Direct forecasting (trabajo futuro):
      Entrenar un modelo específico para cada horizonte compuesto.
      Más correcto pero requiere entrenamiento separado por horizonte.

    Se usa el Enfoque A por simplicidad y disponibilidad de modelos.
    Para n_steps > 63 la respuesta incluye un warning explícito.
    """
    from data_pipeline.ml.ml_contract import _reconstruct_inference_X, apply_scaler_state  # noqa: PLC0415
    from data_pipeline.ml.serialization import get_best_model           # noqa: PLC0415

    # ── Cargar el mejor modelo (o el especificado) ───────────────────── #
    try:
        model, metadata = get_best_model(
            ticker=ticker,
            granularity=granularity,
            horizon=horizon,
            model_name=model_name,
            model_dir=MODEL_DIR,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.warning(
            "get_best_model() sin candidatos para %s/%s/h%d/%s: %s",
            ticker, granularity, horizon, model_name, exc, exc_info=True,
        )
        raise HTTPException(
            status_code=404,
            detail=f"No se encontró modelo entrenado para {ticker} (h={horizon}d).",
        )

    feature_cols = metadata.feature_cols
    task_type    = metadata.task_type

    # ── Cargar features históricas y reconstruir columnas _available ─── #
    # load_feature_matrix() falla para modelos con imputation_mechanism=
    # "median_fold_aware" (lasso, ridge, lstm, gru) porque su feature_cols
    # incluye columnas *_available que no existen en la BD.
    # _reconstruct_inference_X las añade en-memoria desde imputation_constants,
    # replicando exactamente lo que hizo el entrenamiento.
    # Para xgboost/rf/baseline (sin _available) el comportamiento es idéntico.
    try:
        X, _y, dates = _reconstruct_inference_X(
            db_url=DB_URL,
            ticker=ticker,
            granularity=granularity,
            horizon=horizon,
            feature_cols=feature_cols,
            nan_passthrough_cols=metadata.nan_passthrough_cols,
            imputation_mechanism=metadata.imputation_mechanism,
            imputation_constants=metadata.imputation_constants,
            quality_filter=metadata.quality_filter,
        )
    except Exception as exc:
        logger.error("Error cargando features para forward: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Error al cargar datos.")

    # ── Aplicar scaler fold-aware (ridge/lasso) ──────────────────────── #
    # LSTM/GRU tienen scaler interno; XGBoost/RF no necesitan escalado →
    # scaler_state es None y X pasa sin tocar.
    X = apply_scaler_state(X, metadata.scaler_state)

    # Usar el último día histórico disponible como proxy de features futuras
    X_latest = X.iloc[[-1]]
    prediction_date = date.today()

    # ── Generar predicciones paso a paso ─────────────────────────────── #
    steps        = []
    cumulative   = 1.0

    for i in range(n_steps):
        step_num = i + 1

        if task_type == "classification" and hasattr(model, "predict_proba"):
            pred_value = float(model.predict_proba(X_latest)[0, 1])
        else:
            pred_value = float(model.predict(X_latest)[0])

        target_date = (
            pd.Timestamp(prediction_date) + pd.offsets.BDay(horizon * step_num)
        ).date()

        if i == 0:
            cumulative_ret = pred_value          # (1+r)-1 == r, without fp drift
            cumulative     = 1.0 + pred_value
        else:
            cumulative    *= (1.0 + pred_value)
            cumulative_ret = cumulative - 1.0

        if pred_value > 0.001:
            signal = "SUBE"
        elif pred_value < -0.001:
            signal = "BAJA"
        else:
            signal = "NEUTRO"

        steps.append(ForwardPredictionStep(
            step=step_num,
            prediction_date=prediction_date,
            target_date=target_date,
            predicted_return=pred_value,
            directional_signal=signal,
            confidence=abs(pred_value),
            cumulative_return=cumulative_ret,
        ))

    warning = None
    if n_steps > 63:
        warning = (
            "Las predicciones más allá de 63 días tienen "
            "fiabilidad estadística muy reducida."
        )

    return ForwardPredictionResponse(
        ticker=ticker,
        model_name=metadata.model_name,
        granularity=granularity,
        horizon=horizon,
        n_steps=n_steps,
        generated_at=datetime.now(timezone.utc),
        warning=warning,
        steps=steps,
    )


# =========================================================================== #
# POST /model — Predicción puntual desde un model_run (propio o público)         #
# =========================================================================== #


_DSR_WARNING_TEXT = (
    "optuna_dsr es el Deflated Sharpe Ratio (Bailey & López de Prado), calculado "
    "sobre los trials de la optimización Optuna. Mide la robustez del Sharpe "
    "in-sample frente al riesgo de overfitting por múltiples pruebas de "
    "hiperparámetros — NO es una medida de rendimiento out-of-sample."
)
_DSR_ABSENT_TEXT = (
    "Este modelo no tiene optuna_dsr asociado (no se entrenó a partir de una "
    "optimización Optuna registrada)."
)


def _load_recent_history(ticker: str, granularity: str, n_bars: int) -> list[PriceBar]:
    """
    Últimas `n_bars` barras de market_features para (ticker, granularity),
    en orden ascendente. Mismo patrón de acceso que GET /api/v1/data/prices.
    """
    query = """
        SELECT date, open, high, low, close, adj_close, volume, log_return
        FROM public.market_features
        WHERE ticker = %(ticker)s
          AND data_quality = ANY(%(quality)s)
        ORDER BY date DESC
        LIMIT %(n_bars)s
    """
    df = pd.read_sql(
        query,
        con=_engine,
        params={
            "ticker":  ticker,
            "quality": ["ok", "warning", "unvalidated"],
            "n_bars":  n_bars,
        },
        parse_dates=["date"],
    )
    df = df.sort_values("date")

    if granularity != "daily":
        freq_map = {"weekly": "W-FRI", "monthly": "ME"}
        freq = freq_map.get(granularity, "W-FRI")
        agg = {
            "open": "first", "high": "max", "low": "min",
            "close": "last", "adj_close": "last",
            "volume": "sum", "log_return": "sum",
        }
        df = df.set_index("date")
        df.index = pd.DatetimeIndex(df.index)
        df = df.resample(freq).agg({c: r for c, r in agg.items() if c in df.columns})
        df = df.dropna(how="all").reset_index()

    return [
        PriceBar(
            date=row["date"].date() if hasattr(row["date"], "date") else row["date"],
            open=float(row.get("open", 0) or 0),
            high=float(row.get("high", 0) or 0),
            low=float(row.get("low", 0) or 0),
            close=float(row.get("close", 0) or 0),
            adj_close=float(row.get("adj_close", 0) or 0),
            volume=float(row.get("volume", 0) or 0),
            log_return=float(row["log_return"]) if pd.notna(row.get("log_return")) else None,
        )
        for _, row in df.iterrows()
    ]


@router.post(
    "/model",
    response_model=ModelPredictionResponse,
    summary="Predicción puntual desde un model_run (propio o público)",
    description=(
        "Carga el modelo serializado en BD (model_artifacts) para el model_run_id "
        "dado y predice sobre la última fecha disponible, al horizonte nativo del "
        "modelo. Autorización: el model_run debe ser público (owner_user_id NULL) "
        "o pertenecer al usuario autenticado."
    ),
    responses={
        403: {"description": "El model_run es privado de otro usuario."},
        404: {"description": "model_run_id inexistente, o sin artifact serializado en BD."},
    },
)
def predict_from_model_run(
    request: ModelPredictionRequest,
    current_user: dict = Depends(get_current_user),
) -> ModelPredictionResponse:
    from data_pipeline.ml.ml_contract import predict as contract_predict  # noqa: PLC0415
    from data_pipeline.ml.serialization import get_model_run, load_model_artifact  # noqa: PLC0415

    run = get_model_run(DB_URL, request.model_run_id)
    if run is None:
        raise HTTPException(
            status_code=404,
            detail=f"model_run_id={request.model_run_id} no existe.",
        )

    owner_user_id = run["owner_user_id"]
    is_public = owner_user_id is None
    is_own = owner_user_id == current_user["id"]
    if not is_public and not is_own:
        raise HTTPException(
            status_code=403,
            detail=(
                f"model_run_id={request.model_run_id} es privado de otro usuario. "
                "Solo se puede predecir con modelos propios o públicos."
            ),
        )

    loaded = load_model_artifact(DB_URL, request.model_run_id)
    if loaded is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"model_run_id={request.model_run_id} no tiene un modelo serializado "
                "en BD (model_artifacts). Los model_runs anteriores a la migración "
                "034 no fueron retro-poblados."
            ),
        )
    model, metadata = loaded

    try:
        result_df = contract_predict(
            model=model,
            metadata=metadata.to_dict(),
            db_url=DB_URL,
            n_steps=1,
        )
    except Exception as exc:
        logger.error("Error en predict() para model_run_id=%s: %s", request.model_run_id, exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Error al generar predicción.")

    row = result_df.iloc[0]

    history = _load_recent_history(metadata.ticker, metadata.granularity, _HISTORY_BARS)

    dsr_warning = _DSR_WARNING_TEXT if run["optuna_dsr"] is not None else _DSR_ABSENT_TEXT

    return ModelPredictionResponse(
        prediction=ModelRunPrediction(
            log_return=float(row["predicted_return"]),
            horizon=metadata.horizon,
            target_date=row["target_date"],
            as_of_date=row["prediction_date"],
        ),
        history=history,
        model_info=ModelRunInfo(
            model_run_id=request.model_run_id,
            model_name=metadata.model_name,
            granularity=metadata.granularity,
            horizon=metadata.horizon,
            owner="self" if is_own else "public",
            optuna_dsr=run["optuna_dsr"],
            source_optimize_job_id=run["source_optimize_job_id"],
        ),
        dsr_warning=dsr_warning,
    )


# =========================================================================== #
# GET /{ticker} — Combined regression + classification prediction               #
# =========================================================================== #


def _prob_to_confidence(prob_up: float) -> str:
    """
    Convierte P(subida) a nivel de confianza textual.

    high     : prob_up > 0.65 ó < 0.35  → señal clara en cualquier dirección
    moderate : prob_up en [0.55, 0.65] ó [0.35, 0.45]
    low      : prob_up en [0.45, 0.55]  → señal ambigua, cercana al 50 %
    """
    dist = abs(prob_up - 0.5)
    if dist > 0.15:
        return "high"
    if dist > 0.05:
        return "moderate"
    return "low"


@router.get(
    "/{ticker}",
    response_model=CombinedPredictionResponse,
    summary="Predicción combinada regresión + clasificación",
    description=(
        "Carga el mejor modelo de regresión y el mejor clasificador disponibles "
        "para el activo dado y devuelve ambas predicciones en una única respuesta. "
        "Las probabilidades del clasificador son calibradas con calibración isotónica "
        "post-hoc (IsotonicRegression) si el modelo fue entrenado con dicha calibración."
    ),
    responses={
        404: {"description": "No hay modelos entrenados para los criterios dados."},
        422: {"description": "Parámetros inválidos."},
    },
)
def get_combined_prediction(
    ticker:      str = ...,
    granularity: str = Query(default="daily"),
    horizon:     int = Query(default=1, ge=1, le=252),
) -> CombinedPredictionResponse:
    """
    Devuelve predicción de log-retorno (regresión) y predicción de dirección
    calibrada (clasificación) en un único endpoint.

    Ambos modelos se seleccionan como el mejor por directional_acc OOS
    dentro de su task_type respectivo.
    """
    from data_pipeline.ml.ml_contract import _reconstruct_inference_X, apply_scaler_state  # noqa: PLC0415
    from data_pipeline.ml.serialization import get_best_model      # noqa: PLC0415

    # ── 1. Cargar mejor modelo de regresión ──────────────────────────── #
    try:
        reg_model, reg_meta = get_best_model(
            ticker=ticker,
            granularity=granularity,
            horizon=horizon,
            task_type="regression",
            model_dir=MODEL_DIR,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.warning(
            "get_best_model() sin candidatos de regresión para %s/%s/h%d: %s",
            ticker, granularity, horizon, exc, exc_info=True,
        )
        raise HTTPException(
            status_code=404,
            detail=f"No hay modelo de regresión para {ticker}.",
        )

    # ── 2. Cargar mejor modelo de clasificación ──────────────────────── #
    try:
        clf_model, clf_meta = get_best_model(
            ticker=ticker,
            granularity=granularity,
            horizon=horizon,
            task_type="classification",
            model_dir=MODEL_DIR,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.warning(
            "get_best_model() sin candidatos de clasificación para %s/%s/h%d: %s",
            ticker, granularity, horizon, exc, exc_info=True,
        )
        raise HTTPException(
            status_code=404,
            detail=f"No hay modelo de clasificación para {ticker}.",
        )

    # ── 3. Cargar features (última fila disponible) ──────────────────── #
    # _reconstruct_inference_X y no load_feature_matrix: ridge/lasso/lstm/gru
    # tienen columnas *_available en feature_cols que no existen en la BD.
    try:
        X_reg, _y, _dates = _reconstruct_inference_X(
            db_url=DB_URL,
            ticker=ticker,
            granularity=granularity,
            horizon=horizon,
            feature_cols=reg_meta.feature_cols,
            nan_passthrough_cols=reg_meta.nan_passthrough_cols,
            imputation_mechanism=reg_meta.imputation_mechanism,
            imputation_constants=reg_meta.imputation_constants,
        )
        X_clf, _y2, _dates2 = _reconstruct_inference_X(
            db_url=DB_URL,
            ticker=ticker,
            granularity=granularity,
            horizon=horizon,
            feature_cols=clf_meta.feature_cols,
            nan_passthrough_cols=clf_meta.nan_passthrough_cols,
            imputation_mechanism=clf_meta.imputation_mechanism,
            imputation_constants=clf_meta.imputation_constants,
        )
    except Exception as exc:
        logger.error("Error cargando features para %s: %s", ticker, exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Error al cargar datos.")

    X_reg_latest = apply_scaler_state(X_reg, reg_meta.scaler_state).iloc[[-1]]
    X_clf_latest = apply_scaler_state(X_clf, clf_meta.scaler_state).iloc[[-1]]

    # ── 4. Predicción de regresión ───────────────────────────────────── #
    try:
        reg_pred = float(reg_model.predict(X_reg_latest)[0])
    except Exception as exc:
        logger.error("Error en predicción de regresión: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Error en predicción de regresión.")

    # ── 5. Predicción de clasificación ───────────────────────────────── #
    try:
        if hasattr(clf_model, "predict_proba"):
            prob_up = float(clf_model.predict_proba(X_clf_latest)[0, 1])
        else:
            # Fallback: etiqueta 0/1 como probabilidad
            prob_up = float(clf_model.predict(X_clf_latest)[0])
    except Exception as exc:
        logger.error("Error en predicción de clasificación: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Error en predicción de clasificación.")

    direction  = "UP" if prob_up >= 0.5 else "DOWN"
    confidence = _prob_to_confidence(prob_up)
    auc_roc    = clf_meta.oos_metrics.get("roc_auc")

    return CombinedPredictionResponse(
        ticker=ticker,
        prediction_date=date.today(),
        regression=RegressionPrediction(
            predicted_log_return=reg_pred,
            best_model=reg_meta.model_name,
            horizon_days=horizon,
        ),
        classification=ClassificationPrediction(
            prob_up=prob_up,
            predicted_direction=direction,
            confidence=confidence,
            best_model=clf_meta.model_name,
            auc_roc_oos=auc_roc,
        ),
    )
