"""
api/routers/predictions.py
============================
Endpoints de predicción de retornos.

ENDPOINTS:
  GET /api/v1/predictions/latest
  GET /api/v1/predictions/history
"""

from __future__ import annotations

import logging
import os
from datetime import date, datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from api.schemas import (
    ClassificationPrediction,
    CombinedPredictionResponse,
    ForwardPredictionResponse,
    ForwardPredictionStep,
    PredictionHistoryItem,
    PredictionHistoryResponse,
    PredictionResponse,
    RegressionPrediction,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Predictions"])

DB_URL    = os.getenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/sp500")
MODEL_DIR = os.getenv("MODEL_DIR", "models/")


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
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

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
        raise HTTPException(status_code=500, detail=f"Error al generar predicción: {exc}")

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
    from data_pipeline.ml.ml_contract import load_feature_matrix  # noqa: PLC0415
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
        raise HTTPException(status_code=404, detail=str(exc))

    # ── Cargar features en el rango ──────────────────────────────────── #
    try:
        X, y, dates = load_feature_matrix(
            db_url=DB_URL,
            ticker=ticker,
            granularity=granularity,
            feature_cols=metadata.feature_cols,
            horizon=horizon,
        )
    except Exception as exc:
        logger.error("Error cargando features para history: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error al cargar datos: {exc}")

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
        raise HTTPException(status_code=500, detail=f"Error al predecir: {exc}")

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
    from data_pipeline.ml.ml_contract import _reconstruct_inference_X  # noqa: PLC0415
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
        raise HTTPException(status_code=404, detail=str(exc))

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
        raise HTTPException(status_code=500, detail=f"Error al cargar datos: {exc}")

    # ── Aplicar scaler fold-aware (ridge/lasso) ──────────────────────── #
    # Mismo patrón que predict() en ml_contract. LSTM/GRU tienen scaler
    # interno; XGBoost/RF no necesitan escalado → scaler_state es None.
    _scaler_state = metadata.scaler_state
    if _scaler_state is not None:
        from sklearn.preprocessing import StandardScaler as _InferSS  # noqa: PLC0415
        _inf_scaler = _InferSS()
        _inf_scaler.mean_ = np.array(_scaler_state["mean_"])
        _inf_scaler.scale_ = np.array(_scaler_state["scale_"])
        _inf_scaler.n_features_in_ = len(_scaler_state["mean_"])
        _cols_to_scale = [
            c for c in _scaler_state.get("feature_names", []) if c in X.columns
        ]
        if _cols_to_scale:
            X = X.copy()
            X[_cols_to_scale] = _inf_scaler.transform(
                X[_cols_to_scale].values.astype(float)
            )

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
    from data_pipeline.ml.ml_contract import load_feature_matrix  # noqa: PLC0415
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
        raise HTTPException(
            status_code=404,
            detail=f"No hay modelo de regresión para {ticker}: {exc}",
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
        raise HTTPException(
            status_code=404,
            detail=f"No hay modelo de clasificación para {ticker}: {exc}",
        )

    # ── 3. Cargar features (última fila disponible) ──────────────────── #
    try:
        X_reg, _y, _dates = load_feature_matrix(
            db_url=DB_URL,
            ticker=ticker,
            granularity=granularity,
            feature_cols=reg_meta.feature_cols,
            horizon=horizon,
        )
        X_clf, _y2, _dates2 = load_feature_matrix(
            db_url=DB_URL,
            ticker=ticker,
            granularity=granularity,
            feature_cols=clf_meta.feature_cols,
            horizon=horizon,
        )
    except Exception as exc:
        logger.error("Error cargando features para %s: %s", ticker, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error al cargar datos: {exc}")

    X_reg_latest = X_reg.iloc[[-1]]
    X_clf_latest = X_clf.iloc[[-1]]

    # ── 4. Predicción de regresión ───────────────────────────────────── #
    try:
        reg_pred = float(reg_model.predict(X_reg_latest)[0])
    except Exception as exc:
        logger.error("Error en predicción de regresión: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error en predicción de regresión: {exc}")

    # ── 5. Predicción de clasificación ───────────────────────────────── #
    try:
        if hasattr(clf_model, "predict_proba"):
            prob_up = float(clf_model.predict_proba(X_clf_latest)[0, 1])
        else:
            # Fallback: etiqueta 0/1 como probabilidad
            prob_up = float(clf_model.predict(X_clf_latest)[0])
    except Exception as exc:
        logger.error("Error en predicción de clasificación: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error en predicción de clasificación: {exc}")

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
