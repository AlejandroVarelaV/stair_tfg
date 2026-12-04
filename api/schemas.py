"""
api/schemas.py
===============
Modelos Pydantic para todos los request/response de la API.

PRINCIPIOS DE DISEÑO:
  - Todos los campos tienen tipos explícitos y validators.
  - Los docstrings de cada campo son la documentación del Swagger
    que consume el Ingeniero 4 (Next.js). Escribirlos pensando en
    quien los va a leer en /docs, no en quien los implementa.
  - Los schemas de response nunca exponen rutas internas del servidor
    ni metadata innecesaria para el frontend.
  - Los schemas de request tienen defaults razonables para que el
    frontend pueda hacer llamadas mínimas sin conocer todos los parámetros.

CONVENCIONES:
  - Requests: sufijo Request  (e.g. RetrainRequest)
  - Responses: sufijo Response (e.g. PredictionResponse)
  - Internos:  sin sufijo     (e.g. FoldMetrics)
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# =========================================================================== #
# Enumeraciones como literales tipados                                          #
# =========================================================================== #

VALID_GRANULARITIES = ("daily", "weekly", "monthly")
VALID_TASK_TYPES    = ("regression", "classification")
VALID_MODEL_NAMES   = (
    "baseline_mean", "ridge", "lasso",
    "random_forest", "xgboost", "lstm", "gru",
    "random_forest_clf", "xgboost_clf", "stacking_clf",
)


# =========================================================================== #
# Schemas compartidos (usados en múltiples routers)                            #
# =========================================================================== #


class FoldMetrics(BaseModel):
    """Métricas de un fold individual del walk-forward."""
    fold:                 int
    n_train:              int
    n_test:               int
    task_type:            str
    directional_accuracy: float
    mae:                  Optional[float] = None
    rmse:                 Optional[float] = None
    r2:                   Optional[float] = None
    accuracy:             Optional[float] = None
    f1:                   Optional[float] = None
    roc_auc:              Optional[float] = None
    brier_score:          Optional[float] = Field(None, description="Brier score (clasificación, menor=mejor).")
    mcc:                  Optional[float] = Field(None, description="Matthews Correlation Coefficient [-1,1].")


class OOSMetrics(BaseModel):
    """Métricas out-of-sample consolidadas (media ponderada de todos los folds)."""
    directional_accuracy: float = Field(
        description="% de días que el modelo acierta el signo del retorno. "
                    "Métrica principal para comparar modelos. >0.5 = útil."
    )
    mae:          Optional[float] = Field(None, description="Mean Absolute Error (regresión).")
    rmse:         Optional[float] = Field(None, description="Root Mean Squared Error (regresión).")
    r2:           Optional[float] = Field(None, description="R² score (regresión). Puede ser negativo.")
    accuracy:     Optional[float] = Field(None, description="Accuracy (clasificación).")
    f1:           Optional[float] = Field(None, description="F1-score binario (clasificación).")
    roc_auc:      Optional[float] = Field(None, description="ROC-AUC (clasificación).")
    brier_score:  Optional[float] = Field(None, description="Brier score (clasificación, menor=mejor).")
    mcc:          Optional[float] = Field(None, description="Matthews Correlation Coefficient [-1,1] (clasificación).")


# =========================================================================== #
# /api/v1/predictions/{ticker} — Combined regression + classification          #
# =========================================================================== #


class RegressionPrediction(BaseModel):
    """Predicción del modelo de regresión (log-retorno continuo)."""
    predicted_log_return: float = Field(
        description="Log-retorno predicho. Positivo = subida esperada."
    )
    best_model: str = Field(description="Nombre del mejor modelo de regresión.")
    horizon_days: int = Field(description="Horizonte de predicción en días de trading.")


class ClassificationPrediction(BaseModel):
    """Predicción del modelo de clasificación binaria (dirección)."""
    prob_up: float = Field(
        description="Probabilidad calibrada de que el retorno sea positivo. [0, 1]."
    )
    predicted_direction: str = Field(
        description="'UP' si prob_up ≥ 0.5, 'DOWN' si prob_up < 0.5."
    )
    confidence: str = Field(
        description=(
            "Nivel de confianza basado en |prob_up − 0.5|: "
            "'high' (prob > 0.65 ó < 0.35), "
            "'moderate' (0.55–0.65 ó 0.35–0.45), "
            "'low' (0.45–0.55)."
        )
    )
    best_model: str = Field(description="Nombre del mejor modelo de clasificación.")
    auc_roc_oos: Optional[float] = Field(
        None, description="ROC-AUC OOS del walk-forward. Referencia de calidad del modelo."
    )

    @field_validator("predicted_direction")
    @classmethod
    def validate_direction(cls, v: str) -> str:
        if v not in ("UP", "DOWN"):
            raise ValueError(f"predicted_direction debe ser 'UP' o 'DOWN', recibido: '{v}'")
        return v

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, v: str) -> str:
        if v not in ("low", "moderate", "high"):
            raise ValueError(f"confidence debe ser 'low', 'moderate' o 'high', recibido: '{v}'")
        return v

    @field_validator("prob_up")
    @classmethod
    def validate_prob_up(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"prob_up debe estar en [0, 1], recibido: {v}")
        return v


class CombinedPredictionResponse(BaseModel):
    """
    Respuesta combinada del endpoint GET /predictions/{ticker}.

    Devuelve simultáneamente:
    - regression:     predicción de log-retorno del mejor modelo de regresión.
    - classification: predicción de dirección calibrada del mejor clasificador.

    Diseñado para la pantalla de predicción del dashboard (P5):
    el frontend puede mostrar tanto la magnitud esperada del retorno
    como la probabilidad calibrada de subida en un único request.
    """
    ticker:           str                    = Field(description="Activo financiero. E.g. 'SPY'.")
    prediction_date:  date                   = Field(description="Fecha de la predicción.")
    regression:       RegressionPrediction
    classification:   ClassificationPrediction


# =========================================================================== #
# /api/v1/predictions                                                           #
# =========================================================================== #


class PredictionResponse(BaseModel):
    """
    Predicción de retorno para un activo y horizonte dados.

    La interpretación depende del task_type del modelo:
    - regression:     predicted_return es un log-retorno continuo.
      Positivo → el modelo predice subida; negativo → bajada.
    - classification: predicted_return es P(subida) en [0, 1].
      >0.5 → señal alcista; <0.5 → señal bajista.
    """
    ticker:           str   = Field(description="Activo financiero. E.g. 'SPY'.")
    model_name:       str   = Field(description="Modelo usado para la predicción.")
    granularity:      str   = Field(description="Resolución temporal: daily/weekly/monthly.")
    horizon:          int   = Field(description="Períodos hacia adelante predichos.")
    task_type:        str   = Field(description="'regression' o 'classification'.")
    prediction_date:  date  = Field(description="Fecha de la predicción (as_of_date).")
    target_date:      date  = Field(description="Fecha estimada del retorno predicho.")
    predicted_return: float = Field(
        description="Log-retorno predicho (regresión) o P(subida) (clasificación)."
    )
    directional_acc:  float = Field(
        description="Directional accuracy OOS del modelo. Contexto de fiabilidad."
    )
    trained_at:       str   = Field(description="Timestamp ISO 8601 del último entrenamiento.")


class PredictionHistoryItem(BaseModel):
    """Un punto de la serie histórica de predicciones OOS."""
    date:             date
    predicted_return: float
    actual_return:    Optional[float] = Field(
        None, description="Retorno real (None para fechas futuras)."
    )
    correct_direction: Optional[bool] = Field(
        None, description="True si el modelo acertó el signo del retorno."
    )


class PredictionHistoryResponse(BaseModel):
    """Serie histórica de predicciones out-of-sample del walk-forward."""
    ticker:      str
    model_name:  str
    granularity: str
    horizon:     int
    start:       date
    end:         date
    n_points:    int
    series:      List[PredictionHistoryItem]


class ForwardPredictionStep(BaseModel):
    """Un paso de la predicción forward multi-step."""
    step:               int   = Field(description="Número de paso (1, 2, 3, ...).")
    prediction_date:    date  = Field(description="Fecha desde la que se predice.")
    target_date:        date  = Field(description="Fecha objetivo (prediction_date + horizon BDays).")
    predicted_return:   float = Field(description="Retorno logarítmico predicho.")
    directional_signal: str   = Field(description="'SUBE', 'BAJA' o 'NEUTRO'.")
    confidence:         float = Field(description="|predicted_return| como proxy de confianza.")
    cumulative_return:  float = Field(description="Retorno acumulado desde el paso 1.")


class ForwardPredictionResponse(BaseModel):
    """
    Serie de predicciones forward multi-step para la pantalla P5 (Predecir).

    Genera n_steps predicciones consecutivas desde hoy usando iterated
    forecasting: el mismo modelo se aplica sucesivamente, congelando los
    features del último día histórico disponible a partir del paso 2.
    Para n_steps > 63 la fiabilidad estadística es muy reducida (ver warning).
    """
    ticker:       str
    model_name:   str
    granularity:  str
    horizon:      int
    n_steps:      int
    generated_at: datetime
    warning:      Optional[str] = Field(
        None,
        description="Presente cuando n_steps > 63. Indica baja fiabilidad estadística.",
    )
    steps: List[ForwardPredictionStep]


class ModelPredictionRequest(BaseModel):
    """Body de POST /api/v1/predictions/model."""
    model_run_id: int = Field(description="id de model_runs a usar para la predicción.")


class ModelRunPrediction(BaseModel):
    """Predicción puntual al horizonte nativo del modelo."""
    log_return:  float = Field(description="Log-retorno predicho (o P(subida) si el modelo es de clasificación).")
    horizon:     int   = Field(description="Horizonte del modelo (1, 5 o 21).")
    target_date: date  = Field(description="as_of_date + horizon días hábiles.")
    as_of_date:  date  = Field(description="Última fecha con datos disponibles usada para predecir.")


class ModelRunInfo(BaseModel):
    """Metadata del model_run usado, para mostrar en el detalle de la predicción."""
    model_run_id:           int
    model_name:             str
    granularity:            str
    horizon:                int
    owner:                  str             = Field(description="'self' (privado del usuario actual) o 'public'.")
    optuna_dsr:              Optional[float] = Field(None, description="Deflated Sharpe Ratio heredado del optimize, si lo hay.")
    source_optimize_job_id: Optional[int]    = None


class ModelPredictionResponse(BaseModel):
    """Respuesta de POST /api/v1/predictions/model."""
    prediction:  ModelRunPrediction
    history:     List[PriceBar]
    model_info:  ModelRunInfo
    dsr_warning: str = Field(
        description=(
            "Advierte que optuna_dsr (Deflated Sharpe Ratio, Bailey & López de Prado) "
            "mide robustez de la optimización in-sample, no OOS; o indica que el "
            "modelo no tiene DSR asociado (sin optimización previa)."
        )
    )


# =========================================================================== #
# /api/v1/models                                                                #
# =========================================================================== #


class ModelInfo(BaseModel):
    """Metadata estática de un modelo registrado."""
    name:               str  = Field(description="Identificador del modelo.")
    task_type:          str  = Field(description="'regression' o 'classification'.")
    requires_sequences: bool = Field(
        description="True solo para LSTM. Indica que el modelo usa ventana temporal interna."
    )
    class_name:    str            = Field(description="Nombre de la clase Python.")
    default_params: Dict[str, Any] = Field(description="Hiperparámetros por defecto.")


class ModelListResponse(BaseModel):
    """Lista de todos los modelos disponibles en el registro."""
    total:  int
    models: List[ModelInfo]


class ModelPerformanceItem(BaseModel):
    """Métricas OOS de un modelo específico para un ticker/horizonte."""
    model_name:       str
    task_type:        str
    directional_acc:  float
    oos_metrics:      Dict[str, float]
    trained_at:       str
    n_train_samples:  int
    model_path:       str = Field(
        default="",
        description="Ruta interna del servidor. Solo presente en modo debug. "
                    "No usar en lógica del frontend.",
        exclude=True,   # M2: no exponer rutas del servidor en producción
    )
    # Campos aditivos — opcionales para retrocompatibilidad
    run_tag:          Optional[str]  = Field(None, description="'hpo' | 'default' | None.")
    is_deployed:      Optional[bool] = Field(None, description="True si este run está activo en producción.")
    is_degenerate:    Optional[bool] = Field(None, description="True si el modelo exhibe comportamiento degenerado.")
    low_signal:       Optional[bool] = Field(None, description="True si la señal OOS es estadísticamente débil.")
    is_calibrated:    Optional[bool] = Field(None, description="True si la probabilidad está calibrada (Platt/Isotonic).")


class ModelPerformanceResponse(BaseModel):
    """
    Tabla comparativa de métricas OOS de todos los modelos disponibles
    para un ticker, granularidad y horizonte dados.
    Ordenada por directional_acc descendente.
    """
    ticker:       str
    granularity:  str
    horizon:      int
    n_models:     int
    models:       List[ModelPerformanceItem]
    best_model:   Optional[str] = Field(
        None, description="Nombre del modelo con mayor directional_acc."
    )


class RetrainRequest(BaseModel):
    """
    Solicitud de reentrenamiento de un modelo específico.

    El reentrenamiento se ejecuta en background — la respuesta es
    inmediata con un job_id para consultar el estado.
    """
    ticker:      str = Field(default="SPY", description="Activo a entrenar.")
    model_name:  str = Field(
        description="Modelo a reentrenar. Uno de: baseline_mean, ridge, "
                    "lasso, random_forest, xgboost, lstm, gru, "
                    "random_forest_clf, xgboost_clf, stacking_clf."
    )
    granularity: str  = Field(default="daily")
    horizon:     int  = Field(default=1, ge=1, le=252)
    task_type:   str  = Field(default="regression")
    n_splits:    int  = Field(default=5, ge=1, le=20)
    use_hpo:     bool = Field(
        default=False,
        description=(
            "Si True, ejecuta optimización bayesiana de hiperparámetros (Optuna TPE) "
            "antes del walk-forward. Solo soportado para random_forest, random_forest_clf, "
            "xgboost, xgboost_clf. Aumenta el tiempo de entrenamiento."
        ),
    )
    hpo_n_trials: int = Field(
        default=50, ge=5, le=200,
        description="Número de trials de Optuna. Solo relevante si use_hpo=True.",
    )
    params:      Dict[str, Any] = Field(
        default_factory=dict,
        description="Hiperparámetros manuales opcionales. E.g. {'alpha': 0.1}. "
                    "Se aplican DESPUÉS de HPO si use_hpo=True (permiten override puntual). "
                    "Si use_hpo=False, se usan directamente como hiperparámetros del modelo."
    )
    optimize_job_id: Optional[int] = Field(
        default=None,
        description="Id de un job 'optimize' propio y ya 'done' del que heredar "
                    "best_params y DSR (retrain caso B). Si se indica, 'params' se "
                    "ignora — no se pueden combinar hiperparámetros manuales con herencia."
    )

    @field_validator("model_name")
    @classmethod
    def validate_model_name(cls, v: str) -> str:
        if v not in VALID_MODEL_NAMES:
            raise ValueError(
                f"model_name='{v}' no reconocido. "
                f"Opciones: {list(VALID_MODEL_NAMES)}"
            )
        return v

    @field_validator("granularity")
    @classmethod
    def validate_granularity(cls, v: str) -> str:
        if v not in VALID_GRANULARITIES:
            raise ValueError(
                f"granularity='{v}' no válida. "
                f"Opciones: {list(VALID_GRANULARITIES)}"
            )
        return v

    @field_validator("task_type")
    @classmethod
    def validate_task_type(cls, v: str) -> str:
        if v not in VALID_TASK_TYPES:
            raise ValueError(
                f"task_type='{v}' no válido. "
                f"Opciones: {list(VALID_TASK_TYPES)}"
            )
        return v


class RetrainJobResponse(BaseModel):
    """
    Respuesta inmediata al lanzar un reentrenamiento.
    Usa job_id para consultar el estado en GET /retrain/{job_id}.
    """
    job_id:      str = Field(description="UUID del job. Usar en GET /retrain/{job_id}.")
    model_name:  str
    ticker:      str
    granularity: str
    horizon:     int
    status:      str = Field(default="queued", description="'queued' siempre al lanzar.")
    message:     str = Field(description="Mensaje informativo para mostrar al usuario.")


class RetrainStatusResponse(BaseModel):
    """Estado actual de un job de reentrenamiento."""
    job_id:       str
    model_name:   str
    ticker:       str
    status:       str = Field(
        description="'queued' | 'running' | 'done' | 'failed' | 'cancelled' "
                    "— estado real de la tabla jobs, sin colapsar."
    )
    progress:     Optional[float] = Field(
        None, description="Progreso de 0.0 a 1.0 (None si no disponible)."
    )
    result:       Optional[Dict[str, Any]] = Field(
        None,
        description="Disponible cuando status='done'. Incluye directional_acc, "
                    "oos_metrics, model_path y n_train_samples."
    )
    error:        Optional[str] = Field(
        None, description="Mensaje de error si status='failed'. Puede ir "
                           "relleno con un texto neutro si status='cancelled', "
                           "pero el cliente debe usar 'status', no este texto, "
                           "para distinguir cancelado de fallo real."
    )
    started_at:   Optional[str] = None
    completed_at: Optional[str] = None


class RetrainCancelResponse(BaseModel):
    """
    Respuesta a una solicitud de cancelación. La cancelación NO es
    instantánea: esto confirma que se marcó cancel_requested, no que el job
    ya terminó. Consulta GET /retrain/{job_id} para ver cuándo pasa a
    status='error' (cancelled colapsa a 'error', igual que failed).
    """
    job_id:  str
    status:  str = Field(description="'cancelled' (job aun no tomado, cancelado ya) o 'running' (cancelacion solicitada, pendiente de que el worker la recoja).")
    message: str = Field(description="Mensaje informativo para mostrar al usuario.")


# =========================================================================== #
# Aportaciones periódicas con tramos                                           #
# =========================================================================== #


class ContributionTranche(BaseModel):
    """
    Un tramo de aportaciones o retiradas periódicas.

    Puede activarse por fecha (start_date) o por número de aportación
    (start_contribution_n). Si ninguno se especifica, el tramo está activo
    desde el inicio del backtest (caso habitual del primer tramo).
    """
    start_date: Optional[str] = Field(
        None,
        description="Fecha ISO de inicio de este tramo (e.g. '2015-01-01').",
    )
    start_contribution_n: Optional[int] = Field(
        None, ge=1,
        description="Número de aportación (1-based) en que comienza este tramo.",
    )
    amount: float = Field(
        description="Importe en euros. Positivo = aportación, negativo = retirada."
    )
    frequency: Literal[
        "monthly", "quarterly", "four_monthly", "biannual", "annual", "none"
    ] = Field(
        description=(
            "Frecuencia: monthly (mensual), quarterly (trimestral), "
            "four_monthly (cuatrimestral: ene/may/sep), "
            "biannual (semestral: ene/jul), annual (anual: ene), "
            "none (sin aportaciones en este tramo)."
        )
    )


class PeriodicContributions(BaseModel):
    """
    Configuración de aportaciones/retiradas periódicas con soporte para
    hasta 5 tramos. Los tramos se aplican en orden: el último cuyo
    start_date o start_contribution_n haya sido alcanzado es el activo.
    """
    tranches: List[ContributionTranche] = Field(
        description="Lista de tramos ordenada por inicio. Máximo 5."
    )

    @field_validator("tranches")
    @classmethod
    def validate_max_tranches(
        cls, v: List["ContributionTranche"]
    ) -> List["ContributionTranche"]:
        if len(v) > 5:
            raise ValueError(
                "Maximum 5 tranches allowed. "
                "Consider averaging your contributions."
            )
        return v


# =========================================================================== #
# /api/v1/backtest                                                              #
# =========================================================================== #


class BacktestRequest(BaseModel):
    """
    Parámetros para ejecutar un backtest histórico.

    Soporta tres estrategias (strategy_name):
      - 'buy_and_hold':   compra y mantiene, no requiere modelo.
      - 'mean_reversion': momentum inverso / filtros MA y modelo combinables.
      - 'model_signal':   señal del modelo ML (requiere model_name).

    Soporta tres regímenes fiscales españoles (tax_regime):
      - 'irpf_individual': IRPF persona física, tramos 2024 (Ley 35/2006).
      - 'is_pyme': IS tipo reducido 23%, cifra negocio <1M€ (Ley 27/2014 + Ley 31/2022).
      - 'is_general': IS tipo general 25% (Ley 27/2014).
    """
    ticker:         str   = Field(default="SPY")
    model_name:     Optional[str] = Field(
        default=None,
        description="Modelo ML. Obligatorio cuando strategy_name='model_signal'.",
    )
    granularity:    str   = Field(default="daily")
    horizon:        int   = Field(default=1, ge=1, le=252)
    start_date:     date  = Field(description="Inicio del período de backtest.")
    end_date:       date  = Field(description="Fin del período de backtest.")
    initial_capital: float = Field(
        default=100_000.0, gt=0,
        description="Capital inicial en euros."
    )
    transaction_cost: float = Field(
        default=0.001, ge=0, le=0.05,
        description=(
            "DEPRECATED. Coste por operación como fracción. 0.001 = 0.1% = 10 bps. "
            "Usar commission_bps + slippage_bps en su lugar. "
            "Se mantiene por compatibilidad con llamadas legacy."
        ),
    )
    commission_bps: Optional[float] = Field(
        default=None, ge=0.0, le=100.0,
        description=(
            "Comisión del broker en basis points (1 bp = 0.01%). "
            "None → usa DEFAULT_COST_MODEL del sistema (5 bps). "
            "Ejemplo: Trade Republic ≈ 2 bps, IBKR ≈ 5 bps, ING ≈ 10 bps."
        ),
    )
    slippage_bps: Optional[float] = Field(
        default=None, ge=0.5, le=50.0,
        description=(
            "Slippage estimado en basis points. Mínimo 0.5 bps: "
            "incluso los activos más líquidos tienen spread bid/ask. "
            "None → usa DEFAULT_COST_MODEL del sistema (2 bps)."
        ),
    )
    broker_preset: Optional[str] = Field(
        default=None,
        description=(
            "ID del preset de broker. Si se pasa, rellena commission_bps y slippage_bps "
            "automáticamente. Valores: 'trade_republic', 'ibkr', 'ing', 'myinvestor'. "
            "Los valores explícitos de commission_bps/slippage_bps tienen prioridad."
        ),
    )
    # ── Estrategia ──────────────────────────────────────────────────────────
    strategy_name: Optional[str] = Field(
        default=None,
        description=(
            "Estrategia a ejecutar. 'buy_and_hold' no requiere modelo. "
            "'mean_reversion' usa filtros de precio. "
            "'model_signal' usa el modelo ML especificado en model_name. "
            "Si None, /run usa buy_and_hold; /forward requiere model_signal."
        ),
    )

    # ── Parámetros de MeanReversionStrategy ─────────────────────────────────
    use_momentum_filter: bool = Field(
        default=False,
        description="Activa el filtro de momentum inverso (precio < precio hace N días).",
    )
    momentum_lookback: int = Field(
        default=20, ge=5, le=252,
        description="Días hacia atrás para el filtro de momentum.",
    )
    use_ma_filter: bool = Field(
        default=False,
        description="Activa el filtro de media móvil (precio < MA de M días).",
    )
    ma_window: int = Field(
        default=50, ge=5, le=252,
        description="Ventana de la media móvil en días.",
    )
    use_model_filter: bool = Field(
        default=False,
        description="Activa el filtro de modelo dentro de MeanReversion.",
    )
    model_buy_threshold: float = Field(
        default=0.0, ge=-0.1, le=0.1,
        description="Retorno predicho mínimo para que el filtro modelo genere señal.",
    )

    # ── Parámetros de ModelSignalStrategy ───────────────────────────────────
    # Rango ampliado a [-0.1, 1.0] para admitir umbrales de clasificación
    # (P(subida) ∈ [0,1], e.g. 0.5, 0.7), además del rango de log-retorno
    # usado en regresión (típicamente ±0.1). El backend interpreta el valor
    # como log-retorno o como probabilidad según metadata.task_type del
    # modelo cargado (ver _build_strategy / _load_model_predictions).
    buy_threshold: float = Field(
        default=0.001, ge=-0.1, le=1.0,
        description=(
            "Umbral de compra: para regresión, compra si predicted_return > "
            "buy_threshold (log-retorno); para clasificación, compra si "
            "P(subida) > buy_threshold (probabilidad ∈ [0,1])."
        ),
    )
    sell_threshold: float = Field(
        default=-0.001, ge=-0.1, le=1.0,
        description=(
            "Umbral de venta: para regresión, vende si predicted_return < "
            "sell_threshold (log-retorno); para clasificación, vende/corto si "
            "P(subida) < sell_threshold (probabilidad ∈ [0,1])."
        ),
    )

    # ── Position sizing ──────────────────────────────────────────────────────
    sizing_method: str = Field(
        default="full",
        description="Método de position sizing: 'full', 'fraction' o 'kelly'.",
    )
    fixed_fraction: float = Field(
        default=1.0, gt=0.0, le=1.0,
        description="Fracción fija del capital a invertir (solo sizing_method='fraction').",
    )
    kelly_half: bool = Field(
        default=True,
        description="True = usar Kelly/2 (más conservador). Solo sizing_method='kelly'.",
    )

    # ── Configuración general ────────────────────────────────────────────────
    allow_short: bool = Field(
        default=False,
        description="Permitir posiciones cortas.",
    )
    force_liquidation: bool = Field(
        default=True,
        description="Liquidar posición abierta al final del período para calcular impuestos.",
    )

    # ── Fiscalidad ───────────────────────────────────────────────────────────
    tax_regime: str = Field(
        default="irpf_individual",
        description=(
            "Régimen fiscal. Opciones: "
            "'irpf_individual' (IRPF 2024, persona física), "
            "'is_pyme' (IS tipo reducido 23%, cifra negocio <1M€), "
            "'is_general' (IS tipo general 25%)."
        ),
    )

    # ── Aportaciones periódicas (legacy, un solo tramo) ──────────────────────
    periodic_contribution_amount: Optional[float] = Field(
        default=None, gt=0,
        description="Importe de cada aportación periódica en euros (legacy).",
    )
    periodic_contribution_frequency: Optional[str] = Field(
        default=None,
        description="Frecuencia de aportación legacy: 'monthly' o 'quarterly'.",
    )

    # ── Aportaciones periódicas con tramos (nuevo) ───────────────────────────
    periodic_contributions: Optional[PeriodicContributions] = Field(
        default=None,
        description=(
            "Aportaciones/retiradas periódicas con soporte para hasta 5 tramos. "
            "Si se proporciona, sustituye a periodic_contribution_amount/frequency."
        ),
    )

    @model_validator(mode="after")
    def validate_request(self) -> "BacktestRequest":
        if self.start_date >= self.end_date:
            raise ValueError("start_date debe ser anterior a end_date.")
        if self.strategy_name == "model_signal" and self.model_name is None:
            raise ValueError(
                "model_name es obligatorio cuando strategy_name='model_signal'."
            )
        legacy_present = (
            self.periodic_contribution_amount is not None
            or self.periodic_contribution_frequency is not None
        )
        if legacy_present and self.periodic_contributions is not None:
            raise ValueError(
                "Usa solo uno: periodic_contribution_amount/frequency (legacy) "
                "o periodic_contributions (nuevo). Enviar ambos duplicaría las aportaciones."
            )
        return self

    @field_validator("strategy_name")
    @classmethod
    def validate_strategy(cls, v: Optional[str]) -> Optional[str]:
        allowed = {"buy_and_hold", "mean_reversion", "model_signal"}
        if v is not None and v not in allowed:
            raise ValueError(f"strategy_name debe ser uno de: {allowed}")
        return v

    @field_validator("sizing_method")
    @classmethod
    def validate_sizing_method(cls, v: str) -> str:
        allowed = {"full", "fraction", "kelly"}
        if v not in allowed:
            raise ValueError(f"sizing_method debe ser uno de: {allowed}")
        return v

    @field_validator("tax_regime")
    @classmethod
    def validate_tax_regime(cls, v: str) -> str:
        allowed = {"irpf_individual", "is_pyme", "is_general"}
        if v not in allowed:
            raise ValueError(f"tax_regime debe ser uno de: {sorted(allowed)}")
        return v

    @field_validator("periodic_contribution_frequency")
    @classmethod
    def validate_contribution_frequency(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in {"monthly", "quarterly"}:
            raise ValueError("periodic_contribution_frequency debe ser 'monthly' o 'quarterly'")
        return v


class BacktestMetrics(BaseModel):
    """Métricas financieras del resultado del backtest."""
    total_return:        float = Field(description="Retorno total del período (fracción). E.g. 0.12 = 12%.")
    annualized_return:   float = Field(description="Retorno anualizado.")
    sharpe_ratio:        float = Field(description="Ratio de Sharpe (rf=0%). >1 = aceptable, >2 = bueno.")
    max_drawdown:        float = Field(description="Máxima caída desde máximo (fracción). E.g. -0.15 = -15%.")
    win_rate:            float = Field(description="% de operaciones ganadoras.")
    n_trades:            int   = Field(description="Número total de operaciones.")
    final_capital:       float = Field(description="Capital final en USD.")
    benchmark_return:    Optional[float] = Field(
        None,
        description=(
            "Retorno del benchmark (buy & hold, mismo activo y mismas "
            "aportaciones que la estrategia). None si el benchmark no pudo "
            "calcularse (ver logs del servidor) — nunca 0, que se "
            "confundiría con un benchmark plano real."
        ),
    )
    alpha:               Optional[float] = Field(
        None,
        description=(
            "Exceso de retorno de la estrategia sobre el benchmark. None si "
            "benchmark_return es None (no se puede calcular sin benchmark)."
        ),
    )


class BacktestEquityPoint(BaseModel):
    """Un punto de la curva de equity del backtest."""
    date:            date
    portfolio_value: float
    benchmark_value: float
    signal:          Optional[int] = Field(
        None, description="Señal del modelo: 1=largo, 0=fuera, -1=corto."
    )
    # Campos del motor real (BacktestEngine)
    equity:      Optional[float] = Field(
        None, description="Valor de la cartera en euros (motor BacktestEngine)."
    )


class BacktestResponse(BaseModel):
    """Resultado completo de un backtest con métricas financieras y fiscales."""
    ticker:         str
    model_name:     str
    strategy_name:  str = Field(default="", description="Nombre de la estrategia ejecutada.")
    granularity:    str
    horizon:        int
    start_date:     date
    end_date:       date
    model_trained_at: Optional[str] = Field(
        default=None,
        description=(
            "Timestamp ISO 8601 del entrenamiento del modelo usado (metadata."
            "trained_at). Solo presente cuando strategy_name='model_signal'; "
            "None para buy_and_hold/mean_reversion, que no usan un modelo ML."
        ),
    )
    metrics:        BacktestMetrics
    equity_curve:   List[BacktestEquityPoint]
    n_points:       int
    n_trades:       int = Field(default=0, description="Número total de operaciones ejecutadas.")

    # ── Fiscalidad ───────────────────────────────────────────────────────────
    tax_regime:           str   = Field(
        default="irpf_individual",
        description="Régimen fiscal aplicado.",
    )
    gross_gain_eur:       float = Field(default=0.0, description="Suma de plusvalías realizadas (€).")
    gross_loss_eur:       float = Field(default=0.0, description="Suma de minusvalías realizadas (€, ≤ 0).")
    net_gain_before_tax:  float = Field(default=0.0, description="Base imponible neta (€).")
    tax_due_eur:          float = Field(default=0.0, description="Impuesto a pagar (€).")
    effective_tax_rate:   float = Field(default=0.0, description="Tipo efectivo sobre la ganancia neta.")
    net_gain_after_tax:   float = Field(default=0.0, description="Ganancia neta después de impuestos (€).")
    tax_breakdown:        Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Desglose por tramos (solo IRPF). None para IS (tipo fijo).",
    )

    # ── Desglose de costes de transacción ────────────────────────────────────
    costs_breakdown: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Desglose de costes de transacción: "
            "{commission_total_eur, slippage_total_eur, total_eur, "
            "as_pct_of_capital, commission_bps_used, slippage_bps_used, broker_preset}."
        ),
    )

    # ── Capital aportado y TTWRR ─────────────────────────────────────────────
    total_contributed_eur: float = Field(
        default=0.0,
        description="Capital total aportado = capital inicial + todas las aportaciones periódicas (€).",
    )
    n_contributions:       int   = Field(default=0, description="Número de aportaciones periódicas realizadas.")
    ttwrr:                 Optional[float] = Field(
        default=None,
        description=(
            "Time-Weighted Rate of Return (Modified Dietz). Elimina el efecto "
            "de las entradas/salidas de capital. None si no hay aportaciones."
        ),
    )

    # ── Retiradas periódicas ──────────────────────────────────────────────────
    total_withdrawn_eur: float = Field(
        default=0.0,
        description="Capital total retirado mediante retiradas periódicas (€).",
    )
    tax_impact_from_withdrawals_eur: float = Field(
        default=0.0,
        description=(
            "Impuesto estimado generado por las ventas forzadas de retirada (€). "
            "Ya incluido en tax_due_eur."
        ),
    )
    contribution_events: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description=(
            "Lista de eventos de aportación/retirada ejecutados: "
            "{date, amount, type ('contribution'|'withdrawal'), shares, price}."
        ),
    )

    # ── Rentabilidad ajustada por flujos de capital ───────────────────────────
    twr: Optional[float] = Field(
        default=None,
        description=(
            "Time-Weighted Return (encadenamiento de sub-períodos). "
            "Elimina el efecto del timing de las aportaciones; permite comparar "
            "estrategias independientemente de cuándo se invirtió el capital. "
            "None si no hubo eventos de aportación/retirada."
        ),
    )
    mwr: Optional[float] = Field(
        default=None,
        description=(
            "Money-Weighted Return / TIR anualizada (IRR). "
            "Refleja la rentabilidad real del inversor ponderada por el capital "
            "invertido en cada momento; sensible al timing de las aportaciones. "
            "None si no hubo eventos de aportación/retirada."
        ),
    )


class BacktestAnalysisRequest(BaseModel):
    """Solicitud de análisis de resultados de backtest mediante LLM."""
    locale:                   str            = Field(default="es", description="Idioma de la respuesta: 'es' | 'en' | 'gl'.")
    strategy_name:            str            = Field(description="Nombre de la estrategia ejecutada.")
    model_name:               Optional[str]  = Field(None, description="Nombre del modelo ML (solo model_signal).")
    horizon:                  Optional[int]  = Field(None, description="Horizonte de predicción en días (solo model_signal).")
    initial_capital:          float          = Field(description="Capital inicial del backtest (€).")
    start_date:               str            = Field(description="Fecha de inicio del backtest (ISO 8601).")
    end_date:                 str            = Field(description="Fecha de fin del backtest (ISO 8601).")
    tax_regime:               str            = Field(description="Régimen fiscal aplicado.")
    cagr:                     float          = Field(description="CAGR anualizada de la estrategia.")
    sharpe:                   float          = Field(description="Ratio de Sharpe.")
    max_drawdown:             float          = Field(description="Drawdown máximo (valor negativo, e.g. -0.25 = -25%).")
    total_return:             float          = Field(description="Rentabilidad total acumulada.")
    n_trades:                 int            = Field(description="Número de operaciones realizadas.")
    benchmark_cagr:           Optional[float] = Field(None, description="CAGR del benchmark Buy & Hold.")
    benchmark_sharpe:         Optional[float] = Field(None, description="Sharpe del benchmark (si disponible).")
    benchmark_total_return:   Optional[float] = Field(None, description="Rentabilidad total del benchmark.")
    twr:                      Optional[float] = Field(None, description="Time-Weighted Return (solo con aportaciones).")
    mwr:                      Optional[float] = Field(None, description="Money-Weighted Return / TIR (solo con aportaciones).")
    total_contributed:        Optional[float] = Field(None, description="Capital total aportado durante el backtest (€).")
    total_withdrawn:          Optional[float] = Field(None, description="Capital total retirado durante el backtest (€).")
    tax_impact_from_withdrawals: Optional[float] = Field(None, description="Impacto fiscal de las retiradas (€).")


class BacktestAnalysisResponse(BaseModel):
    """Respuesta con el análisis en lenguaje natural del backtest."""
    summary:    str = Field(description="Análisis generado por el LLM.")
    model_used: str = Field(description="Modelo LLM empleado.")
    locale:     str = Field(description="Idioma de la respuesta.")


# =========================================================================== #
# /api/v1/data                                                                  #
# =========================================================================== #


class PriceBar(BaseModel):
    """OHLCV + adj_close para una barra temporal."""
    date:       date
    open:       float
    high:       float
    low:        float
    close:      float
    adj_close:  float
    volume:     float
    log_return: Optional[float] = None


class PricesResponse(BaseModel):
    """Serie de precios OHLCV para un activo."""
    ticker:      str
    granularity: str
    start:       date
    end:         date
    n_bars:      int
    bars:        List[PriceBar]


class FeatureRow(BaseModel):
    """
    Features ML completas para un día.

    Incluye:
      - Volatilidades rolling (vol_5d … vol_252d)
      - Momentums rolling (momentum_5d … momentum_252d)
      - Spread macro (yield_spread_10y3m)
      - Indicadores técnicos: momentum con nombres de calendario, MACD, RSI,
        SMAs, Bollinger Bands, régimen de volatilidad
      - Señales VIX: nivel, umbrales, ratio, cambio  [PARTE A]
      - Macro económicos: fed_funds_rate, TLT return, GLD z-score  [PARTE B]
      - Estacionales: mes del año, flags de enero/diciembre/mayo-octubre  [PARTE C]
    """
    date:                  date

    # ── Volatilidades rolling ──────────────────────────────────────────────
    vol_5d:                Optional[float] = None
    vol_10d:               Optional[float] = None
    vol_21d:               Optional[float] = None
    vol_63d:               Optional[float] = None
    vol_126d:              Optional[float] = None
    vol_252d:              Optional[float] = None

    # ── Momentums rolling ──────────────────────────────────────────────────
    momentum_5d:           Optional[float] = None
    momentum_10d:          Optional[float] = None
    momentum_21d:          Optional[float] = None
    momentum_63d:          Optional[float] = None
    momentum_126d:         Optional[float] = None
    momentum_252d:         Optional[float] = None

    # ── Macro spread ───────────────────────────────────────────────────────
    yield_spread_10y3m:    Optional[float] = None

    # ── Indicadores técnicos ───────────────────────────────────────────────
    mom_1m:                Optional[float] = None
    mom_3m:                Optional[float] = None
    mom_6m:                Optional[float] = None
    mom_12m:               Optional[float] = None
    mom_accel:             Optional[float] = None
    macd_histogram:        Optional[float] = None
    rsi_14:                Optional[float] = None
    is_bull_regime:        Optional[float] = None
    dist_sma50:            Optional[float] = None
    dist_sma200:           Optional[float] = None
    dist_to_rolling_high:  Optional[float] = None
    rolling_drawdown_3m:   Optional[float] = None
    bb_position:           Optional[float] = None
    vol_zscore:            Optional[float] = None
    vol_ratio_6m:          Optional[float] = None
    vol_change_21d:        Optional[float] = None

    # ── VIX-derived signals (PARTE A) ──────────────────────────────────────
    vix_level:             Optional[float] = Field(None, description="VIX daily close.")
    vix_above_20:          Optional[float] = Field(None, description="1.0 if VIX > 20.")
    vix_above_30:          Optional[float] = Field(None, description="1.0 if VIX > 30.")
    vix_ratio_6m:          Optional[float] = Field(
        None, description="VIX / 126d rolling mean of VIX. >1 = fear above average."
    )
    vix_change_21d:        Optional[float] = Field(
        None, description="pct_change of VIX over 21 trading days."
    )

    # ── Macro-economic signals (PARTE B) ───────────────────────────────────
    fed_funds_rate:        Optional[float] = Field(
        None, description="Effective Federal Funds Rate (%), forward-filled from monthly FRED data."
    )
    fed_funds_change_21d:  Optional[float] = Field(
        None, description="Change in fed_funds_rate over 21 trading days (percentage points)."
    )
    fed_raising_cycle:     Optional[float] = Field(
        None, description="1.0 if fed_funds_rate > fed_funds_rate 63 days ago."
    )
    tlt_return_21d:        Optional[float] = Field(
        None, description="21-day price return of TLT (iShares 20+ Year Treasury Bond ETF)."
    )
    gld_close_norm:        Optional[float] = Field(
        None, description="GLD closing price z-scored over 252-day rolling window."
    )

    # ── Seasonal / calendar signals (PARTE C) ─────────────────────────────
    is_january:            Optional[float] = Field(None, description="1.0 if month = January.")
    is_december:           Optional[float] = Field(None, description="1.0 if month = December.")
    is_may_to_october:     Optional[float] = Field(
        None, description="1.0 if May ≤ month ≤ October ('Sell in May' window)."
    )
    month_of_year:         Optional[float] = Field(None, description="Calendar month [1..12].")
    prev_day_was_down:     Optional[float] = Field(
        None, description="1.0 if the previous trading day's return was negative."
    )


class FeaturesResponse(BaseModel):
    """Features ML para un activo en un rango de fechas."""
    ticker:   str
    start:    date
    end:      date
    n_rows:   int
    features: List[FeatureRow]


class SentimentRow(BaseModel):
    """Indicadores de sentimiento de mercado para un día."""
    date:                   date
    vix_close:              Optional[float] = Field(None, description="Nivel del VIX.")
    vix_sentiment:          Optional[str]   = Field(
        None, description="'fear' | 'neutral' | 'greed' según nivel de VIX."
    )
    vix_sentiment_score:    Optional[float] = Field(
        None, description="Z-score normalizado del VIX en [-3, +3]. "
                          "Negativo = miedo (VIX alto), positivo = codicia (VIX bajo)."
    )
    news_sentiment_score:   Optional[float] = Field(
        None, description="Score de sentimiento de noticias en [-1, 1]."
    )
    epu_normalized:         Optional[float] = Field(
        None,
        description=(
            "Z-score histórico del índice EPU mensual de EE.UU. "
            "(Baker, Bloom & Davis, 2016). >0 = incertidumbre sobre la media "
            "histórica; <0 = relativa certidumbre. Forward-filled de mensual a diario."
        ),
    )
    fear_greed_proxy:       Optional[float] = Field(
        None,
        description=(
            "Proxy propio de Fear & Greed en [0, 1]. "
            "NOTA: NO es el índice CNN Fear & Greed oficial. "
            "0 = pánico extremo, 1 = avaricia extrema. "
            "Combina VIX invertido, momentum 21d normalizado, "
            "VIX relativo e is_bull_regime (peso 0.25 cada uno)."
        ),
    )


class SentimentResponse(BaseModel):
    """Serie de indicadores de sentimiento."""
    ticker: str
    start:  date
    end:    date
    n_rows: int
    series: List[SentimentRow]


# =========================================================================== #
# /api/v1/data/stats                                                            #
# =========================================================================== #


class DescriptiveStats(BaseModel):
    """Estadísticos descriptivos básicos de una serie."""
    mean:             float
    std:              float
    skewness:         float
    kurtosis_excess:  float = Field(
        description="Kurtosis de Fisher (exceso sobre normal). >0 = leptocúrtica (fat tails)."
    )
    min:              float
    max:              float


class ADFResult(BaseModel):
    """Resultado del test Augmented Dickey-Fuller."""
    statistic:       float
    p_value:         float
    is_stationary:   bool  = Field(description="True si p_value < 0.05.")
    interpretation:  str


class KPSSResult(BaseModel):
    """
    Resultado del test KPSS.

    Nota: statsmodels trunca el p-value al rango [0.01, 0.10] —
    los extremos pueden aparecer como 0.01 o 0.10 aunque el valor exacto
    sea fuera de ese rango. La interpretación es correcta con estos valores.
    """
    statistic:       float
    p_value:         float
    is_stationary:   bool  = Field(description="True si p_value >= 0.05.")
    interpretation:  str


class JarqueBeraResult(BaseModel):
    """Resultado del test de normalidad Jarque-Bera."""
    statistic:       float
    p_value:         float
    is_normal:       bool  = Field(description="True si p_value >= 0.05.")
    interpretation:  str


class OutliersResult(BaseModel):
    """Outliers detectados por Z-score."""
    method:          str   = Field(description="Método usado. E.g. 'z-score |z|>3.5'.")
    n_outliers:      int
    pct_outliers:    float = Field(description="Porcentaje de outliers sobre total observaciones.")
    dates:           List[str]  = Field(description="Fechas ISO de los outliers.")
    values:          List[float] = Field(description="Valores de la serie en cada outlier.")


class StatisticalTestsResponse(BaseModel):
    """
    Tests estadísticos sobre una columna de market_features.

    Incluye: descriptivos, ADF, KPSS, Jarque-Bera y detección de outliers.
    """
    ticker:                   str
    column:                   str
    start:                    Optional[str] = None
    end:                      Optional[str] = None
    series_name:              str
    n_observations:           int
    descriptive:              DescriptiveStats
    adf:                      ADFResult
    kpss:                     KPSSResult
    stationarity_conclusion:  str = Field(
        description=(
            "'Estacionaria (ADF+KPSS coinciden)' | "
            "'No estacionaria (ADF+KPSS coinciden)' | "
            "'Contradictorio — revisar manualmente'"
        )
    )
    jarque_bera:              JarqueBeraResult
    outliers:                 OutliersResult


# =========================================================================== #
# /api/v1/models/{model_name}/feature-importance — SHAP                        #
# =========================================================================== #


class ShapFeature(BaseModel):
    """Importancia de una feature.

    El significado de mean_abs_shap depende del método:
    - shap: media absoluta SHAP sobre folds (modelos de árbol).
    - linear_coefficients: |coef_| normalizado a [0, 1] (modelos lineales).
    - permutation_importance: drop normalizado de MSE/accuracy al permutar (lstm, gru).
    - no_features: no aplica (features vacías).
    """
    feature_name:   str   = Field(description="Nombre de la feature.")
    mean_abs_shap:  float = Field(description="Importancia (significado depende de method).")
    rank:           int   = Field(description="Rango global (1 = más importante).")
    n_folds:        int   = Field(description="Folds en los que aparece (1 si no aplica).")


class ModelShapImportanceResponse(BaseModel):
    """
    Importancia de features para un modelo dado.

    Soporta cuatro métodos:
    - shap: para modelos de árbol (random_forest, xgboost, *_clf).
    - linear_coefficients: para modelos lineales (ridge, lasso).
    - permutation_importance: para redes recurrentes (lstm, gru).
    - no_features: para baseline_mean (sin features por diseño).

    stacking_clf devuelve 404 (explicabilidad compuesta no implementada).
    """
    model_name:     str             = Field(description="Modelo solicitado.")
    ticker:         Optional[str]   = Field(None, description="Activo. None = todos los tickers.")
    method:         Literal[
        "shap",
        "linear_coefficients",
        "permutation_importance",
        "no_features",
    ] = Field(description="Método empleado para calcular la importancia.")
    n_folds_total:  int             = Field(description="Total de folds (1 si method ≠ shap).")
    features:       List[ShapFeature]


# =========================================================================== #
# Schemas de rendimiento por periodo                                            #
# =========================================================================== #


class PeriodPerformanceItem(BaseModel):
    """
    Métricas de un modelo para un subperiodo temporal concreto.

    Un subperiodo puede ser un año natural ("2020") o un régimen de
    mercado nombrado ("gfc", "covid_crash", etc.).
    """
    period_label:         str            = Field(description="Año ('2020') o régimen ('gfc', 'covid_crash', …).")
    period_type:          str            = Field(description="'annual' para años naturales, 'regime' para regímenes.")
    period_start:         str            = Field(description="Fecha inicio del periodo (ISO 8601).")
    period_end:           str            = Field(description="Fecha fin del periodo (ISO 8601).")
    n_predictions:        int            = Field(description="Días de trading OOS cubiertos en este periodo.")
    directional_accuracy: Optional[float] = Field(None, description="% de días con dirección correcta [0, 1].")
    auc_roc:              Optional[float] = Field(None, description="AUC-ROC (solo modelos de clasificación).")
    mae:                  Optional[float] = Field(None, description="Error absoluto medio (regresión).")
    mean_predicted:       Optional[float] = Field(None, description="Media de las predicciones en el periodo.")
    mean_actual:          Optional[float] = Field(None, description="Media de los valores reales en el periodo.")


class ModelPeriodPerformance(BaseModel):
    """
    Rendimiento por periodo de un modelo concreto para un ticker y horizonte.
    """
    model_name: str                      = Field(description="Nombre del modelo.")
    ticker:     str                      = Field(description="Activo financiero.")
    horizon:    int                      = Field(description="Horizonte de predicción en días de trading.")
    periods:    List[PeriodPerformanceItem] = Field(description="Métricas por cada subperiodo.")
    n_periods:  int                      = Field(description="Total de subperiodos con datos.")


class PerformanceByPeriodResponse(BaseModel):
    """
    Respuesta del endpoint GET /api/v1/models/performance/by-period.

    Devuelve el rendimiento desagregado por año y régimen de mercado para
    todos los modelos entrenados que coincidan con los criterios solicitados.
    Útil para analizar qué modelos son robustos en distintos entornos de mercado.
    """
    ticker:      str                         = Field(description="Activo financiero solicitado.")
    granularity: str                         = Field(description="Granularidad temporal.")
    horizon:     int                         = Field(description="Horizonte de predicción en días.")
    n_models:    int                         = Field(description="Número de modelos con datos de periodos.")
    models:      List[ModelPeriodPerformance] = Field(description="Lista de modelos con sus métricas por periodo.")


# =========================================================================== #
# /api/v1/data/news                                                             #
# =========================================================================== #


class NewsItem(BaseModel):
    """Un artículo de noticias con score de sentimiento."""
    id:              str   = Field(description="Identificador único del artículo.")
    ticker:          str   = Field(description="Ticker de mercado principal (e.g. 'SPY').")
    headline:        str   = Field(description="Titular del artículo.")
    source:          str   = Field(description="Fuente (e.g. 'alphavantage').")
    url:             str   = Field(description="URL del artículo original.")
    published_at:    str   = Field(description="Fecha/hora de publicación en ISO 8601.")
    sentiment_score: float = Field(description="Score de sentimiento en [-1, 1].")
    sentiment_label: Literal["positive", "neutral", "negative"] = Field(
        description="Etiqueta derivada del score: positive >0.15, negative <-0.15, neutral en otro caso."
    )


# =========================================================================== #
# Briefing diario                                                               #
# =========================================================================== #


class DailyBriefing(BaseModel):
    """Briefing diario generado por LLM a partir de noticias recientes."""
    ticker:            str                                         = Field(description="Ticker de mercado.")
    generated_at:      str                                         = Field(description="Timestamp de generación en ISO 8601.")
    sentiment_summary: Literal["positive", "neutral", "negative"] = Field(description="Sentimiento agregado del briefing.")
    text:              str                                         = Field(description="Resumen generado por LLM.")
    highlights:        Optional[List[str]]                         = Field(None, description="Titulares clave destacados.")


# =========================================================================== #
# /api/v1/data/constituents                                                     #
# =========================================================================== #

class ConstituentSentiment(BaseModel):
    """Empresa del índice con su sentimiento de noticias reciente."""
    rank:            int            = Field(description="Posición por peso en el ETF (1 = mayor peso).")
    symbol:          str            = Field(description="Ticker de la empresa.")
    name:            str            = Field(description="Nombre de la empresa.")
    weight:          float          = Field(description="Peso en el ETF (0-1).")
    sentiment_score: Optional[float] = Field(None, description="Score ponderado por relevancia [-1, 1]. None si sin noticias.")
    sentiment_label: Literal["positive", "neutral", "negative", "none"] = Field(
        description="Semáforo: positive >0.10, negative <-0.10, neutral en otro caso, none sin noticias."
    )
    n_articles:      int            = Field(description="Número de artículos en los últimos 7 días.")
    last_article_at: Optional[str]  = Field(None, description="Fecha del artículo más reciente en ISO 8601.")


class ConstituentsResponse(BaseModel):
    """Top holdings del ETF con sentimiento de noticias."""
    ticker:       str
    top_n:        int
    updated_at:   Optional[str]
    constituents: List[ConstituentSentiment]


# =========================================================================== #
# Schemas de error                                                              #
# =========================================================================== #


class ErrorResponse(BaseModel):
    """Formato estándar de error para todos los endpoints."""
    error:   str = Field(description="Tipo de error. E.g. 'ModelNotFound', 'HorizonTooLarge'.")
    message: str = Field(description="Descripción legible del error.")
    detail:  Optional[str] = Field(None, description="Detalle técnico adicional (solo en desarrollo).")
