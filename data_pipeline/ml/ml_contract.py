"""
ML Contract Layer — data_pipeline/ml/ml_contract.py

Interfaz entre el pipeline de datos financieros y los modelos ML.
Responsabilidades:
  1. Leer datos de market_features sin data leakage (shift obligatorio).
  2. Construir la matriz de features X y el vector target y.
  3. Aplicar resampleo temporal (daily / weekly / monthly).
  4. Exponer funciones para entrenar, serializar y hacer inferencia.
  5. Garantizar walk-forward validation (nunca train_test_split).

REGLA ESTADÍSTICA FUNDAMENTAL — NO NEGOCIABLE:
  X[t] = features del día t-1  (shift=1 siempre)
  y[t] = log_return del período t+1 (target futuro)
"""

from __future__ import annotations

import logging
import os
import pickle
from datetime import date, datetime, timezone
from typing import Any, Dict, Iterator, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier, XGBRegressor

from data_pipeline.ml.exceptions import (
    DataInsufficientError,
    FeatureColumnNotFoundError,
    HorizonTooLargeError,
    UnsupportedGranularityError,
    UnsupportedModelError,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
# Se intenta usar el logger del proyecto; si no está disponible se crea uno
# estándar de Python para no bloquear la importación en entornos de test.
try:
    from data_pipeline.tasks.utils import setup_file_logger  # type: ignore

    logger = setup_file_logger("ml_contract")
except Exception:  # noqa: BLE001
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("ml_contract")

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

SUPPORTED_GRANULARITIES = ("daily", "weekly", "monthly")

SUPPORTED_MODELS = (
    "linear", "gradient_boosting", "random_forest", "lasso",
    "random_forest_clf", "xgboost_clf",
)

TASK_TYPES = ("regression", "classification")

# Horizon máximo absoluto (días de trading)
HORIZON_HARD_LIMIT = 252
HORIZON_WARNING_LIMIT = 63

# Columnas de resampleo y sus reglas de agregación
RESAMPLE_AGG_RULES: Dict[str, str] = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "adj_close": "last",
    "volume": "sum",
    "log_return": "sum",       # log-retornos son aditivos
    "daily_return": "sum",
    "yield_spread_10y3m": "last",
}
# Columnas con patrón vol_Nd y momentum_Nd → "last"
_VOL_MOMENTUM_PATTERN = ("vol_", "momentum_")

# ---------------------------------------------------------------------------
# Feature sets — V2 (Frente B)
# ---------------------------------------------------------------------------

# Núcleo 44 features PIT-limpias (2001-01-02+, todos los modelos)
# Binding constraint: momentum_252d / mom_12m (252 días de warm-up → 2001-01-02).
CORE_FEATURE_COLS: List[str] = [
    # Volatilidad (6)
    "vol_5d", "vol_10d", "vol_21d", "vol_63d", "vol_126d", "vol_252d",
    # Momentum corto y medio (8)
    "momentum_5d", "momentum_10d", "momentum_21d", "momentum_63d",
    "momentum_126d", "mom_1m", "mom_3m", "mom_6m",
    # Momentum largo — binding constraint 2001-01-02 (3)
    "momentum_252d", "mom_12m", "mom_accel",
    # Tendencia / régimen (5)
    "macd_histogram", "is_bull_regime", "dist_sma50", "dist_sma200", "rsi_14",
    # Volatilidad relativa (6)
    "dist_to_rolling_high", "rolling_drawdown_3m", "bb_position",
    "vol_zscore", "vol_ratio_6m", "vol_change_21d",
    # VIX (5)
    "vix_level", "vix_above_20", "vix_above_30", "vix_ratio_6m", "vix_change_21d",
    # Macro (6)
    "yield_spread_10y3m", "fed_funds_rate", "fed_funds_change_21d",
    "fed_raising_cycle", "epu_normalized", "fear_greed_proxy",
    # Estacional (5)
    "is_january", "is_december", "is_may_to_october", "month_of_year",
    "prev_day_was_down",
]
assert len(CORE_FEATURE_COLS) == 44, "CORE_FEATURE_COLS debe tener 44 elementos"

# Extras NaN-nativos: XGBoost, RF y base models del stacking
# (todos los modelos NaN-nativos con sklearn 1.8+ / xgboost 3.2+)
EXTRAS_NATIVE_COLS: List[str] = [
    "tlt_return_21d",         # TLT ETF desde 2002-08-28
    "gld_close_norm",         # GLD ETF desde 2005-05-19
    "news_sentiment_score",   # Finnhub desde 2015-02-18
    "news_lm_pos_ratio",      # LM sentiment desde 2019-09-23
    "news_lm_neg_ratio",
    "news_lm_polarity",
]

# Extras imputables (Ridge / Lasso / LSTM / GRU)
# news_lm_* excluido por cobertura < 40% — umbral de calidad
EXTRAS_IMPUTED_COLS: List[str] = [
    "tlt_return_21d",
    "gld_close_norm",
    "news_sentiment_score",
]

# Feature sets completos por familia de modelo
FEATURE_COLS_BY_MODEL: Dict[str, List[str]] = {
    "xgboost":           CORE_FEATURE_COLS + EXTRAS_NATIVE_COLS,
    "xgboost_clf":       CORE_FEATURE_COLS + EXTRAS_NATIVE_COLS,
    "random_forest":     CORE_FEATURE_COLS + EXTRAS_NATIVE_COLS,
    "random_forest_clf": CORE_FEATURE_COLS + EXTRAS_NATIVE_COLS,
    # stacking: extras van a los base models (RF+XGB, NaN-nativos);
    # el meta-LogReg solo recibe predicciones OOF + context cols del núcleo
    "stacking_clf":      CORE_FEATURE_COLS + EXTRAS_NATIVE_COLS,
    "ridge":             CORE_FEATURE_COLS + EXTRAS_IMPUTED_COLS,
    "lasso":             CORE_FEATURE_COLS + EXTRAS_IMPUTED_COLS,
    "lstm":              CORE_FEATURE_COLS + EXTRAS_IMPUTED_COLS,
    "gru":               CORE_FEATURE_COLS + EXTRAS_IMPUTED_COLS,
    "baseline_mean":     CORE_FEATURE_COLS,
}

# Columnas que se excluyen del valid_mask (conservan NaN para el modelo)
NAN_PASSTHROUGH_COLS_BY_MODEL: Dict[str, List[str]] = {
    "xgboost":           EXTRAS_NATIVE_COLS,
    "xgboost_clf":       EXTRAS_NATIVE_COLS,
    "random_forest":     EXTRAS_NATIVE_COLS,
    "random_forest_clf": EXTRAS_NATIVE_COLS,
    "stacking_clf":      EXTRAS_NATIVE_COLS,
    # Para ridge/lasso/lstm/gru los extras tienen NaN que se imputan en el
    # bucle de CV — también deben excluirse del valid_mask para mantener 2001+
    "ridge":             EXTRAS_IMPUTED_COLS,
    "lasso":             EXTRAS_IMPUTED_COLS,
    "lstm":              EXTRAS_IMPUTED_COLS,
    "gru":               EXTRAS_IMPUTED_COLS,
}

# Mecanismo de NaN por familia
IMPUTATION_MECHANISM_BY_MODEL: Dict[str, str] = {
    "ridge":  "median_fold_aware",
    "lasso":  "median_fold_aware",
    "lstm":   "median_fold_aware",
    "gru":    "median_fold_aware",
    # El resto usa "none" (NaN-nativo o sin extras con NaN)
}

# DEFAULT_FEATURE_COLS: mantiene compatibilidad con .pkl desplegados (v1 = 13 features)
# Nuevos entrenamientos deben usar CORE_FEATURE_COLS o FEATURE_COLS_BY_MODEL[model_name].
DEFAULT_FEATURE_COLS: List[str] = CORE_FEATURE_COLS


# ---------------------------------------------------------------------------
# Helpers internos
# ---------------------------------------------------------------------------


def _get_resample_rule(col: str) -> str:
    """Devuelve la regla de agregación para una columna dada."""
    if col in RESAMPLE_AGG_RULES:
        return RESAMPLE_AGG_RULES[col]
    if any(col.startswith(p) for p in _VOL_MOMENTUM_PATTERN):
        return "last"
    # Por defecto se toma el último valor
    return "last"


def _resample_dataframe(df: pd.DataFrame, granularity: str) -> pd.DataFrame:
    """
    Resamplea el DataFrame a la granularidad solicitada.

    Args:
        df: DataFrame con índice DatetimeIndex ordenado.
        granularity: 'weekly' o 'monthly'.

    Returns:
        DataFrame resampleado con el índice ajustado al último
        día del período (fin de semana o fin de mes).
    """
    freq_map = {"weekly": "W-FRI", "monthly": "ME"}
    freq = freq_map[granularity]

    agg_dict = {col: _get_resample_rule(col) for col in df.columns}
    resampled = df.resample(freq).agg(agg_dict)
    resampled = resampled.dropna(how="all")
    return resampled


def _build_target(df: pd.DataFrame, horizon: int) -> pd.Series:
    """
    Construye el vector target como retorno acumulado de los próximos
    `horizon` períodos.

    Para horizon=1: y[t] = log_return[t+1]
    Para horizon>1: y[t] = sum(log_return[t+1], ..., log_return[t+horizon])
                          = shift(-1).rolling(horizon).sum().shift(-(horizon-1))

    NOTA SOBRE LA FORMULACIÓN — equivalencia algebraica confirmada:

      Las dos formulaciones siguientes son matemáticamente idénticas
      para cualquier horizon >= 1 y producen exactamente los mismos valores:

        (A) rolling(horizon).sum().shift(-horizon)          ← original
        (B) shift(-1).rolling(horizon).sum().shift(-(h-1))  ← actual

      Ambas suman correctamente log_return[t+1]..log_return[t+horizon].
      Se usa (B) por ser más explícita sobre la dirección temporal:
      el shift(-1) inicial deja claro que se trabaja con valores futuros
      antes de acumular, lo que facilita la revisión de código.

    Args:
        df: DataFrame con columna 'log_return'.
        horizon: número de períodos hacia adelante.

    Returns:
        pd.Series con el target, mismo índice que df.
    """
    if horizon == 1:
        return df["log_return"].shift(-1)
    # shift(-1) hace explícito que trabajamos con valores futuros;
    # rolling(horizon).sum() acumula; shift(-(horizon-1)) alinea al índice t.
    # Algebraicamente equivalente al original rolling(horizon).sum().shift(-horizon).
    return df["log_return"].shift(-1).rolling(window=horizon).sum().shift(-(horizon - 1))


# ---------------------------------------------------------------------------
# Función 1: load_feature_matrix
# ---------------------------------------------------------------------------


def load_feature_matrix(
    db_url: str,
    ticker: str,
    granularity: str = "daily",
    feature_cols: Optional[List[str]] = None,
    target: str = "log_return",
    horizon: int = 1,
    min_history_days: int = 252,
    quality_filter: Optional[List[str]] = None,
    nan_passthrough_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.DatetimeIndex]:
    """
    Carga y prepara datos desde market_features para entrenamiento ML.

    La función garantiza:
      - Shift(1) aplicado a todos los features (sin data leakage).
      - El target y[t] es el retorno de los próximos `horizon` períodos.
      - Filas con vol_{min_history_days}d NULL se excluyen.
      - Filas con NaN en columnas del núcleo o en y se excluyen.
      - Columnas en nan_passthrough_cols conservan sus NaN (no participan en
        valid_mask): permiten pasar extras de cobertura limitada a modelos
        NaN-nativos (XGBoost, RF) o antes de imputación fold-aware.
      - Índice de X, y y dates es consistente.

    Args:
        db_url: SQLAlchemy connection string hacia PostgreSQL.
        ticker: Identificador del activo (e.g. 'SPY').
        granularity: Resolución temporal: 'daily' | 'weekly' | 'monthly'.
        feature_cols: Lista de columnas a usar como features. Si None,
            se usa DEFAULT_FEATURE_COLS.
        target: Columna base para construir y. Por defecto 'log_return'.
        horizon: Períodos hacia adelante para el target.
        min_history_days: Filas con vol_{min_history_days}d NULL se excluyen.
        quality_filter: Lista de valores de data_quality permitidos.
            Si None se permite ['ok', 'warning', 'unvalidated'].
        nan_passthrough_cols: Columnas excluidas de valid_mask. Conservan
            NaN en X para modelos NaN-nativos o imputación posterior.
            None o [] equivalentes (sin passthrough).

    Returns:
        X: DataFrame de features (shift=1 aplicado). Columnas en
            nan_passthrough_cols pueden contener NaN; el resto no.
        y: Series de targets, mismo índice que X.
        dates: DatetimeIndex correspondiente a cada fila.

    Raises:
        UnsupportedGranularityError: Si granularity no es válida.
        FeatureColumnNotFoundError: Si alguna feature_col no existe.
        DataInsufficientError: Si tras los filtros no quedan filas.
    """
    if granularity not in SUPPORTED_GRANULARITIES:
        raise UnsupportedGranularityError(
            f"Granularidad '{granularity}' no soportada. "
            f"Opciones válidas: {SUPPORTED_GRANULARITIES}"
        )

    if quality_filter is None:
        # NOTA DE DEUDA TÉCNICA: el pipeline actual produce filas con
        # data_quality='unvalidated' porque la validación cruzada (endpoint
        # premium de AlphaVantage) no está activa en producción.
        # Incluimos 'unvalidated' en el default para que load_feature_matrix
        # devuelva datos y no lance DataInsufficientError inmediatamente.
        #
        # Cuando cross_validation esté operativa y las filas históricas
        # estén marcadas como 'ok' o 'warning', cambiar este default a:
        #   quality_filter = ["ok", "warning"]
        quality_filter = ["ok", "warning", "unvalidated"]

    if feature_cols is None:
        feature_cols = list(DEFAULT_FEATURE_COLS)

    if nan_passthrough_cols is None:
        nan_passthrough_cols = []

    logger.info(
        "Cargando datos para ticker=%s, granularity=%s, horizon=%d",
        ticker,
        granularity,
        horizon,
    )

    # ------------------------------------------------------------------
    # Lectura de datos desde PostgreSQL
    # ------------------------------------------------------------------
    try:
        from sqlalchemy import create_engine  # noqa: PLC0415

        engine = create_engine(db_url)
        query = """
            SELECT *
            FROM public.market_features
            WHERE ticker = %(ticker)s
              AND data_quality = ANY(%(quality)s)
            ORDER BY date ASC
        """
        df = pd.read_sql(
            query,
            con=engine,
            params={"ticker": ticker, "quality": quality_filter},
            parse_dates=["date"],
        )
        engine.dispose()
    except Exception as exc:
        logger.error("Error al leer de la base de datos: %s", exc)
        raise

    if df.empty:
        raise DataInsufficientError(
            f"No se encontraron datos para ticker='{ticker}' con "
            f"quality_filter={quality_filter}."
        )

    df = df.set_index("date")
    df.index = pd.DatetimeIndex(df.index)

    # ------------------------------------------------------------------
    # Compatibilidad v1 / v2: leer columnas opcionales sin bloquear
    # V2_TODO: cuando dividend_amount y split_coefficient estén en prod,
    # añadir lógica de uso aquí (como features de evento corporativo).
    # ------------------------------------------------------------------
    for v2_col in ("dividend_amount", "split_coefficient"):
        if v2_col not in df.columns:
            logger.debug("Columna v2 '%s' no disponible (pipeline v1).", v2_col)

    # ------------------------------------------------------------------
    # Filtro has_full_history: excluir filas donde vol_{min_history_days}d es NULL
    # ------------------------------------------------------------------
    history_col = f"vol_{min_history_days}d"
    if history_col in df.columns:
        n_before = len(df)
        df = df[df[history_col].notna()]
        logger.info(
            "Filtro has_full_history (%s): eliminadas %d filas, quedan %d",
            history_col,
            n_before - len(df),
            len(df),
        )
    else:
        logger.warning(
            "Columna '%s' no encontrada. Filtro has_full_history omitido.",
            history_col,
        )

    if df.empty:
        raise DataInsufficientError(
            f"Sin datos tras aplicar filtro has_full_history ({history_col})."
        )

    # ------------------------------------------------------------------
    # Resampleo temporal (weekly / monthly)
    # ------------------------------------------------------------------
    if granularity != "daily":
        df = _resample_dataframe(df, granularity)
        logger.info(
            "Resampleo '%s' aplicado: %d períodos resultantes.", granularity, len(df)
        )

    # ------------------------------------------------------------------
    # Validar que las columnas de features existen
    # ------------------------------------------------------------------
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise FeatureColumnNotFoundError(
            f"Las siguientes columnas de features no están disponibles: {missing}. "
            f"Columnas disponibles: {list(df.columns)}"
        )

    # ------------------------------------------------------------------
    # Construcción de X con SHIFT(1) obligatorio — NO NEGOCIABLE
    # ------------------------------------------------------------------
    X = df[feature_cols].shift(1)  # X[t] = features de t-1

    # ------------------------------------------------------------------
    # Construcción del target y
    # ------------------------------------------------------------------
    if target == "target_direction":
        # target_direction is pre-computed in the pipeline as:
        #   target_direction[t] = 1 if log_return[t+1] > 0 else 0
        # It already encodes the future direction — no additional shift needed.
        if "target_direction" not in df.columns:
            raise FeatureColumnNotFoundError(
                "Columna 'target_direction' no encontrada en market_features. "
                "Ejecuta el pipeline de features con migration 007 aplicada."
            )
        y = df["target_direction"].astype(float)
    else:
        y = _build_target(df, horizon)
    y.name = "target"

    # ------------------------------------------------------------------
    # Eliminar NaN (primeras filas por shift, últimas por target futuro)
    # nan_passthrough_cols se excluyen del valid_mask: mantienen NaN en X
    # para modelos NaN-nativos (XGBoost/RF) o imputación fold-aware posterior.
    # La ventana de entrenamiento queda fijada por las columnas del núcleo.
    # ------------------------------------------------------------------
    core_mask_cols = [c for c in feature_cols if c not in nan_passthrough_cols]
    valid_mask = X[core_mask_cols].notna().all(axis=1) & y.notna()
    X = X.loc[valid_mask]
    y = y.loc[valid_mask]

    if len(X) == 0:
        raise DataInsufficientError(
            "Sin datos válidos tras aplicar shift(1) y construcción de target. "
            "Revisa el horizonte y los filtros de calidad."
        )

    dates = pd.DatetimeIndex(X.index)

    logger.info(
        "Matriz de features construida: %d filas × %d features. "
        "Rango: %s → %s",
        len(X),
        len(feature_cols),
        dates[0].date(),
        dates[-1].date(),
    )

    return X, y, dates


# ---------------------------------------------------------------------------
# Helper de inferencia: reconstruye X con columnas exactas del artefacto
# ---------------------------------------------------------------------------


def _reconstruct_inference_X(
    db_url: str,
    ticker: str,
    granularity: str,
    horizon: int,
    feature_cols: List[str],
    nan_passthrough_cols: List[str],
    imputation_mechanism: str,
    imputation_constants: Dict[str, float],
    quality_filter: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.DatetimeIndex]:
    """
    Carga features desde la BD (solo las columnas que existen en market_features)
    y reconstruye la matriz completa que vio el modelo en entrenamiento, incluyendo
    las banderas _available añadidas en-memoria por la imputación fold-aware.

    Las columnas *_available no existen en la BD: se calculan aquí a partir de
    las medianas almacenadas en imputation_constants, replicando exactamente lo
    que hizo _apply_fold_imputation durante el entrenamiento final.

    Garantiza X.columns == feature_cols (mismo conjunto y mismo orden).
    Funciona para cualquier modelo con imputation_mechanism="median_fold_aware"
    (lstm, gru, ridge, lasso) sin hardcodear los nombres de columnas extras.
    Modelos sin imputación (xgboost, rf, baseline) pasan sin modificación
    porque su feature_cols no contiene columnas _available.
    """
    db_cols = [c for c in feature_cols if not c.endswith("_available")]
    X, y, dates = load_feature_matrix(
        db_url=db_url,
        ticker=ticker,
        granularity=granularity,
        feature_cols=db_cols,
        horizon=horizon,
        quality_filter=quality_filter,
        nan_passthrough_cols=nan_passthrough_cols,
    )
    if imputation_mechanism == "median_fold_aware" and imputation_constants:
        X = X.copy()
        for col, median_val in imputation_constants.items():
            if col in X.columns:
                X[f"{col}_available"] = X[col].notna().astype(float)
                X[col] = X[col].fillna(float(median_val))
    return X.reindex(columns=feature_cols), y, dates


def apply_scaler_state(
    X: pd.DataFrame,
    scaler_state: Optional[Dict[str, Any]],
) -> pd.DataFrame:
    """
    Aplica en inferencia el StandardScaler del entrenamiento final (ridge/lasso).

    Ridge/Lasso se entrenan sobre X escalada por training.py, pero el objeto
    serializado no lleva el scaler: su estado vive en metadata.scaler_state
    ("mean_", "scale_", "feature_names"). Toda ruta que llame a model.predict()
    sobre X reconstruida debe pasar antes por aquí, exactamente una vez.

    Las columnas _available no están en feature_names y quedan sin escalar.
    scaler_state None (xgboost, rf, lstm, gru, pkl antiguos) → X sin tocar.
    """
    if scaler_state is None:
        return X
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415
    scaler = StandardScaler()
    scaler.mean_ = np.array(scaler_state["mean_"])
    scaler.scale_ = np.array(scaler_state["scale_"])
    scaler.n_features_in_ = len(scaler_state["mean_"])
    cols_to_scale = [
        c for c in scaler_state.get("feature_names", []) if c in X.columns
    ]
    if cols_to_scale:
        X = X.copy()
        X[cols_to_scale] = scaler.transform(X[cols_to_scale].values.astype(float))
    return X


# ---------------------------------------------------------------------------
# Función 2: walk_forward_split
# ---------------------------------------------------------------------------


def walk_forward_split(
    X: pd.DataFrame,
    y: pd.Series,
    dates: pd.DatetimeIndex,
    n_splits: int = 5,
    test_size: float = 0.2,
    min_train_size: float = 0.5,
    horizon: int = 1,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """
    Genera splits temporales para validación walk-forward.

    Nunca usa train_test_split aleatorio para preservar la causalidad
    temporal. Usa TimeSeriesSplit con gap=horizon para evitar que los
    targets de los últimos ejemplos de train solapen con el período de
    test: y[T] = sum(ret[T+1]…ret[T+h]), por lo que se necesitan
    gap >= h períodos de separación para que ningún retorno del test
    contribuya a un target de entrenamiento.

    Args:
        X: DataFrame de features.
        y: Series de targets.
        dates: DatetimeIndex correspondiente a cada fila.
        n_splits: Número de splits a generar.
        test_size: Fracción del total a usar como test en cada fold.
        min_train_size: Fracción mínima de datos para el primer train.
        horizon: Períodos de predicción hacia adelante. Determina el
            gap entre train y test para evitar solapamiento de targets.
            Para h=1 el comportamiento es idéntico a gap=1.

    Yields:
        (train_indices, test_indices): Arrays de índices enteros.

    Raises:
        ValueError: Si los parámetros son inconsistentes.
    """
    n = len(X)
    if n_splits < 1:
        raise ValueError(f"n_splits debe ser >= 1, recibido: {n_splits}")
    if not (0 < test_size < 1):
        raise ValueError(f"test_size debe estar en (0, 1), recibido: {test_size}")
    if not (0 < min_train_size < 1):
        raise ValueError(
            f"min_train_size debe estar en (0, 1), recibido: {min_train_size}"
        )

    n_test = max(1, int(n * test_size))
    n_min_train = max(2, int(n * min_train_size))

    # sklearn requiere: n >= n_splits * (n_test + gap) + n_min_train
    # Ajustamos n_splits hacia abajo si fuera necesario para no lanzar error.
    max_feasible_splits = max(1, (n - n_min_train) // (n_test + horizon))
    effective_splits = min(n_splits, max_feasible_splits)
    if effective_splits < n_splits:
        logger.warning(
            "n_splits reducido de %d a %d por tamaño insuficiente de datos "
            "(n=%d, n_test=%d, n_min_train=%d).",
            n_splits,
            effective_splits,
            n,
            n_test,
            n_min_train,
        )

    # gap=horizon asegura que ningún retorno del período de test
    # aparece en los targets de entrenamiento (y[T] = ret[T+1..T+h])
    tscv = TimeSeriesSplit(
        n_splits=effective_splits,
        test_size=n_test,
        gap=horizon,
    )

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        # Aplicar restricción de tamaño mínimo de train
        if len(train_idx) < n_min_train:
            logger.debug(
                "Fold %d omitido: train_size=%d < min_train_size=%d",
                fold,
                len(train_idx),
                n_min_train,
            )
            continue

        # Verificación de causalidad temporal (garantía hard)
        train_dates = dates[train_idx]
        test_dates = dates[test_idx]
        if train_dates.max() >= test_dates.min():
            logger.error(
                "Violación de causalidad detectada en fold %d: "
                "max(train_date)=%s >= min(test_date)=%s",
                fold,
                train_dates.max(),
                test_dates.min(),
            )
            raise RuntimeError(
                f"Walk-forward split produjo contaminación temporal en fold {fold}."
            )

        logger.debug(
            "Fold %d — train: %s→%s (%d muestras), test: %s→%s (%d muestras)",
            fold,
            train_dates.min().date(),
            train_dates.max().date(),
            len(train_idx),
            test_dates.min().date(),
            test_dates.max().date(),
            len(test_idx),
        )
        yield train_idx, test_idx


# ---------------------------------------------------------------------------
# Función 3: train_model
# ---------------------------------------------------------------------------


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str,
    model_params: Optional[Dict] = None,
    task_type: str = "regression",
) -> Any:
    """
    Entrena un modelo sobre los datos de entrenamiento.

    Para task_type='classification', y_train se binariza internamente:
      1 si log_return > 0, 0 si log_return <= 0.

    Args:
        X_train: DataFrame de features de entrenamiento.
        y_train: Series de targets de entrenamiento.
        model_type: Tipo de modelo. Ver SUPPORTED_MODELS.
        model_params: Parámetros del constructor del modelo. Si None,
            se usan defaults financieramente razonables.
        task_type: 'regression' | 'classification'.

    Returns:
        Modelo entrenado con interfaz sklearn (.predict(), .fit()).

    Raises:
        UnsupportedModelError: Si model_type no está soportado.
        ValueError: Si task_type no es válido.
    """
    if model_type not in SUPPORTED_MODELS:
        raise UnsupportedModelError(
            f"model_type '{model_type}' no soportado. "
            f"Opciones válidas: {SUPPORTED_MODELS}"
        )
    if task_type not in TASK_TYPES:
        raise ValueError(
            f"task_type '{task_type}' no válido. Opciones: {TASK_TYPES}"
        )

    if model_params is None:
        model_params = {}

    # ------------------------------------------------------------------
    # Binarización del target para clasificación (ocurre aquí, no antes)
    # ------------------------------------------------------------------
    if task_type == "classification":
        y_train = (y_train > 0).astype(int)
        logger.info(
            "Clasificación: target binarizado. Distribución de clases: "
            "%s",
            y_train.value_counts().to_dict(),
        )

    # ------------------------------------------------------------------
    # Defaults razonables para datos financieros de baja señal/ruido
    # ------------------------------------------------------------------
    xgb_defaults = {
        "n_estimators": 100,
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
    }

    # ------------------------------------------------------------------
    # Instanciación del modelo
    # ------------------------------------------------------------------
    if task_type == "regression":
        model_map = {
            "linear": Ridge(alpha=model_params.pop("alpha", 1.0), **model_params),
            "gradient_boosting": XGBRegressor(**{**xgb_defaults, **model_params}),
            "random_forest": RandomForestRegressor(
                n_estimators=model_params.pop("n_estimators", 100),
                random_state=model_params.pop("random_state", 42),
                **model_params,
            ),
            "lasso": Lasso(alpha=model_params.pop("alpha", 1.0), **model_params),
        }
    else:  # classification
        model_map = {
            "linear": LogisticRegression(
                C=model_params.pop("C", 1.0),
                max_iter=model_params.pop("max_iter", 1000),
                **model_params,
            ),
            "gradient_boosting": XGBClassifier(
                **{**xgb_defaults, **model_params}
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=model_params.pop("n_estimators", 100),
                random_state=model_params.pop("random_state", 42),
                **model_params,
            ),
            "lasso": LogisticRegression(
                penalty="l1",
                solver="liblinear",
                C=model_params.pop("C", 1.0),
                **model_params,
            ),
            # Dedicated classifiers (backed by full BaseForecaster classes)
            "random_forest_clf": RandomForestClassifier(
                n_estimators=model_params.pop("n_estimators", 200),
                max_depth=model_params.pop("max_depth", 5),
                random_state=model_params.pop("random_state", 42),
                class_weight="balanced",
                **model_params,
            ),
            "xgboost_clf": XGBClassifier(
                objective="binary:logistic",
                eval_metric="auc",
                n_estimators=model_params.pop("n_estimators", 300),
                max_depth=model_params.pop("max_depth", 3),
                learning_rate=model_params.pop("learning_rate", 0.05),
                verbosity=0,
                tree_method="hist",
                **{k: v for k, v in {**xgb_defaults, **model_params}.items()
                   if k not in ("n_estimators", "max_depth", "learning_rate")},
            ),
        }

    model = model_map[model_type]

    logger.info(
        "Entrenando modelo: type=%s, task=%s, n_train=%d",
        model_type,
        task_type,
        len(X_train),
    )
    model.fit(X_train, y_train)
    logger.info("Entrenamiento completado.")

    return model


# ---------------------------------------------------------------------------
# Función 4: evaluate_model
# ---------------------------------------------------------------------------


def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    task_type: str = "regression",
) -> Dict[str, float]:
    """
    Evalúa el modelo sobre el conjunto de test.

    Para regresión: mae, rmse, r2, directional_accuracy.
    Para clasificación: accuracy, precision, recall, f1, roc_auc.

    directional_accuracy es la métrica más relevante para backtest:
    mide el % de veces que el modelo acierta el signo del retorno.

    Args:
        model: Modelo entrenado con interfaz sklearn.
        X_test: Features de test.
        y_test: Targets reales de test.
        task_type: 'regression' | 'classification'.

    Returns:
        Diccionario con métricas de evaluación.
    """
    if task_type not in TASK_TYPES:
        raise ValueError(f"task_type '{task_type}' no válido. Opciones: {TASK_TYPES}")

    y_pred = model.predict(X_test)

    if task_type == "regression":
        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = float(r2_score(y_test, y_pred))
        # Directional accuracy: % de veces que el signo coincide
        directional_accuracy = float(
            np.mean(np.sign(y_pred) == np.sign(y_test))
        )
        metrics = {
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "directional_accuracy": directional_accuracy,
        }
        logger.info(
            "Evaluación (regresión): MAE=%.6f, RMSE=%.6f, R²=%.4f, "
            "Directional=%.4f",
            mae,
            rmse,
            r2,
            directional_accuracy,
        )
    else:  # classification
        # y_test_bin is idempotent when y_test already contains {0,1}
        # (e.g. loaded from target_direction column).
        y_test_bin = (y_test > 0).astype(int)
        accuracy  = float(accuracy_score(y_test_bin, y_pred))
        precision = float(precision_score(y_test_bin, y_pred, zero_division=0))
        recall    = float(recall_score(y_test_bin, y_pred, zero_division=0))
        f1        = float(f1_score(y_test_bin, y_pred, zero_division=0))
        mcc           = float(matthews_corrcoef(y_test_bin, y_pred))
        recall_bearish = float(recall_score(y_test_bin, y_pred, pos_label=0, zero_division=0))

        # ROC-AUC and Brier score use probabilities when available
        proba_available = (
            hasattr(model, "predict_proba")
            and model.predict_proba(X_test) is not None
        )
        if proba_available:
            y_prob  = model.predict_proba(X_test)[:, 1]
            roc_auc = float(roc_auc_score(y_test_bin, y_prob))
            brier   = float(brier_score_loss(y_test_bin, y_prob))
        else:
            roc_auc = float(roc_auc_score(y_test_bin, y_pred))
            brier   = float(brier_score_loss(y_test_bin, y_pred))

        metrics = {
            "accuracy":       accuracy,
            "precision":      precision,
            "recall":         recall,
            "f1":             f1,
            "roc_auc":        roc_auc,
            "brier_score":    brier,
            "mcc":            mcc,
            "recall_bearish": recall_bearish,
        }
        logger.info(
            "Evaluación (clasificación): Acc=%.4f, Prec=%.4f, "
            "Rec=%.4f, F1=%.4f, AUC=%.4f, Brier=%.4f, MCC=%.4f, RecBear=%.4f",
            accuracy, precision, recall, f1, roc_auc, brier, mcc, recall_bearish,
        )

    return metrics


# ---------------------------------------------------------------------------
# Funciones 5a/5b: save_model / load_model
# ---------------------------------------------------------------------------


def save_model(
    model: Any,
    metadata: Dict,
    model_dir: str = "models/",
) -> str:
    """
    Serializa el modelo a disco junto con su metadata de entrenamiento.

    Nombre del fichero:
      {ticker}_{granularity}_{model_type}_{horizon}d_{timestamp}.pkl

    Args:
        model: Modelo entrenado con interfaz sklearn.
        metadata: Diccionario con información del entrenamiento.
            Campos obligatorios: ticker, granularity, model_type,
            horizon, task_type, feature_cols, train_date_range,
            eval_metrics, n_train_samples, model_params.
        model_dir: Directorio donde guardar el fichero.

    Returns:
        Ruta completa al fichero guardado.

    Raises:
        ValueError: Si faltan campos obligatorios en metadata.
    """
    required_fields = [
        "ticker",
        "granularity",
        "model_type",
        "horizon",
        "task_type",
        "feature_cols",
        "train_date_range",
        "eval_metrics",
        "n_train_samples",
        "model_params",
    ]
    missing_fields = [f for f in required_fields if f not in metadata]
    if missing_fields:
        raise ValueError(
            f"Campos obligatorios faltantes en metadata: {missing_fields}"
        )

    os.makedirs(model_dir, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = (
        f"{metadata['ticker']}_{metadata['granularity']}_"
        f"{metadata['model_type']}_{metadata['horizon']}d_{timestamp}.pkl"
    )
    filepath = os.path.join(model_dir, filename)

    payload = {"model": model, "metadata": metadata}
    joblib.dump(payload, filepath)

    logger.info("Modelo guardado en: %s", filepath)
    return filepath


def load_model(model_path: str) -> Tuple[Any, Dict]:
    """
    Carga un modelo y su metadata desde disco.

    Args:
        model_path: Ruta completa al fichero .pkl generado por save_model.

    Returns:
        (model, metadata): Tupla con el modelo y su diccionario de metadata.

    Raises:
        FileNotFoundError: Si el fichero no existe.
        ValueError: Si el fichero no contiene el formato esperado.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No se encontró el fichero de modelo: {model_path}")

    payload = joblib.load(model_path)

    if not isinstance(payload, dict) or "model" not in payload or "metadata" not in payload:
        raise ValueError(
            f"El fichero '{model_path}' no tiene el formato esperado "
            "(debe contener claves 'model' y 'metadata')."
        )

    logger.info(
        "Modelo cargado desde: %s (tipo=%s, ticker=%s, horizon=%sd)",
        model_path,
        payload["metadata"].get("model_type"),
        payload["metadata"].get("ticker"),
        payload["metadata"].get("horizon"),
    )
    return payload["model"], payload["metadata"]


# ---------------------------------------------------------------------------
# Función 6: predict
# ---------------------------------------------------------------------------


def predict(
    model: Any,
    metadata: Dict,
    db_url: str,
    as_of_date: Optional[date] = None,
    n_steps: int = 1,
) -> pd.DataFrame:
    """
    Genera predicciones usando el modelo cargado.

    Para n_steps > 1 usa predicción directa (no recursiva): un modelo
    por paso. Si solo hay un modelo disponible, devuelve 1 fila con
    advertencia en el log.

    BARRERAS HARD-CODED:
      horizon_total > 63 días  → WARNING prominente.
      horizon_total > 252 días → HorizonTooLargeError.

    Args:
        model: Modelo entrenado (sklearn-compatible).
        metadata: Diccionario de metadata generado por save_model.
        db_url: SQLAlchemy connection string hacia PostgreSQL.
        as_of_date: Fecha desde la que predecir. None = hoy (UTC).
        n_steps: Número de períodos hacia adelante a predecir.

    Returns:
        DataFrame con columnas:
          prediction_date, target_date, predicted_return,
          model_type, granularity, horizon_step.

    Raises:
        HorizonTooLargeError: Si horizon_total > 252 días de trading.
    """
    if as_of_date is None:
        as_of_date = datetime.now(timezone.utc).date()

    horizon_base: int = metadata.get("horizon", 1)
    granularity: str = metadata.get("granularity", "daily")
    ticker: str = metadata.get("ticker", "SPY")
    feature_cols: List[str] = metadata.get("feature_cols", list(DEFAULT_FEATURE_COLS))
    task_type: str = metadata.get("task_type", "regression")

    # ------------------------------------------------------------------
    # Calcular horizonte total en días de trading aproximados
    # ------------------------------------------------------------------
    period_to_trading_days = {"daily": 1, "weekly": 5, "monthly": 21}
    trading_days_per_period = period_to_trading_days.get(granularity, 1)
    horizon_total_days = horizon_base * n_steps * trading_days_per_period

    if horizon_total_days > HORIZON_HARD_LIMIT:
        raise HorizonTooLargeError(
            f"Horizonte total solicitado: {horizon_total_days} días de trading "
            f"(n_steps={n_steps}, horizon={horizon_base}, granularity='{granularity}'). "
            f"Límite máximo: {HORIZON_HARD_LIMIT} días. "
            "Los modelos ML sobre retornos financieros no tienen capacidad predictiva "
            "fiable más allá de ~63 días de trading. Una predicción a este horizonte "
            "es esencialmente ruido estadístico."
        )

    if horizon_total_days > HORIZON_WARNING_LIMIT:
        logger.warning(
            "⚠️  ALTA INCERTIDUMBRE: horizonte total = %d días de trading "
            "(límite recomendado: %d). Las predicciones a este horizonte "
            "tienen muy baja fiabilidad estadística.",
            horizon_total_days,
            HORIZON_WARNING_LIMIT,
        )

    # ------------------------------------------------------------------
    # Cargar features y reconstruir columnas _available desde metadata.
    # Las columnas *_available no existen en la BD; _reconstruct_inference_X
    # las añade en-memoria usando las medianas de imputation_constants.
    # ------------------------------------------------------------------
    X, _y, dates = _reconstruct_inference_X(
        db_url=db_url,
        ticker=ticker,
        granularity=granularity,
        horizon=horizon_base,
        feature_cols=feature_cols,
        nan_passthrough_cols=metadata.get("nan_passthrough_cols", []),
        imputation_mechanism=metadata.get("imputation_mechanism", "none"),
        imputation_constants=metadata.get("imputation_constants", {}),
        quality_filter=metadata.get("quality_filter", ["ok", "warning"]),
    )

    # Escalado en inferencia (ridge/lasso); old .pkl sin scaler_state → no-op.
    X = apply_scaler_state(X, metadata.get("scaler_state"))

    # Filtrar hasta as_of_date
    mask = dates <= pd.Timestamp(as_of_date)
    if not mask.any():
        raise DataInsufficientError(
            f"No hay datos disponibles hasta as_of_date={as_of_date}."
        )

    X_latest = X.loc[mask].iloc[[-1]]  # Solo la última fila disponible

    # ------------------------------------------------------------------
    # Predicción directa para n_steps
    # ------------------------------------------------------------------
    if n_steps > 1:
        logger.warning(
            "n_steps=%d solicitado pero solo hay 1 modelo disponible. "
            "Se devolverá 1 fila. Para predicción multi-paso, entrena "
            "modelos individuales por horizonte.",
            n_steps,
        )

    records = []
    for step in range(1, n_steps + 1):
        pred_value = model.predict(X_latest)[0]
        if task_type == "classification" and hasattr(model, "predict_proba"):
            # Para clasificación devolver probabilidad de subida
            pred_value = model.predict_proba(X_latest)[0, 1]

        # Calcular target_date en días hábiles exactos
        n_business_days = step * horizon_base * trading_days_per_period
        target_date = pd.Timestamp(as_of_date) + pd.offsets.BDay(n_business_days)

        records.append(
            {
                "prediction_date": as_of_date,
                "target_date": target_date.date(),
                "predicted_return": float(pred_value),
                "model_type": metadata.get("model_type"),
                "granularity": granularity,
                "horizon_step": step,
            }
        )
        # Solo disponemos de un modelo: si el caller pide n_steps > 1
        # ya se le advirtió arriba; salimos tras el primer paso.
        if n_steps > 1:
            break

    result = pd.DataFrame(records)
    logger.info(
        "Predicción generada: as_of=%s, target=%s, predicted_return=%.6f",
        as_of_date,
        result["target_date"].iloc[0],
        result["predicted_return"].iloc[0],
    )
    return result
