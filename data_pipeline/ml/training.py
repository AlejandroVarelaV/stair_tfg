"""
data_pipeline/ml/training.py
==============================
Orquestación de entrenamiento y evaluación de modelos ML.

RESPONSABILIDADES:
  1. train_and_evaluate() — entrena un modelo con walk-forward validation,
     calcula métricas OOS consolidadas y serializa el modelo final.
  2. retrain_all() — reentrenamiento masivo de todas las combinaciones
     (ticker × model × granularity × horizon) y registro en DB.

PRINCIPIOS ESTADÍSTICOS (NO NEGOCIABLES):
  - Nunca train_test_split aleatorio: siempre walk-forward temporal.
  - X ya llega con shift(1) aplicado desde load_feature_matrix().
    training.py NO re-aplica shift. Solo pasa X tal cual a model.fit().
  - directional_accuracy es la métrica principal de producción:
    mide el % de días que el modelo acierta el signo del retorno.
  - El modelo de producción se re-entrena sobre TODO el dataset tras
    el walk-forward (estrategia standard en ML financiero).

INTEGRACIÓN CON EL PIPELINE:
  - Prefect daily_pipeline.py llama a retrain_all() como paso 12.
  - La API llama a train_and_evaluate() vía BackgroundTask cuando
    el usuario solicita reentrenamiento en vivo desde el dashboard.
  - Los modelos se guardan con serialization.save_model() y se
    registran en la tabla model_runs de PostgreSQL.

POSICIÓN EN LA ARQUITECTURA:
  ml_contract.py        → carga datos, hace split walk-forward,
                          evalúa métricas (evaluate_model)
  data_pipeline/ml/models/ → implementan fit/predict
  training.py (este)    → orquesta: instancia modelo → walk-forward
                          → métricas → modelo final → serializa → DB
  serialization.py      → save/load/get_best_model
  api/routers/          → expone todo via FastAPI
"""

from __future__ import annotations

import logging
import time
import traceback
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Contrato ML existente — no modificar
from data_pipeline.ml.ml_contract import (
    HORIZON_HARD_LIMIT,
    HORIZON_WARNING_LIMIT,
    evaluate_model,
    load_feature_matrix,
    walk_forward_split,
)
from data_pipeline.ml.exceptions import HorizonTooLargeError
from data_pipeline.ml.models.base import BaseForecaster
from data_pipeline.ml.models.registry import MODEL_REGISTRY, get_model
from data_pipeline.ml.serialization import (
    DEFAULT_MODEL_DIR,
    ModelMetadata,
    save_model,
)
from data_pipeline.ml.metrics_sharpe import _ANNUALIZATION_BY_GRANULARITY

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constantes de entrenamiento
# ---------------------------------------------------------------------------

# Splits de walk-forward por defecto.
# Con <500 muestras el contrato los reduce automáticamente.
DEFAULT_N_SPLITS: int = 5

# Fracción mínima del dataset para el primer fold de entrenamiento.
# 0.5 = al menos 50% de los datos como primer train.
DEFAULT_MIN_TRAIN_SIZE: float = 0.5

# Modelos secuenciales lentos: omitidos cuando skip_lstm=True en retrain_all
_SEQUENCE_MODELS: tuple = ("lstm", "gru")

# Calibración: fracción del fold de entrenamiento reservada para calibrar
# probabilidades con calibración isotónica post-hoc (IsotonicRegression).
_CALIB_FRAC: float = 0.20
_MIN_CALIB_SAMPLES: int = 10

# Regímenes de mercado nombrados para SPY (2000-2026).
# Cada entrada: (label, period_type, start_date, end_date) en formato ISO.
# Los periodos son no solapantes y cubren los ciclos más relevantes del TFG.
_REGIMES: List[tuple] = [
    ("dotcom_bust",      "regime", "2000-03-10", "2002-10-09"),
    ("post_dotcom_bull", "regime", "2002-10-10", "2007-10-09"),
    ("gfc",              "regime", "2007-10-10", "2009-03-09"),
    ("long_bull",        "regime", "2009-03-10", "2020-02-19"),
    ("covid_crash",      "regime", "2020-02-20", "2020-03-23"),
    ("post_covid_bull",  "regime", "2020-03-24", "2022-01-03"),
    ("fed_bear",         "regime", "2022-01-04", "2022-12-31"),
    ("recovery_2023",    "regime", "2023-01-01", "2023-12-31"),
    ("current",          "regime", "2024-01-01", "2026-12-31"),
]

# ---------------------------------------------------------------------------
# TrainingResult — dataclass de resultado
# ---------------------------------------------------------------------------


@dataclass
class TrainingResult:
    """
    Resultado completo de train_and_evaluate().

    Contiene el modelo entrenado, las métricas walk-forward por fold,
    las métricas OOS consolidadas y la ruta del fichero serializado.

    Attributes
    ----------
    model : BaseForecaster
        Modelo re-entrenado sobre todo el dataset (listo para producción).
    model_path : str
        Ruta al fichero .pkl serializado. Vacío si serialization falló.
    ticker : str
    granularity : str
    horizon : int
    task_type : str
    fold_metrics : list of dict
        Métricas por cada fold del walk-forward.
        Cada dict: {fold, n_train, n_test, mae, rmse, r2,
                    directional_accuracy, ...}
    oos_metrics : dict
        Métricas consolidadas out-of-sample (media ponderada por n_test
        sobre todos los folds). Mismas claves que fold_metrics.
    feature_cols : list of str
        Columnas de features usadas.
    trained_at : str
        Timestamp ISO 8601 UTC del entrenamiento.
    n_train_samples : int
        Muestras usadas en el entrenamiento final (todo el dataset).
    directional_acc : float
        Métrica principal. Alias de oos_metrics["directional_accuracy"].
        Separada para acceso O(1) en get_best_model().
    n_folds_completed : int
        Folds que completaron sin error. Puede ser < n_splits si hay
        datos insuficientes (walk_forward_split los reduce).
    error_msg : str
        Vacío si todo fue bien. Mensaje de error si algo falló.
    """

    model: BaseForecaster
    model_path: str
    ticker: str
    granularity: str
    horizon: int
    task_type: str
    fold_metrics: List[Dict[str, Any]]
    oos_metrics: Dict[str, float]
    feature_cols: List[str]
    trained_at: str
    n_train_samples: int
    directional_acc: float
    n_folds_completed: int = 0
    error_msg: str = ""
    fold_shap_data: List[Dict[str, Any]] = field(default_factory=list)
    # Each entry: {fold: int, shap_top10: [(feature_name, mean_abs_shap), ...]}
    best_hyperparams: Optional[Dict[str, Any]] = None
    # HP del modelo final (HPO sobre todo X, después del walk-forward).
    # NO afecta oos_metrics: esos vienen de los fold models con best_hyperparams_per_fold.
    best_hyperparams_per_fold: List[Optional[Dict[str, Any]]] = field(default_factory=list)
    # best_hp_i para cada fold externo del walk-forward (nested CV).
    # Una entrada por fold (None si HPO no aplicó a ese fold).
    hpo_dsr: Optional[float] = None
    # Deflated Sharpe Ratio del estudio HPO del modelo final (OPT-04).
    # Interpreta el Sharpe in-sample del estudio, no el Sharpe OOS nested.
    dsr_sr_obs: Optional[float] = None
    dsr_sr_std: Optional[float] = None
    dsr_skew: Optional[float] = None
    dsr_kurt: Optional[float] = None
    dsr_t_obs: Optional[int] = None
    dsr_n_trials: Optional[int] = None
    # Inputs agregados del DSR (dsr_inputs, migración 036). Poblados junto
    # con hpo_dsr — todos None si hpo_dsr es None (sin DSR que auditar).
    stacking_metrics: Optional[Dict[str, float]] = None
    # Populated for stacking_clf: oof_rf_xgb_correlation, meta_coef_rf, meta_coef_xgb.
    n_parameters: Optional[int] = None
    # Number of trainable parameters (neural networks only: LSTM, GRU). None otherwise.
    training_time_seconds: Optional[float] = None
    # Wall-clock seconds for the full train_and_evaluate() call.
    period_metrics: List[Dict[str, Any]] = field(default_factory=list)
    # Metrics per period (annual + named regimes). Each dict:
    # {period_label, period_type, period_start, period_end, n_predictions,
    #  directional_accuracy, auc_roc, mae, mean_predicted, mean_actual}
    permutation_importance_data: Dict[str, float] = field(default_factory=dict)
    # Populated for lstm/gru: feature_name → normalized importance [0, 1].
    # Computed on the last walk-forward fold using permutation_importance().

    run_tag: Optional[str] = None
    # "hpo" | "default" | None. Propagado desde train_and_evaluate(run_tag=...).
    # Persistido en model_runs.run_tag y en el nombre del pkl.


# ---------------------------------------------------------------------------
# Helpers internos
# ---------------------------------------------------------------------------


# Número máximo de muestras a pasar a TreeExplainer por fold.
# Limita el tiempo de cómputo SHAP en folds grandes sin perder representatividad.
_SHAP_MAX_SAMPLES: int = 200

# Número de top features a guardar por fold en model_shap_importance.
_SHAP_TOP_K: int = 10


def _compute_fold_shap(
    model: BaseForecaster,
    X_test: pd.DataFrame,
) -> List[Tuple[str, float]]:
    """
    Calcula SHAP values para modelos basados en árboles (RF, XGBoost).

    Usa shap.TreeExplainer sobre el modelo sklearn interno (model._model).
    No se aplica al modelo calibrado (_calibrated_model) para preservar la
    interpretabilidad sobre el árbol original, no sobre la capa isotónica.

    Parameters
    ----------
    model : BaseForecaster
        Modelo ya entrenado (fit() llamado). Debe tener atributo _model.
    X_test : pd.DataFrame
        Conjunto de test del fold. Se limita a _SHAP_MAX_SAMPLES filas.

    Returns
    -------
    list of (feature_name, mean_abs_shap), top _SHAP_TOP_K, descending.
    Lista vacía si el modelo no soporta TreeExplainer o si shap no está instalado.
    """
    try:
        import shap  # noqa: PLC0415
    except ImportError:
        logger.debug("shap no instalado — SHAP ignorado para %s.", model.model_name)
        return []

    sklearn_model = getattr(model, "_model", None)
    if sklearn_model is None:
        return []

    n = len(X_test)
    X_sample = X_test.iloc[:_SHAP_MAX_SAMPLES] if n > _SHAP_MAX_SAMPLES else X_test
    feature_names = list(X_sample.columns)

    try:
        explainer = shap.TreeExplainer(sklearn_model)
        shap_vals = explainer.shap_values(X_sample)

        shap_arr = np.asarray(shap_vals)
        if shap_arr.ndim == 3:
            # RF clasificador: shape (n_samples, n_features, n_classes)
            # Usamos la clase 1 (dirección positiva / subida)
            shap_matrix = shap_arr[:, :, 1]
        else:
            # XGBoost (clf/reg) o RF regressor: shape (n_samples, n_features)
            shap_matrix = shap_arr

        mean_abs = np.abs(shap_matrix).mean(axis=0)

        importance = sorted(
            zip(feature_names, mean_abs.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        return importance[:_SHAP_TOP_K]

    except Exception as exc:
        logger.warning(
            "SHAP cálculo fallido para modelo '%s': %s", model.model_name, exc
        )
        return []


def _save_shap_importance(
    db_url: str,
    model_run_id: Optional[int],
    ticker: str,
    model_name: str,
    task_type: str,
    fold_shap_data: List[Dict[str, Any]],
) -> None:
    """
    Inserta los SHAP values por fold en la tabla model_shap_importance.

    Best-effort: si falla no propaga la excepción. El modelo ya está
    entrenado y serializado independientemente del éxito de este paso.

    Parameters
    ----------
    db_url : str
    model_run_id : int or None
        ID de la fila en model_runs. None si la inserción en model_runs falló.
    ticker : str
    model_name : str
    task_type : str
    fold_shap_data : list of dict
        Cada dict: {"fold": int, "shap_top10": [(feature_name, mean_abs_shap), ...]}
    """
    if not fold_shap_data:
        return

    try:
        from sqlalchemy import create_engine, text  # noqa: PLC0415

        rows = []
        for entry in fold_shap_data:
            fold_idx = entry["fold"]
            for rank, (feature_name, mean_abs_shap) in enumerate(
                entry["shap_top10"], start=1
            ):
                rows.append({
                    "model_run_id": model_run_id,
                    "ticker":        ticker,
                    "model_name":    model_name,
                    "task_type":     task_type,
                    "fold_index":    fold_idx,
                    "feature_name":  feature_name,
                    "mean_abs_shap": float(mean_abs_shap),
                    "rank_in_fold":  rank,
                })

        if not rows:
            return

        query = text(
            """
            INSERT INTO model_shap_importance
                (model_run_id, ticker, model_name, task_type,
                 fold_index, feature_name, mean_abs_shap, rank_in_fold)
            VALUES
                (:model_run_id, :ticker, :model_name, :task_type,
                 :fold_index, :feature_name, :mean_abs_shap, :rank_in_fold)
            """
        )

        engine = create_engine(db_url)
        with engine.begin() as conn:
            conn.execute(query, rows)
        engine.dispose()

        logger.info(
            "SHAP: %d registros guardados para %s | %s (model_run_id=%s).",
            len(rows),
            ticker,
            model_name,
            model_run_id,
        )

    except Exception as exc:
        logger.warning(
            "No se pudo guardar SHAP importance para %s | %s: %s",
            ticker,
            model_name,
            exc,
        )


def insert_permutation_importance(
    db_url: str,
    model_run_id: Optional[int],
    ticker: str,
    model_name: str,
    task_type: str,
    importances: Dict[str, float],
    fold_index: int = 0,
) -> None:
    """
    Inserta permutation importance en model_shap_importance con method='permutation_importance'.

    Best-effort: si falla no propaga la excepción. Solo guarda top 10.

    Parameters
    ----------
    importances : Dict[str, float]
        Output de model.permutation_importance(), normalizado a [0, 1].
    fold_index : int
        Índice del fold del que proviene (normalmente el último del walk-forward).
    """
    if not importances:
        return
    try:
        from sqlalchemy import create_engine, text  # noqa: PLC0415

        sorted_items = sorted(importances.items(), key=lambda x: -x[1])[:10]

        rows = []
        for rank, (feature_name, importance) in enumerate(sorted_items, start=1):
            rows.append({
                "model_run_id": model_run_id,
                "ticker":        ticker,
                "model_name":    model_name,
                "task_type":     task_type,
                "fold_index":    fold_index,
                "feature_name":  feature_name,
                "mean_abs_shap": float(importance),
                "rank_in_fold":  rank,
                "method":        "permutation_importance",
            })

        if not rows:
            return

        query = text(
            """
            INSERT INTO model_shap_importance
                (model_run_id, ticker, model_name, task_type,
                 fold_index, feature_name, mean_abs_shap, rank_in_fold,
                 method)
            VALUES
                (:model_run_id, :ticker, :model_name, :task_type,
                 :fold_index, :feature_name, :mean_abs_shap, :rank_in_fold,
                 :method)
            """
        )
        engine = create_engine(db_url)
        with engine.begin() as conn:
            conn.execute(query, rows)
        engine.dispose()
        logger.info(
            "Permutation importance: %d registros guardados para %s | %s "
            "(model_run_id=%s).",
            len(rows),
            ticker,
            model_name,
            model_run_id,
        )
    except Exception as exc:
        logger.warning(
            "No se pudo guardar permutation importance para %s | %s: %s",
            ticker,
            model_name,
            exc,
        )


def _apply_fold_imputation(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    """
    Imputación fold-aware para columnas con NaN en X_train.

    Detecta automáticamente qué columnas tienen NaN, calcula la mediana
    exclusivamente sobre X_train (cero estadísticos globales → cero leakage),
    aplica la misma constante a X_test, y añade banderas de disponibilidad.

    Returns
    -------
    X_train_out, X_test_out, constants
        X_train_out / X_test_out: copias con NaN rellenados y columnas
        "{col}_available" añadidas (1.0 = dato real, 0.0 = imputado).
        constants: {col: mediana_train} para cada columna imputada.
    """
    cols_with_nan = [c for c in X_train.columns if X_train[c].isna().any()]
    if not cols_with_nan:
        return X_train, X_test, {}

    constants: Dict[str, float] = {}
    X_train = X_train.copy()
    X_test = X_test.copy()

    for col in cols_with_nan:
        flag_col = f"{col}_available"

        if not X_train[col].notna().any():
            # Columna enteramente NaN en el train del fold (cobertura no comenzó aún).
            # Forzar flag=0.0 y valor=0.0 en train y test: el modelo nunca vio esta
            # feature, así que usar sus valores reales en test sería extrapolación.
            X_train[flag_col] = 0.0
            X_test[flag_col] = 0.0
            X_train[col] = 0.0
            X_test[col] = 0.0
            constants[col] = 0.0
        else:
            # Caso normal: mediana calculada solo sobre el train del fold.
            # notna().any() garantiza al menos 1 valor → sin RuntimeWarning.
            X_train[flag_col] = X_train[col].notna().astype(float)
            X_test[flag_col] = X_test[col].notna().astype(float)
            train_median = float(X_train[col].median())
            constants[col] = train_median
            X_train[col] = X_train[col].fillna(train_median)
            X_test[col] = X_test[col].fillna(train_median)

    return X_train, X_test, constants


def _apply_fold_scaling(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Any]:
    """
    Escalado fold-aware para modelos lineales (ridge/lasso).

    Fitea un StandardScaler SOLO sobre X_train del fold y lo aplica a
    X_train y X_test. Excluye las columnas `_available` (banderas binarias
    generadas por _apply_fold_imputation) del scaler para preservar sus
    valores en {0.0, 1.0} — escalarlas las convertiría en ~[-1.1, +0.9],
    destruyendo su semántica de "dato real / imputado".

    Debe llamarse DESPUÉS de _apply_fold_imputation (imputar → escalar → fit).

    Returns
    -------
    X_train_scaled, X_test_scaled, scaler
        X_train_scaled / X_test_scaled: copias con columnas value_cols
        escaladas a μ=0, σ=1. Las columnas _available no se modifican.
        scaler: StandardScaler fiteado (útil para tests y para el paso final).
    """
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415

    value_cols = [c for c in X_train.columns if not c.endswith("_available")]
    scaler = StandardScaler()

    X_train = X_train.copy()
    X_test = X_test.copy()

    if value_cols:
        X_train[value_cols] = scaler.fit_transform(
            X_train[value_cols].values.astype(float)
        )
        X_test[value_cols] = scaler.transform(
            X_test[value_cols].values.astype(float)
        )

    return X_train, X_test, scaler


def _binarize_for_classification(y: pd.Series) -> pd.Series:
    """
    Binariza log-retornos para clasificación: >0 → 1, <=0 → 0.

    Consistente con ml_contract.train_model() y evaluate_model().
    Se aplica en el cálculo de directional_accuracy para clasificación.
    """
    return (y > 0).astype(int)


def _compute_directional_accuracy(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    task_type: str,
) -> float:
    """
    Calcula directional_accuracy de forma consistente con ml_contract.

    Para regresión:     np.sign(y_pred) == np.sign(y_true)
    Para clasificación: predicción 0/1 coincide con signo de y_true real.
    """
    if task_type == "regression":
        return float(np.mean(np.sign(y_pred) == np.sign(y_true)))
    else:
        y_true_bin = (y_true > 0).astype(int)
        # Para clasificación, predict() devuelve etiquetas 0/1
        y_pred_bin = (np.array(y_pred) > 0.5).astype(int)
        return float(np.mean(y_pred_bin == y_true_bin))


def _consolidate_fold_metrics(
    fold_metrics: List[Dict[str, Any]],
    task_type: str,
) -> Dict[str, float]:
    """
    Consolida métricas de todos los folds en un único dict OOS.

    Usa media ponderada por n_test (folds con más datos tienen más peso).
    Esto es más preciso que la media simple cuando los folds tienen
    tamaños distintos (frecuente en los últimos folds de TimeSeriesSplit).

    Parameters
    ----------
    fold_metrics : list of dict
        Cada dict incluye "n_test" y todas las métricas numéricas.
    task_type : str

    Returns
    -------
    dict
        Métricas consolidadas con media ponderada. Incluye siempre
        "directional_accuracy" independientemente del task_type.
    """
    if not fold_metrics:
        return {}

    total_test = sum(m.get("n_test", 1) for m in fold_metrics)
    if total_test == 0:
        return {}

    # Obtener nombres de métricas numéricas usando la UNIÓN de todas las claves
    # (no solo fold_metrics[0]) para capturar métricas que no están en el primer fold,
    # e.g. brier_score_raw / brier_score_calibrated cuando el primer fold es pequeño.
    exclude = {"fold", "n_train", "n_test", "task_type"}
    metric_names_set: set = set()
    for m in fold_metrics:
        for k, v in m.items():
            if k not in exclude and isinstance(v, (int, float)):
                metric_names_set.add(k)
    metric_names = list(metric_names_set)

    consolidated: Dict[str, float] = {}
    for metric in metric_names:
        weighted_sum = sum(
            m.get(metric, 0.0) * m.get("n_test", 1)
            for m in fold_metrics
        )
        consolidated[metric] = weighted_sum / total_test

    return consolidated


def _compute_period_metrics(
    oos_dates: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task_type: str,
    y_proba: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """
    Calcula métricas OOS desagregadas por año y por régimen de mercado.

    Genera una entrada por cada año natural presente en oos_dates
    más una entrada por cada régimen nombrado en _REGIMES que tenga
    al menos 1 predicción OOS solapante.

    Parameters
    ----------
    oos_dates : np.ndarray of np.datetime64
        Fechas de las predicciones OOS acumuladas del walk-forward.
    y_true : np.ndarray
        Log-retornos reales (regresión) o etiquetas 0/1 (clasificación).
    y_pred : np.ndarray
        Predicciones del modelo (etiquetas binarias para clasificación).
    task_type : str
        "regression" | "classification"
    y_proba : np.ndarray or None
        Probabilidades predict_proba[:,1] para clasificadores.
        Si se proporciona y task_type="classification", se usa para
        calcular AUC-ROC por período. None para regresión o cuando
        el modelo no soporta predict_proba.

    Returns
    -------
    list of dict
        Cada dict: {period_label, period_type, period_start, period_end,
                    n_predictions, directional_accuracy, auc_roc, mae,
                    mean_predicted, mean_actual}.
        auc_roc es None para regresión o sin y_proba.
        Solo se incluyen periodos con n_predictions >= 1.

    Note
    ----
    Las métricas económicas (Sharpe, Sortino, MDD, down_capture) por régimen
    se calculan mediante compute_regime_metrics() en backtest/regime_metrics.py,
    aplicada sobre BacktestResult reales (post-costes, señal real de trading).
    """
    results: List[Dict[str, Any]] = []

    dates_pd = pd.DatetimeIndex(pd.to_datetime(oos_dates))
    years_arr = dates_pd.year.to_numpy()        # int64 numpy array
    dates_ns  = dates_pd.to_numpy()             # datetime64[ns] numpy array

    def _metrics_for_mask(mask: np.ndarray, label: str, ptype: str,
                          start: str, end: str) -> Optional[Dict[str, Any]]:
        n = int(mask.sum())
        if n == 0:
            return None
        yt = y_true[mask]
        yp = y_pred[mask]
        dir_acc = _compute_directional_accuracy(yp, yt, task_type)
        mae_val = float(np.mean(np.abs(yp - yt)))

        auc = None
        if task_type == "classification" and y_proba is not None:
            from sklearn.metrics import roc_auc_score  # noqa: PLC0415
            yp_proba = y_proba[mask]
            yt_bin = (yt > 0).astype(int)
            try:
                if len(np.unique(yt_bin)) == 2:
                    auc = round(float(roc_auc_score(yt_bin, yp_proba)), 6)
            except ValueError:
                auc = None

        return {
            "period_label":         label,
            "period_type":          ptype,
            "period_start":         start,
            "period_end":           end,
            "n_predictions":        n,
            "directional_accuracy": round(dir_acc, 6),
            "auc_roc":              auc,
            "mae":                  round(mae_val, 6),
            "mean_predicted":       round(float(np.mean(yp)), 6),
            "mean_actual":          round(float(np.mean(yt)), 6),
        }

    # Periodos anuales
    for yr in sorted(np.unique(years_arr)):
        mask = (years_arr == yr)
        entry = _metrics_for_mask(
            mask=mask,
            label=str(yr),
            ptype="annual",
            start=f"{yr}-01-01",
            end=f"{yr}-12-31",
        )
        if entry:
            results.append(entry)

    # Regímenes nombrados
    for label, ptype, start_str, end_str in _REGIMES:
        start_ns = np.datetime64(start_str, "D").astype("datetime64[ns]")
        end_ns   = np.datetime64(end_str,   "D").astype("datetime64[ns]")
        mask = (dates_ns >= start_ns) & (dates_ns <= end_ns)
        entry = _metrics_for_mask(mask, label, ptype, start_str, end_str)
        if entry:
            results.append(entry)

    return results


def _save_period_metrics(
    db_url: str,
    model_run_id: Optional[int],
    model_name: str,
    ticker: str,
    period_metrics: List[Dict[str, Any]],
) -> None:
    """
    Inserta métricas por periodo en model_performance_by_period.

    Best-effort: si falla no propaga la excepción. El modelo ya está
    entrenado y sus métricas globales están en model_runs.

    Parameters
    ----------
    db_url : str
    model_run_id : int or None
        ID de la fila en model_runs. None si el registro en model_runs falló.
    model_name : str
    ticker : str
    period_metrics : list of dict
        Output de _compute_period_metrics().
    """
    if not period_metrics:
        return

    try:
        from sqlalchemy import create_engine, text  # noqa: PLC0415

        rows = []
        for pm in period_metrics:
            rows.append({
                "model_run_id":         model_run_id,
                "model_name":           model_name,
                "ticker":               ticker,
                "period_label":         pm["period_label"],
                "period_type":          pm["period_type"],
                "period_start":         pm["period_start"],
                "period_end":           pm["period_end"],
                "n_predictions":        pm["n_predictions"],
                "directional_accuracy": pm.get("directional_accuracy"),
                "auc_roc":              pm.get("auc_roc"),
                "mae":                  pm.get("mae"),
                "mean_predicted":       pm.get("mean_predicted"),
                "mean_actual":          pm.get("mean_actual"),
            })

        if not rows:
            return

        query = text(
            """
            INSERT INTO model_performance_by_period (
                model_run_id, model_name, ticker,
                period_label, period_type, period_start, period_end,
                n_predictions, directional_accuracy, auc_roc,
                mae, mean_predicted, mean_actual
            ) VALUES (
                :model_run_id, :model_name, :ticker,
                :period_label, :period_type, :period_start, :period_end,
                :n_predictions, :directional_accuracy, :auc_roc,
                :mae, :mean_predicted, :mean_actual
            )
            ON CONFLICT ON CONSTRAINT mpbp_uk
            DO UPDATE SET
                n_predictions        = EXCLUDED.n_predictions,
                directional_accuracy = EXCLUDED.directional_accuracy,
                auc_roc              = EXCLUDED.auc_roc,
                mae                  = EXCLUDED.mae,
                mean_predicted       = EXCLUDED.mean_predicted,
                mean_actual          = EXCLUDED.mean_actual
            """
        )

        engine = create_engine(db_url)
        with engine.begin() as conn:
            conn.execute(query, rows)
        engine.dispose()

        logger.info(
            "period_metrics: %d registros guardados para %s | %s (run_id=%s).",
            len(rows), ticker, model_name, model_run_id,
        )

    except Exception as exc:
        logger.warning(
            "No se pudieron guardar métricas por periodo para %s | %s: %s",
            ticker, model_name, exc,
        )


def _fit_model_for_task(
    model: BaseForecaster,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Dict[str, Any]:
    """
    Llama a model.fit() con el target apropiado para el task_type.

    Para clasificación:
      - Si hay suficientes datos (≥ _MIN_CALIB_SAMPLES en cada split),
        divide el training en 80 % fit / 20 % calibración (temporal),
        entrena en el 80 % y ajusta un calibrador isotónico en el 20 %.
      - En caso contrario, entrena en todo el training sin calibración.
      brier_score_raw y brier_score_calibrated se calculan en el holdout
      de calibración y se devuelven para que el caller los añada al dict
      de métricas del fold.

    Para regresión, pasa y_train tal cual y devuelve un dict vacío.

    Returns
    -------
    dict
        Puede contener "brier_score_raw" y "brier_score_calibrated" (float)
        para clasificadores calibrados. Vacío para regresión o cuando la
        calibración se omite por datos insuficientes.
    """
    if model.task_type == "classification":
        y_bin = _binarize_for_classification(y_train)
        n = len(X_train)
        n_calib = max(1, int(n * _CALIB_FRAC))
        n_fit = n - n_calib

        if n_fit >= _MIN_CALIB_SAMPLES and n_calib >= _MIN_CALIB_SAMPLES:
            X_fit   = X_train.iloc[:n_fit]
            y_fit   = y_bin.iloc[:n_fit]
            X_calib = X_train.iloc[n_fit:]
            y_calib = y_bin.iloc[n_fit:]

            model.fit(X_fit, y_fit)
            brier_raw, brier_cal = model.calibrate(X_calib, y_calib)

            calib_metrics: Dict[str, Any] = {}
            if brier_raw is not None:
                calib_metrics["brier_score_raw"]        = brier_raw
                calib_metrics["brier_score_calibrated"] = brier_cal
            return calib_metrics
        else:
            model.fit(X_train, y_bin)
            return {}
    else:
        model.fit(X_train, y_train)
        return {}


def _evaluate_fold(
    model: BaseForecaster,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    fold_num: int,
    n_train: int,
    horizon: int = 1,
    annualization_factor: float = 252.0,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """
    Evalúa el modelo sobre un fold de test y devuelve métricas + predicciones.

    Usa ml_contract.evaluate_model() para métricas sklearn (MAE, RMSE, R²,
    accuracy, F1, ROC-AUC) y añade directional_accuracy calculada aquí
    para regresión (evaluate_model ya la incluye, pero se recalcula para
    coherencia en clasificación donde evaluate_model no la calcula).

    Parameters
    ----------
    model : BaseForecaster
    X_test : pd.DataFrame
    y_test : pd.Series
    fold_num : int
    n_train : int

    Returns
    -------
    (dict, np.ndarray)
        Métricas del fold + metadatos {fold, n_train, n_test}, y y_pred.
        y_pred se expone para permitir la colección de predicciones OOS
        necesaria para calcular métricas por periodo en train_and_evaluate().
    """
    y_pred = model.predict(X_test)

    # evaluate_model del contrato — calcula MAE, RMSE, R² (regresión)
    # o accuracy, precision, recall, F1, ROC-AUC (clasificación)
    # También calcula directional_accuracy para regresión.
    metrics = evaluate_model(
        model=model,
        X_test=X_test,
        y_test=y_test,
        task_type=model.task_type,
    )

    # Asegurar que directional_accuracy siempre está presente
    if "directional_accuracy" not in metrics:
        metrics["directional_accuracy"] = _compute_directional_accuracy(
            y_pred=y_pred,
            y_true=y_test.values,
            task_type=model.task_type,
        )

    # Sharpe OOS del fold (usando señal continua para regresores, binaria para clf)
    try:
        from data_pipeline.ml.metrics_sharpe import sharpe_from_predictions  # noqa: PLC0415
        apply_threshold = (model.task_type == "classification")
        metrics["sharpe_ratio_oos"] = sharpe_from_predictions(
            y_true=y_test.values,
            y_pred=y_pred,
            horizon_days=horizon,
            annualization_factor=annualization_factor,
            apply_signal_threshold=apply_threshold,
        )
    except Exception:
        pass

    result = {
        "fold": fold_num,
        "n_train": n_train,
        "n_test": len(X_test),
        "task_type": model.task_type,
        **metrics,
    }

    logger.info(
        "Fold %d — n_train=%d, n_test=%d, dir_acc=%.4f, "
        "métricas=%s",
        fold_num,
        n_train,
        len(X_test),
        metrics.get("directional_accuracy", float("nan")),
        {k: f"{v:.4f}" for k, v in metrics.items() if isinstance(v, float)},
    )

    return result, y_pred


# ---------------------------------------------------------------------------
# train_and_evaluate — función principal
# ---------------------------------------------------------------------------


def train_and_evaluate(
    model: BaseForecaster,
    db_url: str,
    ticker: str,
    granularity: str,
    horizon: int,
    feature_cols: Optional[List[str]] = None,
    n_splits: int = DEFAULT_N_SPLITS,
    quality_filter: Optional[List[str]] = None,
    model_dir: str = DEFAULT_MODEL_DIR,
    serialize: bool = True,
    use_hpo: bool = False,
    hpo_n_trials: int = 50,
    nan_passthrough_cols: Optional[List[str]] = None,
    imputation_mechanism: str = "none",
    run_tag: Optional[str] = None,
) -> TrainingResult:
    """
    Entrena y evalúa un modelo con walk-forward validation.

    Flujo completo
    --------------
    1. load_feature_matrix()  → X, y, dates (shift=1 ya aplicado).
    2. walk_forward_split()   → generador de (train_idx, test_idx).
    3. Para cada fold:
         a. model.fit(X_train, y_train)          ← instancia nueva por fold
         b. model.predict(X_test)
         c. evaluate_model()                     ← métricas del fold
    4. Consolidar métricas OOS (media ponderada por n_test).
    5. Re-entrenar el modelo final sobre TODO el dataset.
    6. Serializar con save_model() si serialize=True.

    Por qué re-entrenar sobre todo el dataset en paso 5:
      Walk-forward mide la calidad predictiva OOS. El modelo de producción
      que sirve predicciones debe aprovechar todos los datos disponibles,
      incluidos los que fueron de test en los folds intermedios.
      Este es el patrón estándar en ML financiero.

    Parameters
    ----------
    model : BaseForecaster
        Instancia del modelo a entrenar. Se llama a fit() múltiples
        veces (una por fold + una final). El modelo debe ser re-inicializable
        via set_params() o creando nuevas instancias internamente.
    db_url : str
        SQLAlchemy connection string hacia PostgreSQL.
    ticker : str
        E.g. "SPY".
    granularity : str
        "daily" | "weekly" | "monthly".
    horizon : int
        Períodos hacia adelante. E.g. 1, 5, 21.
    feature_cols : list of str or None
        Features a usar. None → DEFAULT_FEATURE_COLS del contrato.
    n_splits : int
        Número de folds walk-forward. El contrato lo reduce si hay
        pocos datos.
    quality_filter : list of str or None
        Filtro de calidad de datos. None → ["ok", "warning", "unvalidated"].
    model_dir : str
        Directorio para guardar el modelo serializado.
    serialize : bool
        Si False, no guarda el modelo en disco (útil en tests).
    use_hpo : bool
        Si True, ejecuta optimización bayesiana de hiperparámetros (Optuna TPE)
        sobre los datos de entrenamiento antes del walk-forward.
        Solo soportado para random_forest, random_forest_clf, xgboost, xgboost_clf.
        Para otros modelos se ignora silenciosamente.
    hpo_n_trials : int
        Número de trials de Optuna. Default 50.

    Returns
    -------
    TrainingResult
        Dataclass con modelo entrenado, métricas y ruta del fichero.
        Si use_hpo=True, TrainingResult.best_hyperparams contiene los
        hiperparámetros encontrados por Optuna.

    Raises
    ------
    DataInsufficientError
        Si no hay datos suficientes para entrenar.
    HorizonTooLargeError
        Si horizon supera el límite de ml_contract.
    Exception
        Cualquier otro error de entrenamiento se propaga con contexto.
    """
    trained_at = datetime.now(tz=timezone.utc).isoformat()
    _wall_start = time.monotonic()

    # ── S1: Validación de horizonte — debe ocurrir antes de cargar datos ─ #
    if horizon > HORIZON_HARD_LIMIT:
        raise HorizonTooLargeError(
            f"train_and_evaluate(): horizon={horizon} supera el límite absoluto "
            f"de {HORIZON_HARD_LIMIT} días de trading. "
            "Los modelos ML sobre retornos no tienen capacidad predictiva fiable "
            "a este horizonte — el resultado sería esencialmente ruido estadístico."
        )
    if horizon > HORIZON_WARNING_LIMIT:
        warnings.warn(
            f"train_and_evaluate(): horizon={horizon} supera los "
            f"{HORIZON_WARNING_LIMIT} días recomendados. "
            "Las predicciones a este horizonte tienen baja fiabilidad estadística. "
            "Documenta esta limitación en la memoria del TFG.",
            UserWarning,
            stacklevel=2,
        )

    logger.info(
        "=== train_and_evaluate INICIO === "
        "model=%s, ticker=%s, granularity=%s, horizon=%dd, n_splits=%d",
        model.model_name,
        ticker,
        granularity,
        horizon,
        n_splits,
    )

    # ── 1. Cargar datos ──────────────────────────────────────────────── #
    if nan_passthrough_cols is None:
        nan_passthrough_cols = []

    X, y, dates = load_feature_matrix(
        db_url=db_url,
        ticker=ticker,
        granularity=granularity,
        feature_cols=feature_cols,
        horizon=horizon,
        quality_filter=quality_filter,
        nan_passthrough_cols=nan_passthrough_cols,
    )

    # effective_feature_cols se actualiza después de la imputación final
    # para incluir las columnas _available añadidas en ese paso.
    effective_feature_cols = list(X.columns)
    logger.info(
        "Datos cargados: %d filas × %d features. "
        "Rango: %s → %s",
        len(X),
        len(effective_feature_cols),
        dates[0].date() if len(dates) > 0 else "N/A",
        dates[-1].date() if len(dates) > 0 else "N/A",
    )

    # ── 1b. HPO — inicialización ─────────────────────────────────────── #
    # HPO nested: optimize_hyperparams se llama DENTRO del bucle fold (paso 3a.2),
    # recibiendo solo X_train del fold externo. OPT-01 corregido.
    best_hyperparams: Optional[Dict[str, Any]] = None   # final model HP (paso 5)
    best_hyperparams_per_fold: List[Optional[Dict[str, Any]]] = []
    hpo_dsr_final: Optional[float] = None
    # Inputs agregados del DSR del modelo final (dsr_inputs, migración 036).
    dsr_sr_obs_final: Optional[float] = None
    dsr_sr_std_final: Optional[float] = None
    dsr_skew_final: Optional[float] = None
    dsr_kurt_final: Optional[float] = None
    dsr_t_obs_final: Optional[int] = None
    dsr_n_trials_final: Optional[int] = None

    # ── 2. Walk-forward split + entrenamiento por fold ───────────────── #
    fold_metrics: List[Dict[str, Any]] = []
    fold_shap_data: List[Dict[str, Any]] = []
    fold_num = 0

    # Tracking vars for permutation importance (lstm/gru: last fold only)
    _pi_last_model:  Optional[BaseForecaster] = None
    _pi_last_X_test: Optional[pd.DataFrame]   = None
    _pi_last_y_test: Optional[pd.Series]       = None

    # Colección de predicciones OOS para calcular métricas por periodo
    oos_dates_list:  List[np.ndarray] = []
    oos_y_true_list: List[np.ndarray] = []
    oos_y_pred_list: List[np.ndarray] = []
    oos_y_proba_list: List[np.ndarray] = []
    _proba_collection_failed: bool = False

    # Obtener parámetros actuales para re-instanciar en cada fold
    # (después de HPO, model_params ya refleja los mejores hiperparámetros)
    model_params = model.get_params()
    model_class = type(model)

    for train_idx, test_idx in walk_forward_split(
        X=X,
        y=y,
        dates=dates,
        n_splits=n_splits,
        horizon=horizon,
    ):
        fold_num += 1

        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]
        X_test  = X.iloc[test_idx]
        y_test  = y.iloc[test_idx]

        # Re-instanciar el modelo por fold para evitar estado residual.
        # Necesario especialmente para LSTM que guarda pesos de la red.
        # Para modelos sklearn el re-fit sobrescribe el estado, pero
        # re-instanciar es más seguro y explícito.
        try:
            fold_model = model_class(**model_params)
        except TypeError:
            # Fallback: algunos modelos pueden tener params que no son
            # kwargs del constructor (e.g. MeanReturnBaseline sin params).
            fold_model = model_class()

        logger.info(
            "Fold %d: train=%d muestras [%s → %s], test=%d muestras [%s → %s]",
            fold_num,
            len(train_idx),
            dates[train_idx[0]].date(),
            dates[train_idx[-1]].date(),
            len(test_idx),
            dates[test_idx[0]].date(),
            dates[test_idx[-1]].date(),
        )

        # ── 3a. Imputación fold-aware (solo median_fold_aware) ────────── #
        # Mediana calculada exclusivamente sobre X_train (este fold).
        # La misma constante se aplica a X_test sin re-fitar.
        # Banderas _available añadidas ANTES de imputar (posición NaN original).
        if imputation_mechanism == "median_fold_aware":
            X_train, X_test, _ = _apply_fold_imputation(X_train, X_test)

        # ── 3a.5. Escalado fold-aware (ridge/lasso) ──────────────────── #
        # Orden: imputar → escalar → fit.
        # Solo para modelos lineales con median_fold_aware: después de la
        # imputación existen columnas _available que el scaler debe excluir.
        # Los escaladores de fold se descartan; solo el final se persiste.
        if (
            imputation_mechanism == "median_fold_aware"
            and fold_model.model_name in ("ridge", "lasso")
        ):
            X_train, X_test, _ = _apply_fold_scaling(X_train, X_test)

        # ── 3a.2. HPO nested por fold (OPT-01 corregido) ─────────────── #
        # X_train ya contiene solo el slice del fold externo de entrenamiento
        # (imputado y, para ridge/lasso, escalado). HPO interno nunca ve
        # los índices de test_idx del fold externo.
        if use_hpo:
            from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta  # noqa: PLC0415
            fold_best_hp: Optional[Dict[str, Any]] = None
            try:
                _raw_hp = optimize_hyperparams(
                    model_name=fold_model.model_name,
                    X_train=X_train,
                    y_train=y_train,
                    horizon=horizon,
                    task_type=fold_model.task_type,
                    n_trials=hpo_n_trials,
                    annualization_factor=_ANNUALIZATION_BY_GRANULARITY[granularity],
                )
                fold_best_hp = strip_hpo_meta(_raw_hp) if _raw_hp else None
                if fold_best_hp:
                    fold_model.set_params(**fold_best_hp)
                    logger.info(
                        "Fold %d: HPO aplicó %s", fold_num, fold_best_hp
                    )
            except Exception as exc:
                logger.warning(
                    "Fold %d: HPO falló — se usarán defaults. Error: %s",
                    fold_num, exc,
                )
            best_hyperparams_per_fold.append(fold_best_hp)

        # ── 3b. Entrenar (+ calibrar si es clasificador) ─────────────── #
        try:
            calib_metrics = _fit_model_for_task(fold_model, X_train, y_train)
        except Exception as exc:
            logger.error(
                "Fold %d: error en fit(). Se omite este fold. Error: %s",
                fold_num,
                exc,
            )
            continue

        # ── 3c. Predecir y evaluar ───────────────────────────────────── #
        try:
            metrics, y_pred_fold = _evaluate_fold(
                model=fold_model,
                X_test=X_test,
                y_test=y_test,
                fold_num=fold_num,
                n_train=len(train_idx),
                horizon=horizon,
                annualization_factor=_ANNUALIZATION_BY_GRANULARITY[granularity],
            )
            # Añadir métricas de calibración (brier_score_raw, brier_score_calibrated)
            metrics.update(calib_metrics)
            fold_metrics.append(metrics)

            # Acumular predicciones OOS para métricas por periodo
            oos_dates_list.append(dates[test_idx])
            oos_y_true_list.append(y_test.values)
            oos_y_pred_list.append(y_pred_fold)

            # Acumular probabilidades OOS para AUC por periodo (clasificación)
            if not _proba_collection_failed and fold_model.task_type == "classification":
                try:
                    oos_y_proba_list.append(fold_model.predict_proba(X_test)[:, 1])
                except Exception:
                    _proba_collection_failed = True
                    oos_y_proba_list.clear()
        except Exception as exc:
            logger.error(
                "Fold %d: error en evaluate. Se omite. Error: %s",
                fold_num,
                exc,
            )
            continue

        # ── 3d. SHAP values para modelos de árbol ────────────────────── #
        shap_top10 = _compute_fold_shap(fold_model, X_test)
        if shap_top10:
            fold_shap_data.append({"fold": fold_num, "shap_top10": shap_top10})

        # ── 3e. Capturar último fold para permutation importance (lstm/gru) ── #
        if model.model_name in ("lstm", "gru"):
            _pi_last_model  = fold_model
            _pi_last_X_test = X_test
            _pi_last_y_test = y_test

    n_folds_completed = len(fold_metrics)
    logger.info(
        "Walk-forward completado: %d/%d folds exitosos.",
        n_folds_completed,
        n_splits,
    )

    # ── 3f. Permutation importance (lstm/gru, último fold) ─────────────── #
    permutation_importance_data: Dict[str, float] = {}
    if (
        model.model_name in ("lstm", "gru")
        and _pi_last_model is not None
        and _pi_last_X_test is not None
        and _pi_last_y_test is not None
    ):
        try:
            permutation_importance_data = _pi_last_model.permutation_importance(
                X_val=_pi_last_X_test,
                y_val=_pi_last_y_test,
                n_repeats=5,
            )
        except Exception as exc:
            logger.warning(
                "Permutation importance falló para %s/%s: %s",
                model.model_name,
                ticker,
                exc,
            )

    # ── 3g. Métricas por periodo (OOS acumulado) ─────────────────────── #
    period_metrics: List[Dict[str, Any]] = []
    if oos_dates_list:
        all_oos_dates  = np.concatenate(oos_dates_list)
        all_oos_y_true = np.concatenate(oos_y_true_list)
        all_oos_y_pred = np.concatenate(oos_y_pred_list)
        all_oos_y_proba = (
            np.concatenate(oos_y_proba_list) if oos_y_proba_list else None
        )
        period_metrics = _compute_period_metrics(
            oos_dates=all_oos_dates,
            y_true=all_oos_y_true,
            y_pred=all_oos_y_pred,
            task_type=model.task_type,
            y_proba=all_oos_y_proba,
        )

    # ── 4. Consolidar métricas OOS ───────────────────────────────────── #
    oos_metrics = _consolidate_fold_metrics(fold_metrics, model.task_type)
    directional_acc = oos_metrics.get("directional_accuracy", 0.0)

    logger.info(
        "Métricas OOS consolidadas: %s",
        {k: f"{v:.4f}" for k, v in oos_metrics.items()},
    )

    # ── 5. Re-entrenar modelo final sobre TODO el dataset ────────────── #
    logger.info(
        "Entrenando modelo final sobre todo el dataset (%d muestras)...",
        len(X),
    )
    # Imputación final: mediana calculada sobre TODO X (ventana completa).
    # Se almacena en metadata para poder reproducirla en inferencia.
    final_imputation_constants: Dict[str, float] = {}
    if imputation_mechanism == "median_fold_aware":
        X_final = X.copy()
        y_final = y.copy()
        cols_with_nan = [c for c in X_final.columns if X_final[c].isna().any()]
        for col in cols_with_nan:
            flag_col = f"{col}_available"
            X_final[flag_col] = X_final[col].notna().astype(float)
            raw_final = X_final[col].median()
            final_median = float(raw_final) if pd.notna(raw_final) else 0.0
            final_imputation_constants[col] = final_median
            X_final[col] = X_final[col].fillna(final_median)
        X = X_final
        # Actualizar effective_feature_cols para incluir las flag columns
        effective_feature_cols = list(X.columns)

    # ── HPO sobre el dataset completo para el modelo final ───────────── #
    # ACLARACIÓN A: Las métricas OOS (oos_metrics, fold_metrics) vienen de los
    # fold models con best_hp_i (nested CV, paso 3a.2). Este bloque tunea SOLO
    # el modelo final que se serializa para inferencia. Nunca modifica los OOS.
    if use_hpo:
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta  # noqa: PLC0415
        try:
            # X aquí está imputado pero no escalado para ridge/lasso.
            # El objetivo de HPO aplica su propio scaler internamente (OPT-05).
            _raw_final_hp = optimize_hyperparams(
                model_name=model.model_name,
                X_train=X,
                y_train=y,
                horizon=horizon,
                task_type=model.task_type,
                n_trials=hpo_n_trials,
                annualization_factor=_ANNUALIZATION_BY_GRANULARITY[granularity],
            )
            hpo_dsr_final = _raw_final_hp.get("_hpo_dsr")
            if hpo_dsr_final is not None:
                dsr_sr_obs_final   = _raw_final_hp.get("_hpo_sr")
                dsr_sr_std_final   = _raw_final_hp.get("_hpo_sr_std")
                dsr_skew_final     = _raw_final_hp.get("_hpo_skew")
                dsr_kurt_final     = _raw_final_hp.get("_hpo_kurt")
                dsr_t_obs_final    = _raw_final_hp.get("_hpo_t_obs")
                dsr_n_trials_final = _raw_final_hp.get("_hpo_n_trials")
            best_hyperparams = strip_hpo_meta(_raw_final_hp) if _raw_final_hp else None
            if best_hyperparams:
                model.set_params(**best_hyperparams)
                logger.info(
                    "HPO modelo final: HP aplicados: %s (DSR=%.4f)",
                    best_hyperparams,
                    hpo_dsr_final if hpo_dsr_final is not None else float("nan"),
                )
        except Exception as exc:
            logger.warning("HPO modelo final falló — se usarán defaults. Error: %s", exc)

    # ── Escalado final para modelos lineales (ridge/lasso) ───────────── #
    # Fitear sobre TODO X (ventana final, ya imputada) y persistir el estado
    # del scaler en metadata para que predict() pueda reproducir la misma
    # normalización sin data leakage (los datos nuevos se transforman con
    # la media/escala del conjunto de entrenamiento final).
    final_scaler_state: Optional[Dict[str, Any]] = None
    if (
        imputation_mechanism == "median_fold_aware"
        and model.model_name in ("ridge", "lasso")
    ):
        from sklearn.preprocessing import StandardScaler as _FinalSS  # noqa: PLC0415

        _value_cols_final = [c for c in X.columns if not c.endswith("_available")]
        if _value_cols_final:
            _scaler_final = _FinalSS()
            X = X.copy()
            X[_value_cols_final] = _scaler_final.fit_transform(
                X[_value_cols_final].values.astype(float)
            )
            final_scaler_state = {
                "mean_":         _scaler_final.mean_.tolist(),
                "scale_":        _scaler_final.scale_.tolist(),
                "feature_names": _value_cols_final,
            }
            logger.info(
                "Scaler final fiteado para '%s': %d value_cols, "
                "%d flag_cols excluidas.",
                model.model_name,
                len(_value_cols_final),
                len(X.columns) - len(_value_cols_final),
            )

    final_calib_metrics = _fit_model_for_task(model, X, y)
    is_calibrated = bool(final_calib_metrics)
    n_train_samples = len(X)

    # Extraer métricas de stacking si aplica (solo stacking_clf)
    stacking_metrics: Optional[Dict[str, Any]] = getattr(
        model, "_stacking_metadata", None
    )

    # Parámetros entrenables (LSTM, GRU) y tiempo total de entrenamiento
    n_parameters: Optional[int] = getattr(model, "count_parameters", lambda: None)()
    training_time_seconds: float = round(time.monotonic() - _wall_start, 2)

    logger.info(
        "Modelo final entrenado%s.",
        " (con calibración isotónica)" if is_calibrated else "",
    )

    # ── 6. Serializar ────────────────────────────────────────────────── #
    model_path = ""
    if serialize:
        metadata = ModelMetadata(
            model_name=model.model_name,
            ticker=ticker,
            granularity=granularity,
            horizon=horizon,
            task_type=model.task_type,
            feature_cols=effective_feature_cols,
            oos_metrics=oos_metrics,
            directional_acc=directional_acc,
            oos_sharpe=oos_metrics.get("sharpe_ratio_oos"),
            trained_at=trained_at,
            n_train_samples=n_train_samples,
            model_params=model_params,
            fold_metrics=fold_metrics,
            quality_filter=quality_filter or ["ok", "warning", "unvalidated"],
            is_calibrated=is_calibrated,
            nan_passthrough_cols=nan_passthrough_cols,
            imputation_mechanism=imputation_mechanism,
            imputation_constants=final_imputation_constants,
            scaler_state=final_scaler_state,
            run_tag=run_tag,
        )
        try:
            model_path = save_model(model, metadata, model_dir=model_dir)
        except Exception as exc:
            logger.error(
                "Error al serializar el modelo '%s': %s. "
                "El modelo entrenado se devuelve en memoria.",
                model.model_name,
                exc,
            )

    logger.info(
        "=== train_and_evaluate FIN === "
        "model=%s, dir_acc=%.4f, path=%s",
        model.model_name,
        directional_acc,
        model_path or "(no serializado)",
    )

    return TrainingResult(
        model=model,
        model_path=model_path,
        ticker=ticker,
        granularity=granularity,
        horizon=horizon,
        task_type=model.task_type,
        fold_metrics=fold_metrics,
        oos_metrics=oos_metrics,
        feature_cols=effective_feature_cols,
        trained_at=trained_at,
        n_train_samples=n_train_samples,
        directional_acc=directional_acc,
        n_folds_completed=n_folds_completed,
        fold_shap_data=fold_shap_data,
        best_hyperparams=best_hyperparams if best_hyperparams else None,
        best_hyperparams_per_fold=best_hyperparams_per_fold,
        hpo_dsr=hpo_dsr_final,
        dsr_sr_obs=dsr_sr_obs_final,
        dsr_sr_std=dsr_sr_std_final,
        dsr_skew=dsr_skew_final,
        dsr_kurt=dsr_kurt_final,
        dsr_t_obs=dsr_t_obs_final,
        dsr_n_trials=dsr_n_trials_final,
        stacking_metrics=stacking_metrics,
        n_parameters=n_parameters,
        training_time_seconds=training_time_seconds,
        period_metrics=period_metrics,
        permutation_importance_data=permutation_importance_data,
        run_tag=run_tag,
    )


# ---------------------------------------------------------------------------
# _register_model_run — registro en DB
# ---------------------------------------------------------------------------


def _register_model_run(
    db_url: str,
    result: TrainingResult,
    status: str = "ok",
    error_msg: str = "",
    owner_user_id: Optional[int] = None,
    source_optimize_job_id: Optional[int] = None,
) -> Optional[int]:
    """
    Inserta un registro en la tabla model_runs de PostgreSQL.

    Schema (004_model_runs.sql; owner_user_id/source_optimize_job_id
    añadidos en 033_model_runs_owner.sql):
        ticker, model_name, granularity, horizon, task_type,
        trained_at, directional_acc, oos_mae, oos_rmse, oos_r2,
        n_train_samples, model_path, status, error_msg.

    Parameters
    ----------
    db_url : str
    result : TrainingResult
    status : str
        "ok" | "error"
    error_msg : str
        Mensaje de error si status="error".
    owner_user_id : int, opcional
        None (default) → modelo PÚBLICO, igual que antes de 033. Con un
        user_id, el modelo queda PRIVADO de ese usuario (cola `jobs`,
        verbo retrain caso B — ver scripts/run_job_worker.py).
    source_optimize_job_id : int, opcional
        FK al job 'optimize' (tabla jobs) cuyo best_params/DSR se
        heredaron para este entrenamiento. Trazabilidad del caso B.

    Notes
    -----
    Usa INSERT ... ON CONFLICT DO UPDATE para que reentrenamientos
    del mismo (ticker, model_name, granularity, horizon, trained_at)
    actualicen el registro en lugar de lanzar IntegrityError.
    La constraint UNIQUE de model_runs incluye trained_at como
    desempate, por lo que en la práctica cada run tiene su propio
    registro (timestamps son únicos al segundo).
    """
    try:
        from sqlalchemy import create_engine, text  # noqa: PLC0415

        oos = result.oos_metrics

        import json  # noqa: PLC0415

        query = text(
            """
            INSERT INTO model_runs (
                ticker, model_name, granularity, horizon, task_type,
                trained_at, directional_acc, oos_mae, oos_rmse, oos_r2,
                oos_accuracy, oos_f1, oos_roc_auc, oos_brier_score, oos_mcc,
                oos_brier_score_raw, oos_brier_score_calibrated,
                oos_sharpe, oos_recall_bearish,
                n_train_samples, model_path, status, error_msg,
                best_hyperparams,
                oof_rf_xgb_correlation, meta_coef_rf, meta_coef_xgb,
                n_parameters, training_time_seconds,
                optuna_dsr, run_tag, owner_user_id, source_optimize_job_id
            ) VALUES (
                :ticker, :model_name, :granularity, :horizon, :task_type,
                :trained_at, :directional_acc, :oos_mae, :oos_rmse, :oos_r2,
                :oos_accuracy, :oos_f1, :oos_roc_auc, :oos_brier_score, :oos_mcc,
                :oos_brier_score_raw, :oos_brier_score_calibrated,
                :oos_sharpe, :oos_recall_bearish,
                :n_train_samples, :model_path, :status, :error_msg,
                CAST(:best_hyperparams AS JSONB),
                :oof_rf_xgb_correlation, :meta_coef_rf, :meta_coef_xgb,
                :n_parameters, :training_time_seconds,
                :optuna_dsr, :run_tag, :owner_user_id, :source_optimize_job_id
            )
            ON CONFLICT ON CONSTRAINT model_runs_uk
            DO UPDATE SET
                directional_acc             = EXCLUDED.directional_acc,
                oos_mae                     = EXCLUDED.oos_mae,
                oos_rmse                    = EXCLUDED.oos_rmse,
                oos_r2                      = EXCLUDED.oos_r2,
                oos_accuracy                = EXCLUDED.oos_accuracy,
                oos_f1                      = EXCLUDED.oos_f1,
                oos_roc_auc                 = EXCLUDED.oos_roc_auc,
                oos_brier_score             = EXCLUDED.oos_brier_score,
                oos_mcc                     = EXCLUDED.oos_mcc,
                oos_brier_score_raw         = EXCLUDED.oos_brier_score_raw,
                oos_brier_score_calibrated  = EXCLUDED.oos_brier_score_calibrated,
                oos_sharpe                  = EXCLUDED.oos_sharpe,
                oos_recall_bearish          = EXCLUDED.oos_recall_bearish,
                n_train_samples             = EXCLUDED.n_train_samples,
                model_path                  = EXCLUDED.model_path,
                status                      = EXCLUDED.status,
                error_msg                   = EXCLUDED.error_msg,
                best_hyperparams            = EXCLUDED.best_hyperparams,
                oof_rf_xgb_correlation      = EXCLUDED.oof_rf_xgb_correlation,
                meta_coef_rf                = EXCLUDED.meta_coef_rf,
                meta_coef_xgb               = EXCLUDED.meta_coef_xgb,
                n_parameters                = EXCLUDED.n_parameters,
                training_time_seconds       = EXCLUDED.training_time_seconds,
                optuna_dsr                  = EXCLUDED.optuna_dsr,
                run_tag                     = EXCLUDED.run_tag,
                owner_user_id               = EXCLUDED.owner_user_id,
                source_optimize_job_id      = EXCLUDED.source_optimize_job_id
            RETURNING id
            """
        )

        _best_hp = result.best_hyperparams
        _stk = result.stacking_metrics or {}
        params = {
            "ticker":                       result.ticker,
            "model_name":                   result.model.model_name,
            "granularity":                  result.granularity,
            "horizon":                      result.horizon,
            "task_type":                    result.task_type,
            "trained_at":                   result.trained_at,
            "directional_acc":              result.directional_acc,
            "oos_mae":                      oos.get("mae"),
            "oos_rmse":                     oos.get("rmse"),
            "oos_r2":                       oos.get("r2"),
            "oos_accuracy":                 oos.get("accuracy"),
            "oos_f1":                       oos.get("f1"),
            "oos_roc_auc":                  oos.get("roc_auc"),
            "oos_brier_score":              oos.get("brier_score"),
            "oos_mcc":                      oos.get("mcc"),
            "oos_brier_score_raw":          oos.get("brier_score_raw"),
            "oos_brier_score_calibrated":   oos.get("brier_score_calibrated"),
            "oos_sharpe":                   oos.get("sharpe_ratio_oos"),
            "oos_recall_bearish":           oos.get("recall_bearish"),
            "n_train_samples":              result.n_train_samples,
            "model_path":                   result.model_path or None,
            "status":                       status,
            "error_msg":                    error_msg or None,
            "best_hyperparams":             json.dumps(_best_hp) if _best_hp else None,
            "oof_rf_xgb_correlation":       _stk.get("oof_rf_xgb_correlation"),
            "meta_coef_rf":                 _stk.get("meta_coef_rf"),
            "meta_coef_xgb":                _stk.get("meta_coef_xgb"),
            "n_parameters":                 result.n_parameters,
            "training_time_seconds":        result.training_time_seconds,
            "optuna_dsr":                   result.hpo_dsr,
            "run_tag":                      getattr(result, "run_tag", None),
            "owner_user_id":                owner_user_id,
            "source_optimize_job_id":       source_optimize_job_id,
        }

        engine = create_engine(db_url)
        with engine.begin() as conn:
            row = conn.execute(query, params).fetchone()
        engine.dispose()

        run_id: Optional[int] = row[0] if row else None
        logger.info(
            "model_runs: registro insertado para %s | %s | h=%dd | status=%s | id=%s",
            result.ticker,
            result.model.model_name,
            result.horizon,
            status,
            run_id,
        )

        if result.hpo_dsr is not None:
            logger.info(
                "HPO DSR (modelo final, OPT-04): %.4f para %s | h=%dd — persistido en model_runs.optuna_dsr.",
                result.hpo_dsr,
                result.model.model_name,
                result.horizon,
            )

            # ── Persistir los inputs del DSR (dsr_inputs, migración 036) ── #
            # source_optimize_job_id no-None ⇒ caso B (los inputs vienen de
            # la optimización heredada, ver _handle_retrain_from_optimize);
            # None ⇒ 'hpo' (inputs calculados dentro de este entrenamiento).
            _dsr_inputs = {
                "sr_obs_annualized":               result.dsr_sr_obs,
                "sr_std_across_trials_annualized":  result.dsr_sr_std,
                "skewness":                          result.dsr_skew,
                "kurtosis":                          result.dsr_kurt,
                "t_obs":                             result.dsr_t_obs,
                "n_trials":                          result.dsr_n_trials,
            }
            if run_id is not None and all(v is not None for v in _dsr_inputs.values()):
                try:
                    from data_pipeline.ml.serialization import persist_dsr_inputs  # noqa: PLC0415
                    persist_dsr_inputs(
                        db_url=db_url,
                        model_run_id=run_id,
                        inputs=_dsr_inputs,
                        source="optimize_job" if source_optimize_job_id is not None else "hpo",
                        source_optimize_job_id=source_optimize_job_id,
                    )
                except Exception as exc:
                    logger.warning(
                        "No se pudo persistir dsr_inputs para model_run_id=%s: %s",
                        run_id, exc,
                    )
            else:
                logger.warning(
                    "model_run_id=%s tiene optuna_dsr pero faltan inputs para "
                    "dsr_inputs (%s) — no se persiste fila de auditoría.",
                    run_id, _dsr_inputs,
                )

        return run_id

    except Exception as exc:
        # No propagar: el registro en DB es best-effort.
        # El modelo ya está entrenado y serializado.
        logger.warning(
            "No se pudo registrar en model_runs: %s. "
            "El modelo está disponible en: %s",
            exc,
            result.model_path,
        )
        return None


# ---------------------------------------------------------------------------
# retrain_all — reentrenamiento masivo
# ---------------------------------------------------------------------------


def retrain_all(
    db_url: str,
    tickers: List[str],
    model_names: Optional[List[str]] = None,
    granularities: List[str] = None,
    horizons: List[int] = None,
    n_splits: int = DEFAULT_N_SPLITS,
    model_dir: str = DEFAULT_MODEL_DIR,
    skip_lstm: bool = False,
    feature_cols_by_model: Optional[Dict[str, List[str]]] = None,
    nan_passthrough_cols_by_model: Optional[Dict[str, List[str]]] = None,
    imputation_mechanism_by_model: Optional[Dict[str, str]] = None,
) -> Dict[str, TrainingResult]:
    """
    Reentrenamiento masivo de todos los modelos registrados.

    Itera sobre el producto cartesiano:
        tickers × model_names × granularities × horizons

    Para SPY con 6 modelos × 3 horizontes = 18 entrenamientos.
    Con LSTM y epochs=50 puede tardar 30-90 minutos en CPU.

    Llamado por:
      - Prefect daily_pipeline.py (paso 12) si hay nuevos datos.
      - API POST /api/v1/models/retrain (sin ticker/model específicos).

    Parameters
    ----------
    db_url : str
        SQLAlchemy connection string.
    tickers : list of str
        Activos a reentrenar. E.g. ["SPY", "QQQ"].
    model_names : list of str or None
        Modelos a reentrenar. None → todos los de MODEL_REGISTRY.
    granularities : list of str or None
        Granularidades. None → ["daily"].
    horizons : list of int or None
        Horizontes. None → [1, 5, 21].
    n_splits : int
        Folds de walk-forward para cada entrenamiento.
    model_dir : str
        Directorio donde guardar los modelos serializados.
    skip_lstm : bool
        Si True, omite LSTMForecast del reentrenamiento masivo.
        Útil para runs rápidos de validación del pipeline.

    Returns
    -------
    dict
        Clave: "{ticker}_{model_name}_{granularity}_{horizon}d"
        Valor: TrainingResult (o None si el entrenamiento falló).

    Notes
    -----
    Los errores individuales NO detienen el proceso global.
    Cada fallo se loggea como ERROR y el bucle continúa.
    El resumen final indica cuántos entrenamientos fueron exitosos.

    La combinación clave (ticker, model_name, granularity, horizon)
    identifica unívocamente un "puesto de modelo" en producción.
    Siempre habrá como máximo un modelo "activo" por puesto
    (el más reciente con mejor directional_acc).
    """
    # Defaults
    if model_names is None:
        model_names = list(MODEL_REGISTRY.keys())
    if granularities is None:
        granularities = ["daily"]
    if horizons is None:
        horizons = [1, 5, 21]

    # Filtrar LSTM si se solicitó
    if skip_lstm:
        model_names = [m for m in model_names if m not in _SEQUENCE_MODELS]
        logger.info("skip_lstm=True: modelos LSTM excluidos del reentrenamiento.")

    # Calcular total de entrenamientos para el log de progreso
    total = len(tickers) * len(model_names) * len(granularities) * len(horizons)
    logger.info(
        "=== retrain_all INICIO === "
        "%d tickers × %d modelos × %d granularidades × %d horizontes "
        "= %d entrenamientos.",
        len(tickers),
        len(model_names),
        len(granularities),
        len(horizons),
        total,
    )

    results: Dict[str, TrainingResult] = {}
    n_success = 0
    n_error = 0
    current = 0

    for ticker in tickers:
        for model_name in model_names:
            for granularity in granularities:
                for horizon in horizons:
                    current += 1
                    run_key = f"{ticker}_{model_name}_{granularity}_{horizon}d"

                    logger.info(
                        "[%d/%d] Entrenando: %s",
                        current,
                        total,
                        run_key,
                    )

                    # ── Instanciar el modelo ──────────────────────────── #
                    try:
                        model = get_model(model_name)
                    except ValueError as exc:
                        logger.error(
                            "[%d/%d] Modelo '%s' no válido: %s. Omitido.",
                            current,
                            total,
                            model_name,
                            exc,
                        )
                        n_error += 1
                        continue

                    # ── Entrenar y evaluar ────────────────────────────── #
                    # Routing por modelo: feature-sets y mecanismo de NaN
                    _feat_cols = (
                        feature_cols_by_model.get(model_name)
                        if feature_cols_by_model else None
                    )
                    _nan_pass = (
                        nan_passthrough_cols_by_model.get(model_name, [])
                        if nan_passthrough_cols_by_model else []
                    )
                    _imputation = (
                        imputation_mechanism_by_model.get(model_name, "none")
                        if imputation_mechanism_by_model else "none"
                    )
                    try:
                        result = train_and_evaluate(
                            model=model,
                            db_url=db_url,
                            ticker=ticker,
                            granularity=granularity,
                            horizon=horizon,
                            feature_cols=_feat_cols,
                            n_splits=n_splits,
                            model_dir=model_dir,
                            serialize=True,
                            nan_passthrough_cols=_nan_pass,
                            imputation_mechanism=_imputation,
                        )
                        results[run_key] = result
                        n_success += 1

                        # Registrar en model_runs y guardar SHAP
                        run_id = _register_model_run(
                            db_url=db_url,
                            result=result,
                            status="ok",
                        )
                        _save_shap_importance(
                            db_url=db_url,
                            model_run_id=run_id,
                            ticker=ticker,
                            model_name=model_name,
                            task_type=model.task_type,
                            fold_shap_data=result.fold_shap_data,
                        )
                        if result.permutation_importance_data:
                            insert_permutation_importance(
                                db_url=db_url,
                                model_run_id=run_id,
                                ticker=ticker,
                                model_name=model_name,
                                task_type=model.task_type,
                                importances=result.permutation_importance_data,
                                fold_index=max(result.n_folds_completed - 1, 0),
                            )
                        _save_period_metrics(
                            db_url=db_url,
                            model_run_id=run_id,
                            model_name=model_name,
                            ticker=ticker,
                            period_metrics=result.period_metrics,
                        )

                        logger.info(
                            "[%d/%d] ✓ %s — dir_acc=%.4f, "
                            "n_folds=%d, path=%s",
                            current,
                            total,
                            run_key,
                            result.directional_acc,
                            result.n_folds_completed,
                            result.model_path,
                        )

                    except Exception as exc:
                        n_error += 1
                        error_msg = (
                            f"{type(exc).__name__}: {exc}\n"
                            f"{traceback.format_exc()}"
                        )
                        logger.error(
                            "[%d/%d] ✗ %s — Error: %s",
                            current,
                            total,
                            run_key,
                            exc,
                        )

                        # Intentar registrar el error en model_runs
                        # Construir un TrainingResult mínimo para el registro
                        error_result = TrainingResult(
                            model=model,
                            model_path="",
                            ticker=ticker,
                            granularity=granularity,
                            horizon=horizon,
                            task_type=model.task_type,
                            fold_metrics=[],
                            oos_metrics={},
                            feature_cols=[],
                            trained_at=datetime.now(tz=timezone.utc).isoformat(),
                            n_train_samples=0,
                            directional_acc=0.0,
                            n_folds_completed=0,
                            error_msg=str(exc),
                        )
                        _register_model_run(
                            db_url=db_url,
                            result=error_result,
                            status="error",
                            error_msg=str(exc)[:500],  # truncar para la DB
                        )

    # ── Resumen final ─────────────────────────────────────────────────── #
    logger.info(
        "=== retrain_all FIN === "
        "%d/%d entrenamientos exitosos, %d errores.",
        n_success,
        total,
        n_error,
    )

    if n_success > 0:
        # Tabla resumen de directional_accuracy
        summary_rows = [
            f"  {key:50s} dir_acc={r.directional_acc:.4f}"
            for key, r in results.items()
        ]
        logger.info(
            "Resumen de directional_accuracy:\n%s",
            "\n".join(summary_rows),
        )

    return results
