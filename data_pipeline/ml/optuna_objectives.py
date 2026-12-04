"""
data_pipeline/ml/optuna_objectives.py
========================================
Funciones objetivo Optuna para modelos arbóreos (XGBoost y RandomForest).

ALCANCE (solo modelos arbóreos):
  - objective_xgboost_regressor
  - objective_xgboost_classifier
  - objective_random_forest_regressor
  - objective_random_forest_classifier

LSTM/GRU y modelos lineales quedan fuera de Optuna (temporización/costo):
  - LSTM/GRU: requieren GPU para hacer viable Optuna en tiempo razonable.
  - Ridge/Lasso: el espacio de búsqueda es un solo parámetro (alpha en
    logspace); se explora internamente en el retraining script via un
    mini-grid de 10 valores, no requiere Optuna.

ANTI-LEAKAGE:
  Todos los objectives usan TimeSeriesSplit con gap=horizon_days.
  El gap es igual al horizonte para que ningún retorno del período de
  validación contribuya a un target de entrenamiento (ml_contract.py
  enforces the same invariant).

TIMEOUT POR TRIAL:
  Cada trial tiene un callback de timeout de 5 minutos. Si se supera,
  Optuna marca el trial como PRUNED. Los objectives no implementan el
  timeout directamente — es responsabilidad del llamador pasarlo como
  `timeout` en study.optimize().

MÉTRICAS:
  Regresión:     Sharpe ratio anualizado (via metrics_sharpe.sharpe_from_predictions).
  Clasificación: Sharpe construido sobre la señal > 0.5 de predict_proba.
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from data_pipeline.ml.metrics_sharpe import sharpe_from_predictions

logger = logging.getLogger(__name__)

# Número de folds para el CV interno de Optuna.
# 3 es un buen balance: menos tiempo por trial, suficiente señal estadística.
_CV_N_SPLITS: int = 3

# Mínimo de muestras de entrenamiento por fold para que el modelo sea viable.
_MIN_FOLD_TRAIN: int = 30

# Mínimo de muestras de validación por fold para que el Sharpe sea útil.
_MIN_FOLD_VAL: int = 30


# =========================================================================== #
# Helpers internos                                                              #
# =========================================================================== #


def _build_tscv(horizon_days: int) -> TimeSeriesSplit:
    """TimeSeriesSplit con gap=horizon_days."""
    return TimeSeriesSplit(n_splits=_CV_N_SPLITS, gap=horizon_days)


def _safe_sharpe(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    horizon_days: int,
    annualization_factor: float = 252.0,
) -> float:
    """Sharpe con guardia: devuelve -1.0 si el cálculo falla o da NaN."""
    try:
        s = sharpe_from_predictions(y_true, y_pred, horizon_days, annualization_factor=annualization_factor)
        return float(s) if np.isfinite(s) else -1.0
    except Exception:
        return -1.0


def _return_moments(returns: np.ndarray) -> tuple:
    """
    Asimetría y curtosis (raw, no excess) de una serie de retornos de estrategia.

    Mismos estadísticos que usa data_pipeline/ml/hpo.py para alimentar
    deflated_sharpe_ratio() — factorizados aquí para no duplicarlos 4 veces.
    """
    std = returns.std(ddof=1)
    if std <= 1e-10:
        return 0.0, 3.0
    skew = float(np.nan_to_num(np.mean((returns - returns.mean()) ** 3) / std ** 3))
    kurt = float(np.mean((returns - returns.mean()) ** 4) / std ** 4)
    return skew, kurt


def _record_dsr_attrs(trial: Any, all_returns: List[np.ndarray]) -> None:
    """
    Guarda returns_skew/returns_kurt/n_val_observations como user_attrs del
    trial — insumos que data_pipeline/ml/run_optuna_study.py necesita al
    cierre del estudio para calcular el Deflated Sharpe Ratio (OPT-04, misma
    fórmula que data_pipeline/ml/metrics_sharpe.deflated_sharpe_ratio).
    """
    if not all_returns:
        return
    concat = np.concatenate(all_returns)
    skew, kurt = _return_moments(concat)
    trial.set_user_attr("returns_skew", skew)
    trial.set_user_attr("returns_kurt", kurt)
    trial.set_user_attr("n_val_observations", int(len(concat)))


# =========================================================================== #
# Espacios de parámetros                                                        #
# =========================================================================== #


def _suggest_xgb_params(trial: Any) -> dict:
    """Espacio de búsqueda XGBoost — incluye reg_alpha, reg_lambda, gamma (P1)."""
    return {
        "n_estimators":     trial.suggest_int("n_estimators", 100, 1000),
        "max_depth":        trial.suggest_int("max_depth", 3, 10),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }


def _suggest_rf_params(trial: Any) -> dict:
    """Espacio de búsqueda Random Forest."""
    return {
        "n_estimators":      trial.suggest_int("n_estimators", 50, 500),
        "max_depth":         trial.suggest_int("max_depth", 3, 20),
        "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 1, 30),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 30),
        "max_features":      trial.suggest_float("max_features", 0.1, 1.0),
    }


# =========================================================================== #
# Objective — XGBoost Regressor                                                 #
# =========================================================================== #


def objective_xgboost_regressor(
    trial: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    horizon_days: int,
    annualization_factor: float = 252.0,
) -> float:
    """
    Función objetivo Optuna para XGBoostForecast (regresión).

    Ejecuta walk-forward CV con gap=horizon_days y devuelve el Sharpe
    medio OOS de los folds completados.

    Returns
    -------
    float
        Sharpe medio OOS. -1.0 si todos los folds fallan.
    """
    from data_pipeline.ml.models.xgboost_model import XGBoostForecast  # noqa: PLC0415

    params = _suggest_xgb_params(trial)
    tscv = _build_tscv(horizon_days)
    sharpes: List[float] = []
    all_returns: List[np.ndarray] = []

    for fold_tr_idx, fold_val_idx in tscv.split(X_train):
        X_tr  = X_train.iloc[fold_tr_idx]
        X_val = X_train.iloc[fold_val_idx]
        y_tr  = y_train.iloc[fold_tr_idx]
        y_val = y_train.iloc[fold_val_idx]

        if len(X_tr) < _MIN_FOLD_TRAIN or len(X_val) < _MIN_FOLD_VAL:
            continue

        try:
            model = XGBoostForecast(**params)
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_val)
            sharpes.append(_safe_sharpe(y_val.values, y_pred, horizon_days, annualization_factor))
            position = np.clip(y_pred, -1.0, 1.0)
            all_returns.append(position * y_val.values)
        except Exception as exc:
            logger.debug("Trial %d XGB-reg fold error: %s", trial.number, exc)
            continue

    if not sharpes:
        return -1.0

    result = float(np.mean(sharpes))
    _record_dsr_attrs(trial, all_returns)
    logger.debug(
        "Trial %d XGB-reg h=%d: sharpes=%s mean=%.4f",
        trial.number, horizon_days,
        [f"{s:.4f}" for s in sharpes], result,
    )
    return result


# =========================================================================== #
# Objective — XGBoost Classifier                                                #
# =========================================================================== #


def objective_xgboost_classifier(
    trial: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    horizon_days: int,
    annualization_factor: float = 252.0,
) -> float:
    """
    Función objetivo Optuna para XGBoostClassifierModel (clasificación binaria).

    y_train debe ser {0, 1} (binarizado: 1 = retorno positivo).
    Usa predict_proba()[:,1] > 0.5 como señal para el cálculo del Sharpe.

    Returns
    -------
    float
        Sharpe medio OOS. -1.0 si todos los folds fallan.
    """
    from data_pipeline.ml.models.xgboost_clf import XGBoostClassifierModel  # noqa: PLC0415

    params = _suggest_xgb_params(trial)
    tscv = _build_tscv(horizon_days)
    sharpes: List[float] = []
    all_returns: List[np.ndarray] = []

    # Para clasificación binarizamos aquí (>0 → 1) si y_train es continuo
    y_bin = (y_train > 0).astype(int) if y_train.dtype != int else y_train

    for fold_tr_idx, fold_val_idx in tscv.split(X_train):
        X_tr   = X_train.iloc[fold_tr_idx]
        X_val  = X_train.iloc[fold_val_idx]
        y_tr   = y_bin.iloc[fold_tr_idx]
        y_val  = y_train.iloc[fold_val_idx]  # retornos reales (no binarizados)

        if len(X_tr) < _MIN_FOLD_TRAIN or len(X_val) < _MIN_FOLD_VAL:
            continue

        if len(np.unique(y_tr)) < 2:
            continue

        try:
            # XGBoostClassifierModel espera y binarizado; los retornos reales
            # se usan para calcular el Sharpe (la estrategia sigue las señales
            # del clasificador pero realiza los retornos continuos del activo)
            model = XGBoostClassifierModel(**params)
            model.fit(X_tr, y_tr)
            proba = model.predict_proba(X_val)[:, 1]
            # Señal binaria: long si proba > 0.5
            signal = (proba > 0.5).astype(float)
            sharpes.append(_safe_sharpe(y_val.values, signal, horizon_days, annualization_factor))
            all_returns.append(signal * y_val.values)
        except Exception as exc:
            logger.debug("Trial %d XGB-clf fold error: %s", trial.number, exc)
            continue

    if not sharpes:
        return -1.0

    result = float(np.mean(sharpes))
    _record_dsr_attrs(trial, all_returns)
    return result


# =========================================================================== #
# Objective — Random Forest Regressor                                           #
# =========================================================================== #


def objective_random_forest_regressor(
    trial: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    horizon_days: int,
    annualization_factor: float = 252.0,
) -> float:
    """
    Función objetivo Optuna para RandomForestForecast (regresión).

    Returns
    -------
    float
        Sharpe medio OOS. -1.0 si todos los folds fallan.
    """
    from data_pipeline.ml.models.random_forest import RandomForestForecast  # noqa: PLC0415

    params = _suggest_rf_params(trial)
    tscv = _build_tscv(horizon_days)
    sharpes: List[float] = []
    all_returns: List[np.ndarray] = []

    for fold_tr_idx, fold_val_idx in tscv.split(X_train):
        X_tr  = X_train.iloc[fold_tr_idx]
        X_val = X_train.iloc[fold_val_idx]
        y_tr  = y_train.iloc[fold_tr_idx]
        y_val = y_train.iloc[fold_val_idx]

        if len(X_tr) < _MIN_FOLD_TRAIN or len(X_val) < _MIN_FOLD_VAL:
            continue

        try:
            model = RandomForestForecast(**params)
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_val)
            sharpes.append(_safe_sharpe(y_val.values, y_pred, horizon_days, annualization_factor))
            position = np.clip(y_pred, -1.0, 1.0)
            all_returns.append(position * y_val.values)
        except Exception as exc:
            logger.debug("Trial %d RF-reg fold error: %s", trial.number, exc)
            continue

    if not sharpes:
        return -1.0

    result = float(np.mean(sharpes))
    _record_dsr_attrs(trial, all_returns)
    return result


# =========================================================================== #
# Objective — Random Forest Classifier                                          #
# =========================================================================== #


def objective_random_forest_classifier(
    trial: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    horizon_days: int,
    annualization_factor: float = 252.0,
) -> float:
    """
    Función objetivo Optuna para RandomForestClassifierModel (clasificación binaria).

    Returns
    -------
    float
        Sharpe medio OOS. -1.0 si todos los folds fallan.
    """
    from data_pipeline.ml.models.random_forest_clf import RandomForestClassifierModel  # noqa: PLC0415

    params = _suggest_rf_params(trial)
    tscv = _build_tscv(horizon_days)
    sharpes: List[float] = []
    all_returns: List[np.ndarray] = []

    y_bin = (y_train > 0).astype(int) if y_train.dtype != int else y_train

    for fold_tr_idx, fold_val_idx in tscv.split(X_train):
        X_tr   = X_train.iloc[fold_tr_idx]
        X_val  = X_train.iloc[fold_val_idx]
        y_tr   = y_bin.iloc[fold_tr_idx]
        y_val  = y_train.iloc[fold_val_idx]

        if len(X_tr) < _MIN_FOLD_TRAIN or len(X_val) < _MIN_FOLD_VAL:
            continue

        if len(np.unique(y_tr)) < 2:
            continue

        try:
            model = RandomForestClassifierModel(**params)
            model.fit(X_tr, y_tr)
            proba = model.predict_proba(X_val)[:, 1]
            signal = (proba > 0.5).astype(float)
            sharpes.append(_safe_sharpe(y_val.values, signal, horizon_days, annualization_factor))
            all_returns.append(signal * y_val.values)
        except Exception as exc:
            logger.debug("Trial %d RF-clf fold error: %s", trial.number, exc)
            continue

    if not sharpes:
        return -1.0

    result = float(np.mean(sharpes))
    _record_dsr_attrs(trial, all_returns)
    return result


# =========================================================================== #
# Dispatcher                                                                    #
# =========================================================================== #

# Mapeo model_name → función objective
OBJECTIVE_REGISTRY: dict = {
    "xgboost":           objective_xgboost_regressor,
    "xgboost_clf":       objective_xgboost_classifier,
    "random_forest":     objective_random_forest_regressor,
    "random_forest_clf": objective_random_forest_classifier,
}


def get_objective(model_name: str):
    """
    Devuelve la función objective para el modelo dado.

    Raises
    ------
    ValueError
        Si el modelo no es optimizable via Optuna en este PR.
    """
    if model_name not in OBJECTIVE_REGISTRY:
        raise ValueError(
            f"Modelo '{model_name}' no es optimizable via Optuna. "
            f"Modelos soportados: {sorted(OBJECTIVE_REGISTRY.keys())}. "
            "LSTM/GRU requieren GPU. Ridge/Lasso usan mini-grid interno."
        )
    return OBJECTIVE_REGISTRY[model_name]
