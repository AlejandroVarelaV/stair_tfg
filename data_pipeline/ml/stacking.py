"""
data_pipeline/ml/stacking.py
==============================
Stacking ensemble con protocolo OOF anti-fuga para clasificación binaria.

DISEÑO:
  Combina RandomForestClassifier y XGBoostClassifier como modelos base
  usando un meta-modelo de regresión logística entrenado sobre predicciones
  OOF (Out-Of-Fold). El protocolo OOF garantiza ausencia de data leakage:
  el meta-modelo nunca ve predicciones generadas con datos que también
  estaban en el train de los modelos base.

PROTOCOLO OOF:
  1. TimeSeriesSplit(n_splits=5, gap=horizon) sobre X_train.
  2. Por cada fold k: entrenar RF y XGB en folds 1..k-1, predecir fold k.
  3. Concatenar predicciones → meta-features (n_train, 4 + n_context).
  4. Entrenar LogisticRegression(C=0.01) sobre meta-features y y_train.
  5. Re-entrenar RF y XGB sobre TODO X_train con los params originales.

META-FEATURES:
  [oof_rf, oof_xgb, oof_rf - oof_xgb, (oof_rf + oof_xgb) / 2]
  + columnas de contexto presentes en X_train: vol_zscore, yield_spread_10y3m.

RESULTADO:
  dict con claves:
    rf               : RandomForestClassifier (re-entrenado en X_train completo)
    xgb              : XGBClassifier (re-entrenado en X_train completo)
    meta             : LogisticRegression (entrenado en meta-features OOF)
    meta_feature_cols: list[str] — orden de columnas del meta-modelo
    oof_correlation  : float — correlación de Pearson entre oof_rf y oof_xgb
    meta_coefs       : dict — {'rf': float, 'xgb': float}
                       coeficientes del meta-modelo para oof_rf y oof_xgb
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Columnas de contexto disponibles del feature store
_CONTEXT_COLS: List[str] = ["vol_zscore", "yield_spread_10y3m"]


def _binarize(y: pd.Series) -> pd.Series:
    return (y > 0).astype(int)


def _build_rf(params: Dict[str, Any]):
    from sklearn.ensemble import RandomForestClassifier  # noqa: PLC0415

    return RandomForestClassifier(
        n_estimators=params.get("n_estimators", 200),
        max_depth=params.get("max_depth", 5),
        min_samples_split=params.get("min_samples_split", 20),
        min_samples_leaf=params.get("min_samples_leaf", 10),
        max_features=params.get("max_features", "sqrt"),
        random_state=params.get("random_state", 42),
        class_weight=params.get("class_weight", "balanced"),
        n_jobs=-1,
    )


def _build_xgb(params: Dict[str, Any]):
    from xgboost import XGBClassifier  # noqa: PLC0415

    return XGBClassifier(
        n_estimators=params.get("n_estimators", 300),
        max_depth=params.get("max_depth", 3),
        learning_rate=params.get("learning_rate", 0.05),
        subsample=params.get("subsample", 0.8),
        colsample_bytree=params.get("colsample_bytree", 0.8),
        objective="binary:logistic",
        eval_metric="auc",
        random_state=params.get("random_state", 42),
        verbosity=0,
        use_label_encoder=False,
    )


def _find_optimal_threshold(y_true_oof: np.ndarray, y_proba_oof: np.ndarray) -> float:
    """
    Threshold que maximiza el estadístico J de Youden (tpr - fpr) sobre las
    predicciones OOF. Válido porque esas muestras no se usaron para entrenar
    los modelos base ni el meta-modelo.

    Se aplica clip [0.30, 0.70] para evitar thresholds extremos que surgen
    de artefactos numéricos en los extremos de la curva ROC.
    """
    from sklearn.metrics import roc_curve  # noqa: PLC0415

    fpr, tpr, thresholds = roc_curve(y_true_oof, y_proba_oof)
    j_scores = tpr - fpr
    optimal_idx = int(np.argmax(j_scores))
    threshold = float(thresholds[optimal_idx])
    return float(np.clip(threshold, 0.30, 0.70))


def train_stacking_classifier(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    rf_params: Optional[Dict[str, Any]] = None,
    xgb_params: Optional[Dict[str, Any]] = None,
    horizon: int = 1,
) -> Dict[str, Any]:
    """
    Entrena un stacking ensemble RF+XGB con protocolo OOF anti-leakage.

    Parameters
    ----------
    X_train : pd.DataFrame
        Feature matrix (shift=1 ya aplicado). Shape: (n_samples, n_features).
    y_train : pd.Series
        Target de log-retornos continuos. Se binariza internamente.
    rf_params : dict or None
        Hiperparámetros para RandomForestClassifier.
        None → defaults conservadores.
    xgb_params : dict or None
        Hiperparámetros para XGBClassifier.
        None → defaults conservadores.
    horizon : int, default=1
        Períodos de predicción hacia adelante. Determina el gap del split
        OOF para evitar que los targets de train solapen con el período de
        validación (y[T] = ret[T+1..T+h] requiere gap >= h).

    Returns
    -------
    dict with keys:
        rf               : RandomForestClassifier entrenado en X_train completo.
        xgb              : XGBClassifier entrenado en X_train completo.
        meta             : LogisticRegression entrenado en meta-features OOF.
        meta_feature_cols: list[str] — columnas del meta-modelo en orden.
        oof_correlation  : float — Pearson(oof_rf, oof_xgb). < 0.5 = buena
                           diversidad; > 0.8 = modelos redundantes.
        meta_coefs       : dict — {'rf': float, 'xgb': float}.
    """
    from sklearn.linear_model import LogisticRegression  # noqa: PLC0415
    from sklearn.model_selection import TimeSeriesSplit  # noqa: PLC0415

    if rf_params is None:
        rf_params = {}
    if xgb_params is None:
        xgb_params = {}

    y_bin = _binarize(y_train)
    n = len(X_train)

    # ── 1. OOF split ────────────────────────────────────────────────── #
    # gap=horizon evita solapamiento entre targets de train y período OOF
    tscv = TimeSeriesSplit(n_splits=5, gap=horizon)

    oof_rf = np.full(n, np.nan)
    oof_xgb = np.full(n, np.nan)

    for fold_idx, (tr_idx, val_idx) in enumerate(tscv.split(X_train), start=1):
        X_tr = X_train.iloc[tr_idx]
        y_tr = y_bin.iloc[tr_idx]
        X_val = X_train.iloc[val_idx]

        rf_fold = _build_rf(rf_params)
        xgb_fold = _build_xgb(xgb_params)

        rf_fold.fit(X_tr, y_tr)
        xgb_fold.fit(X_tr, y_tr)

        oof_rf[val_idx] = rf_fold.predict_proba(X_val)[:, 1]
        oof_xgb[val_idx] = xgb_fold.predict_proba(X_val)[:, 1]

        logger.debug(
            "OOF fold %d: train=%d val=%d", fold_idx, len(tr_idx), len(val_idx)
        )

    # ── 2. Meta-features ─────────────────────────────────────────────── #
    valid_mask = ~(np.isnan(oof_rf) | np.isnan(oof_xgb))
    n_valid = valid_mask.sum()

    logger.info(
        "OOF completado: %d/%d muestras válidas (primeras %d omitidas).",
        n_valid,
        n,
        n - n_valid,
    )

    valid_indices = np.where(valid_mask)[0]
    X_context = X_train.iloc[valid_indices]

    meta_dict: Dict[str, np.ndarray] = {
        "oof_rf":   oof_rf[valid_mask],
        "oof_xgb":  oof_xgb[valid_mask],
        "oof_diff": oof_rf[valid_mask] - oof_xgb[valid_mask],
        "oof_avg":  (oof_rf[valid_mask] + oof_xgb[valid_mask]) / 2.0,
    }

    # Añadir columnas de contexto presentes en X_train
    for col in _CONTEXT_COLS:
        if col in X_train.columns:
            meta_dict[col] = X_context[col].values
            logger.debug("Columna de contexto '%s' añadida a meta-features.", col)

    X_meta = pd.DataFrame(meta_dict)
    meta_feature_cols = list(X_meta.columns)
    y_meta = y_bin.values[valid_mask]

    # ── 3. Meta-modelo ───────────────────────────────────────────────── #
    meta_model = LogisticRegression(
        C=0.5,
        max_iter=1000,
        solver="lbfgs",
        random_state=42,
        class_weight="balanced",
    )
    meta_model.fit(X_meta, y_meta)

    # ── 4. Threshold óptimo (Fix B) + métricas de diversidad ─────────── #
    oof_rf_valid = oof_rf[valid_mask]
    oof_xgb_valid = oof_xgb[valid_mask]

    # Usar la probabilidad media OOF del meta-modelo para el threshold
    oof_meta_proba = meta_model.predict_proba(X_meta)[:, 1]
    optimal_threshold = _find_optimal_threshold(y_meta, oof_meta_proba)
    logger.info("Threshold óptimo (Youden J sobre OOF): %.4f", optimal_threshold)

    oof_correlation = float(np.corrcoef(oof_rf_valid, oof_xgb_valid)[0, 1])

    # Coeficientes del meta-modelo para oof_rf y oof_xgb (primeras 2 features)
    coef = meta_model.coef_[0]
    meta_coefs: Dict[str, float] = {
        "rf":  float(coef[0]),   # coeficiente de oof_rf
        "xgb": float(coef[1]),   # coeficiente de oof_xgb
    }

    logger.info(
        "Meta-modelo entrenado: oof_correlation=%.4f, "
        "coef_rf=%.4f, coef_xgb=%.4f",
        oof_correlation,
        meta_coefs["rf"],
        meta_coefs["xgb"],
    )

    if oof_correlation > 0.8:
        logger.warning(
            "oof_rf_xgb_correlation=%.4f > 0.8 — los modelos base son muy similares. "
            "El ensemble aporta poca diversidad. "
            "Considera ajustar hiperparámetros o añadir un tercer modelo base.",
            oof_correlation,
        )
    elif oof_correlation < 0.5:
        logger.info(
            "oof_rf_xgb_correlation=%.4f < 0.5 — buena diversidad entre modelos base.",
            oof_correlation,
        )

    # ── 5. Re-entrenar base models en X_train completo ──────────────── #
    rf_final = _build_rf(rf_params)
    xgb_final = _build_xgb(xgb_params)

    rf_final.fit(X_train, y_bin)
    xgb_final.fit(X_train, y_bin)

    logger.info(
        "Modelos base re-entrenados en X_train completo (%d muestras).", n
    )

    return {
        "rf":                rf_final,
        "xgb":               xgb_final,
        "meta":              meta_model,
        "meta_feature_cols": meta_feature_cols,
        "oof_correlation":   oof_correlation,
        "meta_coefs":        meta_coefs,
        "optimal_threshold": optimal_threshold,
    }
