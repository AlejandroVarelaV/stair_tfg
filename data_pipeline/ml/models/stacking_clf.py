"""
data_pipeline/ml/models/stacking_clf.py
=========================================
Stacking Ensemble Classifier (RF + XGBoost → LogisticRegression meta-modelo).

Envuelve train_stacking_classifier() en la interfaz BaseForecaster para
integrarse con training.py, serialization.py y la API sin modificar ningún
otro fichero del pipeline.

DIFERENCIA CON random_forest_clf / xgboost_clf:
  - fit() entrena DOS modelos base (RF y XGB) con protocolo OOF anti-leakage
    y luego un meta-modelo de regresión logística.
  - predict_proba() combina las probabilidades de los dos modelos base
    a través del meta-modelo para generar la predicción final.
  - _stacking_metadata expone métricas de diversidad (oof_correlation)
    y coeficientes del meta-modelo para su registro en model_runs.

TARGET ESPERADO EN fit():
  y puede ser log-retornos continuos (se binariza internamente) o ya binario
  {0, 1}. training.py pasa y_train sin binarizar — stacking.py lo binariza.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from data_pipeline.ml.models.base import BaseForecaster

logger = logging.getLogger(__name__)


class StackingClassifierModel(BaseForecaster):
    """
    Stacking ensemble RF+XGB con meta-modelo logístico.

    Parámetros
    ----------
    rf_n_estimators : int, default=200
    rf_max_depth : int or None, default=5
    rf_min_samples_split : int, default=20
    rf_min_samples_leaf : int, default=10
    rf_max_features : str or float, default="sqrt"
    xgb_n_estimators : int, default=300
    xgb_max_depth : int, default=3
    xgb_learning_rate : float, default=0.05
    xgb_subsample : float, default=0.8
    xgb_colsample_bytree : float, default=0.8
    random_state : int, default=42
    """

    model_name: str = "stacking_clf"
    task_type: str = "classification"
    requires_sequences: bool = False

    def __init__(
        self,
        rf_n_estimators: int = 200,
        rf_max_depth: Optional[int] = 5,
        rf_min_samples_split: int = 20,
        rf_min_samples_leaf: int = 10,
        rf_max_features: Any = "sqrt",
        xgb_n_estimators: int = 300,
        xgb_max_depth: int = 3,
        xgb_learning_rate: float = 0.05,
        xgb_subsample: float = 0.8,
        xgb_colsample_bytree: float = 0.8,
        random_state: int = 42,
        horizon: int = 1,
    ) -> None:
        self.rf_n_estimators = rf_n_estimators
        self.rf_max_depth = rf_max_depth
        self.rf_min_samples_split = rf_min_samples_split
        self.rf_min_samples_leaf = rf_min_samples_leaf
        self.rf_max_features = rf_max_features
        self.xgb_n_estimators = xgb_n_estimators
        self.xgb_max_depth = xgb_max_depth
        self.xgb_learning_rate = xgb_learning_rate
        self.xgb_subsample = xgb_subsample
        self.xgb_colsample_bytree = xgb_colsample_bytree
        self.random_state = random_state
        self.horizon = horizon

        self._rf = None
        self._xgb = None
        self._meta = None
        self._meta_feature_cols: Optional[list] = None
        self._stacking_metadata: Optional[Dict[str, float]] = None
        self._optimal_threshold: float = 0.5
        self._is_fitted: bool = False

    # ------------------------------------------------------------------ #
    # Interfaz BaseForecaster                                             #
    # ------------------------------------------------------------------ #

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Entrena el stacking ensemble con protocolo OOF anti-leakage.

        Internamente llama a train_stacking_classifier() con los parámetros
        actuales del modelo. Tras el entrenamiento, _stacking_metadata
        queda disponible con oof_correlation y meta_coefs para que
        training.py los registre en model_runs.

        Parameters
        ----------
        X : pd.DataFrame
            Features con shift(1) aplicado. Shape: (n_samples, n_features).
        y : pd.Series
            Log-retornos continuos o {0, 1}. Se binariza internamente.
        """
        from data_pipeline.ml.stacking import train_stacking_classifier  # noqa: PLC0415

        rf_params = {
            "n_estimators":      self.rf_n_estimators,
            "max_depth":         self.rf_max_depth,
            "min_samples_split": self.rf_min_samples_split,
            "min_samples_leaf":  self.rf_min_samples_leaf,
            "max_features":      self.rf_max_features,
            "random_state":      self.random_state,
        }
        xgb_params = {
            "n_estimators":    self.xgb_n_estimators,
            "max_depth":       self.xgb_max_depth,
            "learning_rate":   self.xgb_learning_rate,
            "subsample":       self.xgb_subsample,
            "colsample_bytree": self.xgb_colsample_bytree,
            "random_state":    self.random_state,
        }

        result = train_stacking_classifier(
            X_train=X,
            y_train=y,
            rf_params=rf_params,
            xgb_params=xgb_params,
            horizon=self.horizon,
        )

        self._rf = result["rf"]
        self._xgb = result["xgb"]
        self._meta = result["meta"]
        self._meta_feature_cols = result["meta_feature_cols"]
        self._optimal_threshold = result["optimal_threshold"]
        self._stacking_metadata = {
            "oof_rf_xgb_correlation": result["oof_correlation"],
            "meta_coef_rf":           result["meta_coefs"]["rf"],
            "meta_coef_xgb":          result["meta_coefs"]["xgb"],
            "optimal_threshold":      result["optimal_threshold"],
        }
        self._is_fitted = True

        logger.info(
            "StackingClassifierModel entrenado: n_train=%d, "
            "oof_correlation=%.4f, meta_coef_rf=%.4f, meta_coef_xgb=%.4f",
            len(X),
            result["oof_correlation"],
            result["meta_coefs"]["rf"],
            result["meta_coefs"]["xgb"],
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Devuelve etiquetas de clase predichas {0, 1} vía el meta-modelo.

        Returns
        -------
        np.ndarray of int, shape (n_samples,).
        """
        self._check_is_fitted()
        proba = self.predict_proba(X)
        return (proba[:, 1] >= self._optimal_threshold).astype(int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Devuelve probabilidades de clase vía el meta-modelo de stacking.

        Construye los meta-features [oof_rf, oof_xgb, oof_diff, oof_avg,
        columnas_contexto] usando las predicciones de los modelos base
        sobre X, luego aplica el meta-modelo.

        Returns
        -------
        np.ndarray, shape (n_samples, 2). Columna 1: P(subida).
        """
        self._check_is_fitted()

        rf_prob = self._rf.predict_proba(X)[:, 1]
        xgb_prob = self._xgb.predict_proba(X)[:, 1]

        meta_dict: Dict[str, np.ndarray] = {
            "oof_rf":   rf_prob,
            "oof_xgb":  xgb_prob,
            "oof_diff": rf_prob - xgb_prob,
            "oof_avg":  (rf_prob + xgb_prob) / 2.0,
        }

        # Añadir columnas de contexto si el meta-modelo las usó en entrenamiento
        from data_pipeline.ml.stacking import _CONTEXT_COLS  # noqa: PLC0415

        for col in _CONTEXT_COLS:
            if col in self._meta_feature_cols and col in X.columns:
                meta_dict[col] = X[col].values

        X_meta = pd.DataFrame(meta_dict)[self._meta_feature_cols]
        proba_up = np.clip(self._meta.predict_proba(X_meta)[:, 1], 0.0, 1.0)
        return np.column_stack([1.0 - proba_up, proba_up])

    def get_params(self) -> Dict[str, Any]:
        return {
            "rf_n_estimators":      self.rf_n_estimators,
            "rf_max_depth":         self.rf_max_depth,
            "rf_min_samples_split": self.rf_min_samples_split,
            "rf_min_samples_leaf":  self.rf_min_samples_leaf,
            "rf_max_features":      self.rf_max_features,
            "xgb_n_estimators":     self.xgb_n_estimators,
            "xgb_max_depth":        self.xgb_max_depth,
            "xgb_learning_rate":    self.xgb_learning_rate,
            "xgb_subsample":        self.xgb_subsample,
            "xgb_colsample_bytree": self.xgb_colsample_bytree,
            "random_state":         self.random_state,
            "horizon":              self.horizon,
        }

    def set_params(self, **params: Any) -> None:
        valid = {
            "rf_n_estimators", "rf_max_depth", "rf_min_samples_split",
            "rf_min_samples_leaf", "rf_max_features",
            "xgb_n_estimators", "xgb_max_depth", "xgb_learning_rate",
            "xgb_subsample", "xgb_colsample_bytree", "random_state",
            "horizon",
        }
        unknown = set(params) - valid
        if unknown:
            logger.warning(
                "StackingClassifierModel.set_params(): parámetros desconocidos: %s",
                unknown,
            )

        int_params = {
            "rf_n_estimators": 1, "rf_min_samples_split": 2,
            "rf_min_samples_leaf": 1, "xgb_n_estimators": 1,
            "xgb_max_depth": 1,
        }
        for p, min_val in int_params.items():
            if p in params:
                v = int(params[p])
                if v < min_val:
                    raise ValueError(f"{p}={v} debe ser >= {min_val}.")
                setattr(self, p, v)

        if "rf_max_depth" in params:
            v = params["rf_max_depth"]
            if v is not None:
                v = int(v)
                if v < 1:
                    raise ValueError(f"rf_max_depth={v} debe ser >= 1 o None.")
            self.rf_max_depth = v

        for p in ("xgb_learning_rate", "xgb_subsample", "xgb_colsample_bytree"):
            if p in params:
                v = float(params[p])
                if v <= 0 or v > 1:
                    raise ValueError(f"{p}={v} debe estar en (0, 1].")
                setattr(self, p, v)

        for p in ("rf_max_features", "random_state"):
            if p in params:
                setattr(self, p, params[p])

        if "horizon" in params:
            v = int(params["horizon"])
            if v < 1:
                raise ValueError(f"horizon={v} debe ser >= 1.")
            self.horizon = v

        # Invalidar modelo tras cambiar parámetros
        self._rf = None
        self._xgb = None
        self._meta = None
        self._meta_feature_cols = None
        self._stacking_metadata = None
        self._is_fitted = False

    def feature_importance(self) -> Optional[Dict[str, float]]:
        if not self._is_fitted or self._rf is None:
            return None
        # Devuelve importancias del RF base como proxy del ensemble
        feature_names = self._rf.feature_names_in_
        return dict(zip(feature_names, self._rf.feature_importances_.tolist()))

    # ------------------------------------------------------------------ #
    # Helpers privados                                                    #
    # ------------------------------------------------------------------ #

    def _check_is_fitted(self) -> None:
        if not self._is_fitted or self._meta is None:
            raise RuntimeError(
                "StackingClassifierModel: debes llamar a fit() antes de predict()."
            )
