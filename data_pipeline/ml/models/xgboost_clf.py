"""
data_pipeline/ml/models/xgboost_clf.py
========================================
XGBoost Classifier dedicado para predicción binaria de dirección de mercado.

Diferencias respecto a XGBoostForecast con task_type="classification":
  1. objective="binary:logistic" y eval_metric="auc" (no logloss).
  2. scale_pos_weight = n_negativos / n_positivos, calculado en fit()
     sobre el conjunto de entrenamiento actual.  Compensa el desbalance
     natural del S&P500 (~33% bajadas / ~67% subidas).
  3. Early stopping sobre AUC: reserva internamente el 15% final
     (temporal) del train como validation set para early stopping.
     Evita usar n_estimators excesivos que sobreajusten en el walk-forward.

TARGET ESPERADO EN fit():
  y debe ser {0, 1} (binarizado por _fit_model_for_task en training.py
  o cargado como target_direction desde la BD).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from data_pipeline.ml.models.base import BaseForecaster

logger = logging.getLogger(__name__)

# Fracción del train que se reserva para early stopping (temporal split)
_EARLY_STOP_VAL_FRAC: float = 0.15
# Rondas sin mejora en AUC antes de detener el boosting
_EARLY_STOP_ROUNDS: int = 10


class XGBoostClassifierModel(BaseForecaster):
    """
    XGBoost Classifier con scale_pos_weight y early stopping sobre AUC.

    Parámetros
    ----------
    n_estimators : int, default=300
        Número máximo de rondas de boosting.  Early stopping puede
        reducir este número al mejor checkpoint según AUC en validación.
    max_depth : int, default=3
        Profundidad máxima de cada árbol. 3 es conservador para finanzas.
    learning_rate : float, default=0.05
        Shrinkage. Valor bajo con n_estimators alto → mejor generalización.
    subsample : float, default=0.8
        Fracción de muestras por árbol.
    colsample_bytree : float, default=0.8
        Fracción de features por árbol.
    reg_alpha : float, default=0.0
        Regularización L1 (Lasso) sobre los pesos de las hojas.
        Valores > 0 inducen esparsidad en los splits. Optimizable via Optuna.
    reg_lambda : float, default=1.0
        Regularización L2 (Ridge) sobre los pesos de las hojas.
    gamma : float, default=0.0
        Reducción mínima de la función de pérdida para crear un split.
    random_state : int, default=42
        Semilla para reproducibilidad.
    early_stopping_rounds : int, default=10
        Rondas consecutivas sin mejora de AUC en validación para parar.
    importance_type : str, default="gain"
        Métrica de importancia de feature para feature_importance().
    """

    model_name: str = "xgboost_clf"
    task_type: str = "classification"
    requires_sequences: bool = False

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 3,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.0,
        reg_lambda: float = 1.0,
        gamma: float = 0.0,
        random_state: int = 42,
        early_stopping_rounds: int = _EARLY_STOP_ROUNDS,
        importance_type: str = "gain",
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.random_state = random_state
        self.early_stopping_rounds = early_stopping_rounds
        self.importance_type = importance_type

        self._model: Optional[XGBClassifier] = None
        self._feature_names: Optional[list] = None
        self._is_fitted: bool = False
        self._scale_pos_weight: float = 1.0
        self._best_iteration: Optional[int] = None
        self._calibrated_model = None  # CalibratedClassifierCV after calibrate()

    # ------------------------------------------------------------------ #
    # Interfaz BaseForecaster                                             #
    # ------------------------------------------------------------------ #

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Entrena XGBoostClassifierModel con scale_pos_weight y early stopping.

        Parameters
        ----------
        X : pd.DataFrame
            Features con shift(1) aplicado. Shape: (n_samples, n_features).
        y : pd.Series
            Target binario {0, 1}. Ya binarizado por training.py.
        """
        y_int = y.astype(int)
        self._feature_names = list(X.columns)

        # ── scale_pos_weight = n_negativos / n_positivos ──────────────── #
        n_neg = int((y_int == 0).sum())
        n_pos = int((y_int == 1).sum())
        self._scale_pos_weight = n_neg / max(n_pos, 1)

        # ── Temporal train/val split para early stopping ──────────────── #
        n_total = len(X)
        n_val = max(1, int(n_total * _EARLY_STOP_VAL_FRAC))
        n_tr  = n_total - n_val

        if n_tr < 10:
            # Dataset muy pequeño: desactivar early stopping
            X_tr, y_tr = X, y_int
            eval_set = None
            es_rounds = None
        else:
            X_tr   = X.iloc[:n_tr]
            y_tr   = y_int.iloc[:n_tr]
            X_val  = X.iloc[n_tr:]
            y_val  = y_int.iloc[n_tr:]
            eval_set = [(X_val, y_val)]
            es_rounds = self.early_stopping_rounds

        self._model = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            gamma=self.gamma,
            random_state=self.random_state,
            objective="binary:logistic",
            eval_metric="auc",
            scale_pos_weight=self._scale_pos_weight,
            early_stopping_rounds=es_rounds,
            verbosity=0,
            n_jobs=-1,
            tree_method="hist",
        )
        self._model.fit(
            X_tr, y_tr,
            eval_set=eval_set,
            verbose=False,
        )
        self._best_iteration = getattr(self._model, "best_iteration", None)
        self._is_fitted = True

        logger.info(
            "XGBoostClassifierModel entrenado: n_estimators=%d, best_iter=%s, "
            "scale_pos_weight=%.3f (n_neg=%d, n_pos=%d), n_train=%d",
            self.n_estimators,
            self._best_iteration,
            self._scale_pos_weight,
            n_neg,
            n_pos,
            n_total,
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Devuelve etiquetas de clase predichas {0, 1}.

        Returns
        -------
        np.ndarray of int, shape (n_samples,).
        """
        self._check_is_fitted()
        return self._model.predict(X)

    def calibrate(self, X_calib: pd.DataFrame, y_calib: pd.Series) -> tuple:
        """
        Ajusta un calibrador isotónico post-hoc sobre el conjunto de calibración.

        Después de llamar a este método, predict_proba() devuelve probabilidades
        calibradas en lugar de las producidas directamente por XGBoost.

        Usa IsotonicRegression directamente (sin CalibratedClassifierCV) para
        máxima compatibilidad con todas las versiones de sklearn.

        Returns
        -------
        (brier_raw, brier_calibrated) : tuple[float, float]
            Brier scores en el holdout de calibración antes y después.
        """
        from sklearn.isotonic import IsotonicRegression
        from sklearn.metrics import brier_score_loss

        self._check_is_fitted()
        y_int = y_calib.astype(int)

        y_prob_raw = self._model.predict_proba(X_calib)[:, 1]
        brier_raw = float(brier_score_loss(y_int, y_prob_raw))

        # Isotonic regression: mapea probabilidades crudas → calibradas
        self._calibrated_model = IsotonicRegression(out_of_bounds="clip").fit(
            y_prob_raw, y_int
        )

        y_prob_cal = self._calibrated_model.predict(y_prob_raw)
        brier_cal = float(brier_score_loss(y_int, y_prob_cal))

        logger.info(
            "XGBoostClassifierModel calibrado: brier_raw=%.6f → brier_cal=%.6f",
            brier_raw,
            brier_cal,
        )
        return brier_raw, brier_cal

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Devuelve probabilidades de clase.

        Si calibrate() fue llamado, pasa las probabilidades crudas de XGBoost
        por el calibrador isotónico antes de devolver.

        Returns
        -------
        np.ndarray, shape (n_samples, 2).
            Columna 0: P(bajada). Columna 1: P(subida).
        """
        self._check_is_fitted()
        raw = self._model.predict_proba(X)
        if self._calibrated_model is not None:
            prob_up = np.clip(self._calibrated_model.predict(raw[:, 1]), 0.0, 1.0)
            return np.column_stack([1.0 - prob_up, prob_up])
        return raw

    def get_params(self) -> Dict[str, Any]:
        return {
            "n_estimators":          self.n_estimators,
            "max_depth":             self.max_depth,
            "learning_rate":         self.learning_rate,
            "subsample":             self.subsample,
            "colsample_bytree":      self.colsample_bytree,
            "reg_alpha":             self.reg_alpha,
            "reg_lambda":            self.reg_lambda,
            "gamma":                 self.gamma,
            "random_state":          self.random_state,
            "early_stopping_rounds": self.early_stopping_rounds,
            "importance_type":       self.importance_type,
        }

    def set_params(self, **params: Any) -> None:
        valid = {
            "n_estimators", "max_depth", "learning_rate", "subsample",
            "colsample_bytree", "reg_alpha", "reg_lambda", "gamma",
            "random_state", "early_stopping_rounds", "importance_type",
        }
        unknown = set(params) - valid
        if unknown:
            logger.warning(
                "XGBoostClassifierModel.set_params(): parámetros desconocidos: %s",
                unknown,
            )
        if "n_estimators" in params:
            v = int(params["n_estimators"])
            if v < 1:
                raise ValueError(f"n_estimators={v} debe ser >= 1.")
            self.n_estimators = v
        if "max_depth" in params:
            v = int(params["max_depth"])
            if v < 1:
                raise ValueError(f"max_depth={v} debe ser >= 1.")
            self.max_depth = v
        if "learning_rate" in params:
            v = float(params["learning_rate"])
            if not (0.0 < v <= 1.0):
                raise ValueError(f"learning_rate={v} debe estar en (0.0, 1.0].")
            self.learning_rate = v
        if "subsample" in params:
            v = float(params["subsample"])
            if not (0.0 < v <= 1.0):
                raise ValueError(f"subsample={v} debe estar en (0.0, 1.0].")
            self.subsample = v
        if "colsample_bytree" in params:
            v = float(params["colsample_bytree"])
            if not (0.0 < v <= 1.0):
                raise ValueError(f"colsample_bytree={v} debe estar en (0.0, 1.0].")
            self.colsample_bytree = v
        if "reg_alpha" in params:
            v = float(params["reg_alpha"])
            if v < 0.0:
                raise ValueError(f"reg_alpha={v} debe ser >= 0.0.")
            self.reg_alpha = v
        if "reg_lambda" in params:
            v = float(params["reg_lambda"])
            if v < 0.0:
                raise ValueError(f"reg_lambda={v} debe ser >= 0.0.")
            self.reg_lambda = v
        if "gamma" in params:
            v = float(params["gamma"])
            if v < 0.0:
                raise ValueError(f"gamma={v} debe ser >= 0.0.")
            self.gamma = v
        if "random_state" in params:
            self.random_state = int(params["random_state"])
        if "early_stopping_rounds" in params:
            v = int(params["early_stopping_rounds"])
            if v < 1:
                raise ValueError(f"early_stopping_rounds={v} debe ser >= 1.")
            self.early_stopping_rounds = v
        if "importance_type" in params:
            v = str(params["importance_type"])
            if v not in ("weight", "gain", "cover"):
                raise ValueError(f"importance_type='{v}' inválido.")
            self.importance_type = v
        self._calibrated_model = None
        self._model = None
        self._is_fitted = False

    def feature_importance(self) -> Optional[Dict[str, float]]:
        if not self._is_fitted or self._model is None:
            return None
        raw = self._model.get_booster().get_score(importance_type=self.importance_type)
        if not raw:
            return {}
        all_features = self._feature_names or []
        full: Dict[str, float] = {f: 0.0 for f in all_features}
        full.update(raw)
        total = sum(full.values())
        if total == 0:
            return full
        return {k: v / total for k, v in full.items()}

    # ------------------------------------------------------------------ #
    # Helpers privados                                                    #
    # ------------------------------------------------------------------ #

    def _check_is_fitted(self) -> None:
        if not self._is_fitted or self._model is None:
            raise RuntimeError(
                "XGBoostClassifierModel: debes llamar a fit() antes de predict()."
            )
