"""
data_pipeline/ml/models/random_forest_clf.py
=============================================
Random Forest Classifier para predicción binaria de dirección de mercado.

Predice si el retorno del próximo período será positivo (1) o negativo (0).
Comparte los mismos hiperparámetros que RandomForestForecast (regresión)
pero usa RandomForestClassifier y expone predict_proba() para métricas
basadas en probabilidad (ROC-AUC, Brier score).

DIFERENCIA CLAVE CON RandomForestForecast:
  - Regresión: predice magnitud del retorno (log-retorno continuo).
  - Clasificación: predice dirección (0/1). predict_proba() devuelve
    P(subida) en [0,1], útil para calibración y señales de confianza.

TARGET ESPERADO EN fit():
  y debe ser {0, 1} (ya binarizado por _fit_model_for_task en training.py,
  o cargado directamente como target_direction desde la BD).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from data_pipeline.ml.models.base import BaseForecaster

logger = logging.getLogger(__name__)


class RandomForestClassifierModel(BaseForecaster):
    """
    Random Forest Classifier envuelto en la interfaz BaseForecaster.

    Parámetros
    ----------
    n_estimators : int, default=200
        Número de árboles del ensemble.
    max_depth : int or None, default=5
        Profundidad máxima. None = sin límite (riesgo de sobreajuste).
    min_samples_split : int, default=20
        Mínimo de muestras para dividir un nodo. Alto → más conservador.
    min_samples_leaf : int, default=10
        Mínimo de muestras en cada hoja. Actúa como regularización.
    max_features : str or float, default="sqrt"
        Fracción de features a evaluar en cada split.
    random_state : int, default=42
        Semilla para reproducibilidad.
    n_jobs : int, default=-1
        Paralelización. -1 = todos los cores.
    class_weight : str or dict or None, default="balanced"
        "balanced" ajusta los pesos inversos a la frecuencia de clase.
        Alternativa explícita a scale_pos_weight de XGBoost para
        compensar el desbalance ~33% bajadas / ~67% subidas del S&P500.
    """

    model_name: str = "random_forest_clf"
    task_type: str = "classification"
    requires_sequences: bool = False

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: Optional[int] = 5,
        min_samples_split: int = 20,
        min_samples_leaf: int = 10,
        max_features: Any = "sqrt",
        random_state: int = 42,
        n_jobs: int = -1,
        class_weight: Any = "balanced",
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.class_weight = class_weight

        self._model: Optional[RandomForestClassifier] = None
        self._feature_names: Optional[list] = None
        self._is_fitted: bool = False
        self._calibrated_model = None  # CalibratedClassifierCV after calibrate()

    # ------------------------------------------------------------------ #
    # Interfaz BaseForecaster                                             #
    # ------------------------------------------------------------------ #

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Entrena el Random Forest Classifier.

        Parameters
        ----------
        X : pd.DataFrame
            Features con shift(1) aplicado. Shape: (n_samples, n_features).
        y : pd.Series
            Target binario {0, 1}. Ya binarizado por training.py.
        """
        self._model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            class_weight=self.class_weight,
        )
        self._feature_names = list(X.columns)
        self._model.fit(X, y.astype(int))
        self._is_fitted = True

        top3 = sorted(
            zip(self._feature_names, self._model.feature_importances_),
            key=lambda t: t[1],
            reverse=True,
        )[:3]
        logger.info(
            "RandomForestClassifierModel entrenado: n_estimators=%d, max_depth=%s, "
            "class_weight=%s, n_train=%d. Top-3 features: %s",
            self.n_estimators,
            self.max_depth,
            self.class_weight,
            len(X),
            [(name, f"{imp:.4f}") for name, imp in top3],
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
        calibradas en lugar de las crudas del Random Forest.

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
            "RandomForestClassifierModel calibrado: brier_raw=%.6f → brier_cal=%.6f",
            brier_raw,
            brier_cal,
        )
        return brier_raw, brier_cal

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Devuelve probabilidades de clase.

        Si calibrate() fue llamado, pasa las probabilidades crudas del RF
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
            "n_estimators":      self.n_estimators,
            "max_depth":         self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf":  self.min_samples_leaf,
            "max_features":      self.max_features,
            "random_state":      self.random_state,
            "n_jobs":            self.n_jobs,
            "class_weight":      self.class_weight,
        }

    def set_params(self, **params: Any) -> None:
        valid = {
            "n_estimators", "max_depth", "min_samples_split",
            "min_samples_leaf", "max_features", "random_state",
            "n_jobs", "class_weight",
        }
        unknown = set(params) - valid
        if unknown:
            logger.warning(
                "RandomForestClassifierModel.set_params(): parámetros desconocidos: %s",
                unknown,
            )
        if "n_estimators" in params:
            v = int(params["n_estimators"])
            if v < 1:
                raise ValueError(f"n_estimators={v} debe ser >= 1.")
            self.n_estimators = v
        if "max_depth" in params:
            v = params["max_depth"]
            if v is not None:
                v = int(v)
                if v < 1:
                    raise ValueError(f"max_depth={v} debe ser >= 1 o None.")
            self.max_depth = v
        if "min_samples_split" in params:
            v = int(params["min_samples_split"])
            if v < 2:
                raise ValueError(f"min_samples_split={v} debe ser >= 2.")
            self.min_samples_split = v
        if "min_samples_leaf" in params:
            v = int(params["min_samples_leaf"])
            if v < 1:
                raise ValueError(f"min_samples_leaf={v} debe ser >= 1.")
            self.min_samples_leaf = v
        if "max_features" in params:
            self.max_features = params["max_features"]
        if "random_state" in params:
            self.random_state = int(params["random_state"])
        if "n_jobs" in params:
            self.n_jobs = int(params["n_jobs"])
        if "class_weight" in params:
            self.class_weight = params["class_weight"]
        self._calibrated_model = None
        self._model = None
        self._is_fitted = False

    def feature_importance(self) -> Optional[Dict[str, float]]:
        if not self._is_fitted or self._model is None:
            return None
        return dict(zip(self._feature_names, self._model.feature_importances_.tolist()))

    # ------------------------------------------------------------------ #
    # Helpers privados                                                    #
    # ------------------------------------------------------------------ #

    def _check_is_fitted(self) -> None:
        if not self._is_fitted or self._model is None:
            raise RuntimeError(
                "RandomForestClassifierModel: debes llamar a fit() antes de predict()."
            )
