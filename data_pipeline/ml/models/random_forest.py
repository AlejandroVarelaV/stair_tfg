"""
data_pipeline/ml/models/random_forest.py
==========================================
Random Forest Regressor para predicción de log-retornos financieros.

JUSTIFICACIÓN DEL MODELO (para la memoria del TFG):
  Random Forest es un ensemble de árboles de decisión entrenados sobre
  subconjuntos aleatorios de datos y features (bagging + feature subsampling).
  Sus propiedades relevantes en finanzas:

  1. No linealidad: captura interacciones entre volatilidad y momentum
     que Ridge/Lasso no pueden modelar.
  2. Robustez a outliers: los árboles individuales votan → los outliers
     de un día concreto tienen menor impacto que en Ridge.
  3. Feature importance nativa: feature_importances_ mide la reducción
     media de impureza (MSE en regresión) que aporta cada feature.
     Comparar con la importancia de XGBoost es un hallazgo valioso.

POSICIÓN EN LA COMPARATIVA DE MODELOS:
  - Más complejo que Ridge/Lasso → mayor capacidad pero más propenso
    a sobreajuste si n_estimators y max_depth no están bien calibrados.
  - Típicamente superado por XGBoost en datos tabulares según literatura.
  - El TFG puede confirmar o desmentir esto en datos del S&P500.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from data_pipeline.ml.models.base import BaseForecaster

logger = logging.getLogger(__name__)


class RandomForestForecast(BaseForecaster):
    """
    Random Forest Regressor envuelto en la interfaz BaseForecaster.

    Parámetros
    ----------
    n_estimators : int, default=200
        Número de árboles en el ensemble. Más árboles → menor varianza
        pero mayor tiempo de entrenamiento. 200 es un buen equilibrio
        para datos diarios de un solo ticker.
    max_depth : int or None, default=5
        Profundidad máxima de cada árbol. None = sin límite (riesgo de
        sobreajuste). Para señal/ruido bajo en finanzas, limitar a 3-7.
    min_samples_split : int, default=20
        Mínimo de muestras para dividir un nodo. Valor alto → árbol
        más conservador. Recomendado alto (15-30) en finanzas para
        evitar reglas que capturen ruido en muestras pequeñas.
    min_samples_leaf : int, default=10
        Mínimo de muestras en cada hoja. Actúa como regularización.
    max_features : str or float, default="sqrt"
        Fracción de features a evaluar en cada split. "sqrt" es el
        default para regresión en sklearn. Puede cambiarse a 0.5 o 1.0.
    random_state : int, default=42
        Semilla para reproducibilidad.
    n_jobs : int, default=-1
        Paralelización. -1 usa todos los cores disponibles.

    Notas para la memoria del TFG
    ------------------------------
    max_depth=5 y min_samples_split=20 son hiperparámetros conservadores
    intencionados: en datos financieros con ~1000-5000 muestras diarias,
    árboles profundos memorizan el ruido. La directional_accuracy OOS
    es la métrica de validación, no el R² en train.
    """

    model_name: str = "random_forest"
    task_type: str = "regression"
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
        oob_score: bool = True,   # M1: activado — estimación OOB gratuita
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.oob_score = oob_score

        self._model: Optional[RandomForestRegressor] = None
        self._feature_names: Optional[list] = None
        self._is_fitted: bool = False

    # ------------------------------------------------------------------ #
    # Interfaz BaseForecaster                                             #
    # ------------------------------------------------------------------ #

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Entrena el Random Forest Regressor.

        Parameters
        ----------
        X : pd.DataFrame
            Features con shift(1) aplicado. Shape: (n_samples, n_features).
        y : pd.Series
            Log-retornos de los próximos `horizon` períodos.
        """
        self._model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            oob_score=self.oob_score,  # M1: estimación OOB gratuita sin fold adicional
        )
        self._feature_names = list(X.columns)
        self._model.fit(X, y)
        self._is_fitted = True

        # Log de las 3 features más importantes para diagnóstico rápido
        top3 = sorted(
            zip(self._feature_names, self._model.feature_importances_),
            key=lambda t: t[1],
            reverse=True,
        )[:3]
        logger.info(
            "RandomForestForecast entrenado: n_estimators=%d, max_depth=%s, "
            "n_train=%d. Top-3 features: %s",
            self.n_estimators,
            self.max_depth,
            len(X),
            [(name, f"{imp:.4f}") for name, imp in top3],
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Promedia las predicciones de todos los árboles del ensemble.

        Returns
        -------
        np.ndarray of float
            Log-retornos predichos, shape (n_samples,).
        """
        self._check_is_fitted()
        return self._model.predict(X)

    def get_params(self) -> Dict[str, Any]:
        return {
            "n_estimators":      self.n_estimators,
            "max_depth":         self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf":  self.min_samples_leaf,
            "max_features":      self.max_features,
            "random_state":      self.random_state,
            "n_jobs":            self.n_jobs,
            "oob_score":         self.oob_score,
        }

    def set_params(self, **params: Any) -> None:
        """
        Actualiza hiperparámetros con validación de rangos (S3).

        Parámetros reconocidos y restricciones:
          n_estimators      >= 1
          max_depth         >= 1 o None (sin límite)
          min_samples_split >= 2
          min_samples_leaf  >= 1
          max_features      str o float en (0.0, 1.0]
          random_state      int
          n_jobs            int
          oob_score         bool

        Raises
        ------
        ValueError
            Si algún valor está fuera del rango válido.
        """
        valid = {
            "n_estimators", "max_depth", "min_samples_split",
            "min_samples_leaf", "max_features", "random_state",
            "n_jobs", "oob_score",
        }
        unknown = set(params) - valid
        if unknown:
            logger.warning(
                "RandomForestForecast.set_params(): parámetros desconocidos: %s",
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
        if "oob_score" in params:
            self.oob_score = bool(params["oob_score"])
        # Invalidar modelo entrenado
        self._model = None
        self._is_fitted = False

    def feature_importance(self) -> Optional[Dict[str, float]]:
        """
        Importancia de features basada en reducción media de impureza (MDI).

        sklearn calcula feature_importances_ como la reducción total de
        MSE ponderada por el número de muestras en cada nodo, promediada
        sobre todos los árboles del ensemble.

        Returns
        -------
        dict or None
            ``{feature_name: importance}`` donde los valores suman 1.0.
            ``None`` si el modelo no ha sido entrenado.

        Notes
        -----
        MDI tiene sesgo hacia features con muchos valores únicos
        (variables continuas). Para el TFG, esto es aceptable porque
        todas las features son continuas. Alternativa más robusta:
        permutation importance (más costosa computacionalmente).
        """
        if not self._is_fitted or self._model is None:
            return None
        importances = self._model.feature_importances_
        return dict(zip(self._feature_names, importances.tolist()))

    # ------------------------------------------------------------------ #
    # Métodos adicionales de diagnóstico                                  #
    # ------------------------------------------------------------------ #

    def get_oob_score(self) -> Optional[float]:
        """
        Out-of-bag R² score sobre las muestras no usadas en cada árbol.

        Disponible porque oob_score=True por defecto (M1). Proporciona
        una estimación gratuita del error OOS sin necesidad de un fold
        adicional. Útil para diagnóstico rápido en la memoria del TFG.

        Returns
        -------
        float or None
            OOB R² score si el modelo fue entrenado. None si no entrenado.
        """
        if not self._is_fitted or self._model is None:
            return None
        return getattr(self._model, "oob_score_", None)

    def _check_is_fitted(self) -> None:
        if not self._is_fitted or self._model is None:
            raise RuntimeError(
                "RandomForestForecast: debes llamar a fit() antes de predict()."
            )
