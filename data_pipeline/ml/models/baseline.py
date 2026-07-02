"""
data_pipeline/ml/models/baseline.py
=====================================
Modelo de referencia estadístico: predice siempre el retorno medio
histórico observado durante el entrenamiento.

PROPÓSITO ACADÉMICO (relevante para la memoria del TFG):
  Este modelo es la "naive baseline" estándar en literatura financiera.
  Si un modelo ML no supera la directional_accuracy de este baseline,
  no tiene valor predictivo. Si el mercado tiene sesgo alcista
  (media positiva), baseline siempre predice subida → directional_acc
  ≈ % de días de subida históricos (históricamente ~53-55% para SPY).

  En la memoria: documentar que baseline_mean sirve como cota inferior
  y que cualquier modelo con directional_acc < baseline no es útil.

INTEGRACIÓN:
  - task_type = "regression" → predict() devuelve el mismo float
    (media de los log-retornos de entrenamiento) para todas las filas.
  - directional_accuracy en datos alcistas: > 50% por construcción.
  - feature_importance() → None (no usa features).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from data_pipeline.ml.models.base import BaseForecaster

logger = logging.getLogger(__name__)


class MeanReturnBaseline(BaseForecaster):
    """
    Predice siempre el retorno medio histórico del conjunto de entrenamiento.

    Parámetros
    ----------
    (ninguno — el modelo no tiene hiperparámetros configurables)

    Atributos internos tras fit()
    -----------------------------
    _mean_return : float
        Media de los log-retornos observados en y_train.
    _n_train : int
        Número de muestras de entrenamiento.

    Ejemplo
    -------
    >>> baseline = MeanReturnBaseline()
    >>> baseline.fit(X_train, y_train)
    >>> preds = baseline.predict(X_test)
    >>> # preds es un array con el mismo valor en todas las posiciones
    """

    model_name: str = "baseline_mean"
    task_type: str = "regression"
    requires_sequences: bool = False

    def __init__(self) -> None:
        self._mean_return: Optional[float] = None
        self._n_train: int = 0
        self._is_fitted: bool = False

    # ------------------------------------------------------------------ #
    # Implementación de la interfaz BaseForecaster                        #
    # ------------------------------------------------------------------ #

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Calcula y almacena la media de los log-retornos de entrenamiento.

        Parameters
        ----------
        X : pd.DataFrame
            Ignorado — el baseline no usa features.
        y : pd.Series
            Log-retornos reales del período de entrenamiento.
        """
        if len(y) == 0:
            raise ValueError(
                "MeanReturnBaseline.fit(): y_train está vacío. "
                "No es posible calcular la media histórica."
            )

        self._mean_return = float(y.mean())
        self._n_train = len(y)
        self._is_fitted = True

        logger.info(
            "MeanReturnBaseline entrenado: mean_return=%.6f, n_train=%d. "
            "Siempre predecirá %.6f.",
            self._mean_return,
            self._n_train,
            self._mean_return,
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Devuelve el retorno medio histórico para cada fila de X.

        Parameters
        ----------
        X : pd.DataFrame
            Features (ignoradas). Solo se usa su longitud para
            construir el array de salida.

        Returns
        -------
        np.ndarray
            Array de shape (n_samples,) con el valor ``_mean_return``
            repetido. El signo determina la señal de trading:
            si mean_return > 0 → siempre predice subida.
        """
        self._check_is_fitted()
        return np.full(shape=len(X), fill_value=self._mean_return, dtype=np.float64)

    def get_params(self) -> Dict[str, Any]:
        """
        Devuelve los parámetros del baseline.

        Returns
        -------
        dict
            Incluye el retorno medio aprendido durante el entrenamiento.
            ``mean_return`` es None si el modelo no ha sido entrenado.
        """
        return {
            "mean_return": self._mean_return,
            "n_train": self._n_train,
        }

    def set_params(self, **params: Any) -> None:
        """
        El baseline no tiene hiperparámetros configurables.
        Cualquier parámetro recibido se registra como WARNING.
        """
        if params:
            logger.warning(
                "MeanReturnBaseline no tiene hiperparámetros configurables. "
                "Parámetros ignorados: %s",
                list(params.keys()),
            )

    def feature_importance(self) -> Optional[Dict[str, float]]:
        """Retorna None — el baseline no usa features."""
        return None

    # ------------------------------------------------------------------ #
    # Propiedades de conveniencia                                         #
    # ------------------------------------------------------------------ #

    @property
    def mean_return(self) -> Optional[float]:
        """Retorno medio aprendido. None si no entrenado."""
        return self._mean_return

    # ------------------------------------------------------------------ #
    # Helpers privados                                                    #
    # ------------------------------------------------------------------ #

    def _check_is_fitted(self) -> None:
        """Lanza RuntimeError si se llama a predict() antes de fit()."""
        if not self._is_fitted or self._mean_return is None:
            raise RuntimeError(
                "MeanReturnBaseline: debes llamar a fit() antes de predict()."
            )
