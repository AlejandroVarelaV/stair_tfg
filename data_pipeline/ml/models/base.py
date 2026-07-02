"""
data_pipeline/ml/models/base.py
================================
Clase abstracta que define el contrato que todo modelo predictivo
debe cumplir para integrarse con el pipeline de entrenamiento,
serialización y API sin modificar ningún otro fichero.

PRINCIPIO DE DISEÑO:
  Añadir un modelo nuevo = crear una clase que herede de BaseForecaster
  y registrarla en registry.py. Sin más cambios.

COMPATIBILIDAD CON ml_contract.py:
  Los modelos exponen .fit() y .predict() con la misma semántica
  sklearn que usa ml_contract.train_model() y evaluate_model().
  X ya llega con shift(1) aplicado — los modelos no deben reaplicarlo.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


class BaseForecaster(ABC):
    """
    Contrato que todo modelo predictivo del proyecto debe cumplir.

    Atributos de clase obligatorios en subclases
    --------------------------------------------
    model_name : str
        Identificador único del modelo, e.g. ``"xgboost"``.
        Debe coincidir con la clave en MODEL_REGISTRY.
    task_type : str
        ``"regression"`` | ``"classification"``.
        Controla cómo se construye el target en training.py y cómo
        se calculan las métricas en ml_contract.evaluate_model().
    requires_sequences : bool
        ``True`` solo para LSTM y GRU. Indica a training.py que el modelo
        construye internamente sus secuencias temporales. El contrato
        externo (X: DataFrame con shift=1) se mantiene igual.

    Semántica de predicción
    -----------------------
    - Regresión : predict() devuelve log-retornos continuos. El signo
      del retorno determina la señal de trading (directional accuracy).
    - Clasificación : predict() devuelve etiquetas 0/1. predict_proba()
      devuelve P(subida) en [0, 1] para métricas ROC-AUC.
    """

    # ------------------------------------------------------------------ #
    # Metadatos de clase — DEBEN redefinirse en cada subclase             #
    # ------------------------------------------------------------------ #
    model_name: str = ""          # e.g. "ridge", "xgboost", "lstm"
    task_type: str = "regression" # "regression" | "classification"
    requires_sequences: bool = False  # True solo para LSTMForecast, GRUForecast

    # ------------------------------------------------------------------ #
    # Métodos abstractos — implementación obligatoria                     #
    # ------------------------------------------------------------------ #

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Entrena el modelo con los datos proporcionados.

        Parameters
        ----------
        X : pd.DataFrame
            Matriz de features con shift(1) ya aplicado por ml_contract.
            Shape: (n_samples, n_features). Sin NaN garantizado.
        y : pd.Series
            Vector target. Para regresión: log-retornos continuos.
            Para clasificación: valores continuos que training.py
            binarizará (>0 → 1, <=0 → 0) antes de llamar a fit().

        Notes
        -----
        El modelo debe almacenar internamente todo lo necesario para
        predict() sin referencias externas al DataFrame de entrada.
        """

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Genera predicciones sobre nuevos datos.

        Parameters
        ----------
        X : pd.DataFrame
            Features con la misma estructura que en fit(). Con shift(1)
            ya aplicado. Puede ser una sola fila (inferencia en tiempo real)
            o múltiples filas (evaluación batch).

        Returns
        -------
        np.ndarray
            Shape: (n_samples,).
            Regresión    → log-retornos predichos (floats continuos).
            Clasificación → etiquetas 0/1 (int).
        """

    @abstractmethod
    def get_params(self) -> Dict[str, Any]:
        """
        Devuelve los hiperparámetros actuales del modelo.

        Returns
        -------
        dict
            Diccionario {nombre_param: valor}. Usado por serialization.py
            para incluir los parámetros en ModelMetadata y permitir
            reconstrucción exacta del modelo desde disco.

        Examples
        --------
        >>> model.get_params()
        {'alpha': 1.0, 'max_iter': 1000}
        """

    @abstractmethod
    def set_params(self, **params: Any) -> None:
        """
        Configura hiperparámetros del modelo con validación de rangos.

        Permite al usuario ajustar parámetros desde la UI antes de
        lanzar el reentrenamiento vía POST /api/v1/models/retrain.

        Parameters
        ----------
        **params
            Pares nombre=valor. Comportamiento de cada subclase:
            - Parámetros **desconocidos**: se ignoran con WARNING para
              no bloquear la API ante typos del frontend.
            - Parámetros **con valor fuera de rango**: se lanza
              ``ValueError`` con mensaje descriptivo. No se ignoran
              silenciosamente porque un valor inválido (e.g. alpha=-1,
              n_estimators=0, lookback=0) produciría un fallo críptico
              en fit() difícil de diagnosticar.

        Raises
        ------
        ValueError
            Si algún valor está fuera del rango válido para ese parámetro.
            Ejemplos: alpha <= 0, n_estimators < 1, lookback < 1,
            learning_rate <= 0 o > 1, dropout >= 1.

        Notes
        -----
        Si el modelo ya fue entrenado (fit() llamado), set_params()
        invalida el modelo — será necesario llamar a fit() de nuevo.
        Los atributos ``_model``, ``_network`` y ``_scaler`` se ponen
        a None y ``_is_fitted`` a False para forzar re-entrenamiento.
        """

    # ------------------------------------------------------------------ #
    # Métodos con implementación por defecto — override opcional          #
    # ------------------------------------------------------------------ #

    def calibrate(
        self,
        X_calib: pd.DataFrame,
        y_calib: pd.Series,
    ) -> tuple:
        """
        Post-hoc probability calibration via Isotonic Regression (Zadrozny & Elkan, 2002).

        Called by training.py after fit() on a held-out calibration set
        (20 % of the training fold, temporally ordered).

        Override in classifiers that support predict_proba().
        After calibrate(), predict_proba() must route through the fitted
        calibrator so that serialized models output calibrated probabilities.

        Parameters
        ----------
        X_calib : pd.DataFrame
            Feature matrix of the calibration holdout (same columns as fit()).
        y_calib : pd.Series
            Binary labels {0, 1} for the calibration holdout.

        Returns
        -------
        (brier_raw, brier_calibrated) : tuple[float | None, float | None]
            Brier scores on the calibration holdout before and after calibration.
            Default implementation returns (None, None) — no calibration applied.
        """
        return (None, None)

    def predict_proba(self, X: pd.DataFrame) -> Optional[np.ndarray]:
        """
        Devuelve probabilidades de clase positiva (P(subida)).

        Solo relevante para modelos de clasificación que soportan
        probabilidades calibradas (e.g. XGBoost, Random Forest).

        Parameters
        ----------
        X : pd.DataFrame
            Features con la misma estructura que en fit().

        Returns
        -------
        np.ndarray or None
            Shape: (n_samples, 2) con [P(bajada), P(subida)].
            ``None`` si el modelo no soporta probabilidades.

        Notes
        -----
        ml_contract.predict() llama a predict_proba()[:, 1] si
        task_type == "classification" y el método está disponible.
        La implementación por defecto devuelve None para mantener
        compatibilidad con modelos de regresión.
        """
        return None

    def count_parameters(self) -> Optional[int]:
        """
        Devuelve el número de parámetros entrenables del modelo.

        Override en modelos de redes neuronales (LSTM, GRU) para devolver
        el recuento real de parámetros de PyTorch. Permite comparar la
        eficiencia de los modelos en la tabla de performance del TFG.

        Returns
        -------
        int or None
            Número de parámetros entrenables. None para modelos sin este
            concepto (modelos lineales, árboles) o si aún no se ha
            llamado a fit() (la red no existe todavía).
        """
        return None

    def feature_importance(self) -> Optional[Dict[str, float]]:
        """
        Importancia de cada feature en la decisión del modelo.

        Returns
        -------
        dict or None
            ``{feature_name: importance_score}`` normalizado a [0, 1].
            ``None`` para modelos sin soporte nativo (baseline, LSTM, GRU).

        Notes
        -----
        Se implementa en RandomForestForecast (feature_importances_)
        y XGBoostForecast (get_booster().get_fscore()).
        La API expone este valor en el endpoint /api/v1/models/performance
        para el panel de interpretabilidad del dashboard.
        """
        return None

    # ------------------------------------------------------------------ #
    # Métodos de utilidad comunes                                         #
    # ------------------------------------------------------------------ #

    def _validate_not_fitted(self) -> None:
        """
        Comprueba que el modelo NO ha sido entrenado todavía.
        Útil para detectar doble llamada a fit() accidentalmente.
        Subclases pueden llamarlo al inicio de fit() si lo necesitan.
        """
        if getattr(self, "_is_fitted", False):
            raise RuntimeError(
                f"El modelo '{self.model_name}' ya ha sido entrenado. "
                "Para reentrenar, crea una nueva instancia o llama a "
                "set_params() para reinicializar."
            )

    def __repr__(self) -> str:
        params = self.get_params() if getattr(self, "_is_fitted", False) else {}
        param_str = ", ".join(f"{k}={v!r}" for k, v in params.items())
        fitted = "fitted" if getattr(self, "_is_fitted", False) else "unfitted"
        return f"{self.__class__.__name__}({param_str}) [{fitted}]"
