"""
data_pipeline/ml/models/xgboost_model.py
==========================================
XGBoost Regressor / Classifier para predicción de retornos del S&P500.

XGBoost (eXtreme Gradient Boosting) entrena árboles secuencialmente:
cada árbol corrige los errores residuales del anterior. En datos tabulares
financieros es típicamente el modelo más preciso de los evaluados.

DIFERENCIA CON RANDOM FOREST:
  - RF: árboles en paralelo (bagging) → reducción de varianza.
  - XGB: árboles en serie (boosting) → reducción de sesgo + varianza.
  - XGB requiere más cuidado con hiperparámetros (learning_rate,
    subsample) para evitar sobreajuste.

MODO REGRESIÓN (default):
  objective="reg:squarederror"
  predict() → log-retornos continuos.

MODO CLASIFICACIÓN:
  objective="binary:logistic" (activado via task_type="classification")
  predict() → etiquetas 0/1.
  predict_proba() → [P(bajada), P(subida)].

FEATURE IMPORTANCE EN XGBoost:
  XGBoost calcula múltiples métricas de importancia:
  - 'weight'  : número de veces que la feature aparece en un split.
  - 'gain'    : mejora media de la función objetivo en los splits.
  - 'cover'   : número medio de muestras afectadas por los splits.
  Se expone 'gain' por defecto (más informativo que 'weight').

NOTA SOBRE COMPATIBILIDAD CON ml_contract.py:
  ml_contract.train_model() crea XGBRegressor/XGBClassifier directamente.
  Esta clase es la versión registrada en MODEL_REGISTRY para que la API
  pueda instanciar, configurar y serializar modelos XGBoost de forma
  uniforme con el resto de BaseForecaster.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

from data_pipeline.ml.models.base import BaseForecaster

logger = logging.getLogger(__name__)

# Defaults conservadores para datos financieros de baja señal/ruido.
# Coherentes con los defaults de ml_contract.train_model().
_XGB_REGRESSION_DEFAULTS: Dict[str, Any] = {
    "n_estimators": 100,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "verbosity": 0,        # sin output de entrenamiento en consola
    "n_jobs": -1,
}

_XGB_CLASSIFICATION_DEFAULTS: Dict[str, Any] = {
    **_XGB_REGRESSION_DEFAULTS,
    "eval_metric": "logloss",
    "use_label_encoder": False,  # evita deprecation warning en versiones < 1.6
}


class XGBoostForecast(BaseForecaster):
    """
    XGBoost envuelto en la interfaz BaseForecaster.

    Soporta tanto regresión como clasificación mediante el parámetro
    ``task_type`` que se pasa al constructor.

    Parámetros
    ----------
    task_type : str, default="regression"
        ``"regression"``    → XGBRegressor, objective="reg:squarederror".
        ``"classification"`` → XGBClassifier, objective="binary:logistic".
    n_estimators : int, default=100
        Número de árboles (rondas de boosting).
        Más árboles + learning_rate bajo = generalización mejor.
    max_depth : int, default=3
        Profundidad máxima de cada árbol. 3-5 es conservador y
        recomendado para finanzas. Árboles profundos sobreajustan.
    learning_rate : float, default=0.05
        Eta (shrinkage). Reduce la contribución de cada árbol.
        learning_rate bajo + n_estimators alto → mejor generalización.
    subsample : float, default=0.8
        Fracción de muestras usadas para entrenar cada árbol.
        Introduce estocasticidad → reduce sobreajuste.
    colsample_bytree : float, default=0.8
        Fracción de features usadas para cada árbol.
        Similar a max_features en Random Forest.
    reg_alpha : float, default=0.0
        Regularización L1 (Lasso) sobre los pesos de las hojas.
        Valores > 0 inducen esparsidad en los splits. Optimizable via Optuna.
    reg_lambda : float, default=1.0
        Regularización L2 (Ridge) sobre los pesos de las hojas.
        Default de XGBoost. Reduce sobreajuste en datos con ruido alto.
    gamma : float, default=0.0
        Reducción mínima de la función de pérdida para crear un split.
        Actúa como poda de árboles post-entrenamiento. 0 = sin restricción.
    random_state : int, default=42
        Semilla para reproducibilidad.
    importance_type : str, default="gain"
        Métrica de importancia: ``"weight"``, ``"gain"``, ``"cover"``.
        ``"gain"`` es la más informativa para finanzas.
    """

    model_name: str = "xgboost"
    # task_type se establece en __init__ (puede ser regression o classification)
    task_type: str = "regression"
    requires_sequences: bool = False

    def __init__(
        self,
        task_type: str = "regression",
        n_estimators: int = 100,
        max_depth: int = 3,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.0,
        reg_lambda: float = 1.0,
        gamma: float = 0.0,
        random_state: int = 42,
        importance_type: str = "gain",
    ) -> None:
        if task_type not in ("regression", "classification"):
            raise ValueError(
                f"task_type='{task_type}' no válido. "
                "Opciones: 'regression', 'classification'."
            )
        self.task_type = task_type
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.random_state = random_state
        self.importance_type = importance_type

        self._model: Optional[Any] = None          # XGBRegressor | XGBClassifier
        self._feature_names: Optional[list] = None
        self._is_fitted: bool = False

    # ------------------------------------------------------------------ #
    # Interfaz BaseForecaster                                             #
    # ------------------------------------------------------------------ #

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Entrena XGBoost sobre los datos proporcionados.

        Para clasificación, binariza y internamente (>0 → 1, <=0 → 0)
        de forma consistente con ml_contract.train_model().

        Parameters
        ----------
        X : pd.DataFrame
            Features con shift(1) aplicado.
        y : pd.Series
            Log-retornos continuos. Para clasificación se binariza aquí.
        """
        self._feature_names = list(X.columns)
        params = self._build_params()

        if self.task_type == "regression":
            self._model = XGBRegressor(**params)
            y_fit = y
        else:
            # M2: la binarización (>0 → 1) la realiza _fit_model_for_task()
            # en training.py antes de llamar a fit(). Aquí y ya es {0, 1}.
            # No binarizar de nuevo — confiar en el contrato de BaseForecaster.
            self._model = XGBClassifier(**params)
            y_fit = y
            logger.info(
                "XGBoostForecast (clasificación): recibido y ya binarizado. "
                "Distribución: %s",
                pd.Series(y_fit).value_counts().to_dict(),
            )

        self._model.fit(X, y_fit)
        self._is_fitted = True

        # Log de las 3 features con más ganancia
        importance = self._model.get_booster().get_score(
            importance_type=self.importance_type
        )
        top3 = sorted(importance.items(), key=lambda t: t[1], reverse=True)[:3]
        logger.info(
            "XGBoostForecast entrenado: task=%s, n_estimators=%d, "
            "max_depth=%d, lr=%.4f, n_train=%d. "
            "Top-3 features (%s): %s",
            self.task_type,
            self.n_estimators,
            self.max_depth,
            self.learning_rate,
            len(X),
            self.importance_type,
            top3,
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Devuelve predicciones del modelo.

        Returns
        -------
        np.ndarray
            Regresión     → log-retornos continuos, shape (n,).
            Clasificación → etiquetas 0/1, shape (n,).
        """
        self._check_is_fitted()
        return self._model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> Optional[np.ndarray]:
        """
        Probabilidades de clase (solo para task_type="classification").

        Returns
        -------
        np.ndarray or None
            Shape: (n_samples, 2). Columna 0: P(bajada). Columna 1: P(subida).
            ``None`` si task_type="regression".
        """
        if self.task_type != "classification":
            return None
        self._check_is_fitted()
        return self._model.predict_proba(X)

    def get_params(self) -> Dict[str, Any]:
        return {
            "task_type":       self.task_type,
            "n_estimators":    self.n_estimators,
            "max_depth":       self.max_depth,
            "learning_rate":   self.learning_rate,
            "subsample":       self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha":       self.reg_alpha,
            "reg_lambda":      self.reg_lambda,
            "gamma":           self.gamma,
            "random_state":    self.random_state,
            "importance_type": self.importance_type,
        }

    def set_params(self, **params: Any) -> None:
        """
        Actualiza hiperparámetros con validación de rangos (S3).

        Parámetros reconocidos y restricciones:
          task_type        in {"regression", "classification"}
          n_estimators     >= 1
          max_depth        >= 1
          learning_rate    en (0.0, 1.0]
          subsample        en (0.0, 1.0]
          colsample_bytree en (0.0, 1.0]
          reg_alpha        >= 0.0  (L1 regularization)
          reg_lambda       >= 0.0  (L2 regularization)
          gamma            >= 0.0  (min split loss)
          random_state     int
          importance_type  in {"weight", "gain", "cover"}

        Raises
        ------
        ValueError
            Si algún valor está fuera del rango válido.
        """
        valid = {
            "task_type", "n_estimators", "max_depth", "learning_rate",
            "subsample", "colsample_bytree", "reg_alpha", "reg_lambda",
            "gamma", "random_state", "importance_type",
        }
        unknown = set(params) - valid
        if unknown:
            logger.warning(
                "XGBoostForecast.set_params(): parámetros desconocidos ignorados: %s",
                unknown,
            )
        if "task_type" in params:
            v = str(params["task_type"])
            if v not in ("regression", "classification"):
                raise ValueError(
                    f"task_type='{v}' inválido. "
                    "Opciones: 'regression', 'classification'."
                )
            self.task_type = v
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
                raise ValueError(
                    f"learning_rate={v} debe estar en (0.0, 1.0]."
                )
            self.learning_rate = v
        if "subsample" in params:
            v = float(params["subsample"])
            if not (0.0 < v <= 1.0):
                raise ValueError(f"subsample={v} debe estar en (0.0, 1.0].")
            self.subsample = v
        if "colsample_bytree" in params:
            v = float(params["colsample_bytree"])
            if not (0.0 < v <= 1.0):
                raise ValueError(
                    f"colsample_bytree={v} debe estar en (0.0, 1.0]."
                )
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
        if "importance_type" in params:
            v = str(params["importance_type"])
            if v not in ("weight", "gain", "cover"):
                raise ValueError(
                    f"importance_type='{v}' inválido. "
                    "Opciones: 'weight', 'gain', 'cover'."
                )
            self.importance_type = v
        # Invalidar modelo entrenado
        self._model = None
        self._is_fitted = False

    def feature_importance(self) -> Optional[Dict[str, float]]:
        """
        Importancia de features según XGBoost (métrica: ``importance_type``).

        Usa get_booster().get_score() que devuelve solo las features que
        aparecen al menos una vez en un split. Features nunca usadas no
        aparecen en el diccionario (≠ de Lasso que les asigna coef_=0).

        Para la memoria del TFG: comparar esta importancia con la de
        Random Forest. Si coinciden en las top-3, es una señal robusta
        de cuáles features tienen valor predictivo real.

        Returns
        -------
        dict or None
            ``{feature_name: importance_score}`` normalizado a [0, 1].
        """
        if not self._is_fitted or self._model is None:
            return None

        raw = self._model.get_booster().get_score(
            importance_type=self.importance_type
        )
        if not raw:
            return {}

        # Incluir features con importancia 0 (nunca usadas en splits)
        all_features = self._feature_names or []
        full: Dict[str, float] = {f: 0.0 for f in all_features}
        full.update(raw)

        # Normalizar a [0, 1]
        total = sum(full.values())
        if total == 0:
            return full
        return {k: v / total for k, v in full.items()}

    # ------------------------------------------------------------------ #
    # Helpers privados                                                    #
    # ------------------------------------------------------------------ #

    def _build_params(self) -> Dict[str, Any]:
        """
        Construye el diccionario de parámetros para XGB{Regressor,Classifier}.

        Incluye tree_method='hist' (M2): entre 2x-5x más rápido que 'auto'
        en CPU para datasets de tamaño medio usando histogramas aproximados.

        Nota S2 — early_stopping_rounds no implementado:
          Sin early stopping, el modelo siempre usa n_estimators árboles
          aunque la pérdida OOS lleve rondas subiendo. Para implementarlo
          se requeriría pasar eval_set a fit(), modificando la firma de
          train_and_evaluate(). Documentado como limitación conocida.
          Mitigación: n_estimators=100 + learning_rate=0.05 es conservador
          y reduce el riesgo de sobreajuste en datos financieros.
        """
        base = {
            "n_estimators":    self.n_estimators,
            "max_depth":       self.max_depth,
            "learning_rate":   self.learning_rate,
            "subsample":       self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha":       self.reg_alpha,
            "reg_lambda":      self.reg_lambda,
            "gamma":           self.gamma,
            "random_state":    self.random_state,
            "verbosity":       0,
            "n_jobs":          -1,
            "tree_method":     "hist",   # M2: 2x-5x más rápido en CPU
        }
        if self.task_type == "classification":
            base["eval_metric"] = "logloss"
        return base

    def _check_is_fitted(self) -> None:
        if not self._is_fitted or self._model is None:
            raise RuntimeError(
                "XGBoostForecast: debes llamar a fit() antes de predict()."
            )
