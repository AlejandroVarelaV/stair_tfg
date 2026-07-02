"""
data_pipeline/ml/models/linear.py
===================================
Modelos lineales regularizados para predicción de retornos financieros.

RIDGE (L2) — RidgeForecast
  Penaliza la suma de cuadrados de los coeficientes. Todos los
  features contribuyen (coeficientes pequeños pero no nulos).
  Ventaja: estable cuando hay correlación entre features (vol_5d y
  vol_10d están altamente correlacionadas). Buena línea de base
  interpretable para la memoria del TFG.

LASSO (L1) — LassoForecast
  Penaliza la suma de valores absolutos → coeficientes exactamente 0.
  Realiza selección automática de features. Interesante para el TFG:
  documenta qué features considera el modelo irrelevantes para predecir
  retornos del S&P500. Si vol_252d tiene coef=0, el modelo dice que
  la volatilidad anual no aporta información adicional a la de 21d.

NOTA SOBRE task_type EN LINEALES:
  Ambos modelos implementan regresión por defecto. Para clasificación
  el contrato usa LogisticRegression (en ml_contract.train_model).
  Aquí mantenemos regresión pura para coherencia con el prompt.
  Si el usuario quiere clasificación, debe usar XGBoostForecast
  con objective="binary:logistic".
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, Ridge

from data_pipeline.ml.models.base import BaseForecaster

logger = logging.getLogger(__name__)


# =========================================================================== #
# RidgeForecast                                                                #
# =========================================================================== #


class RidgeForecast(BaseForecaster):
    """
    Regresión Ridge (regularización L2) para predicción de log-retornos.

    Parámetros
    ----------
    alpha : float, default=1.0
        Fuerza de la regularización L2. Valores mayores → coeficientes
        más pequeños → modelo más conservador. Rango recomendado para
        datos financieros: [0.01, 100.0].
        Candidatos para gridsearch: [0.01, 0.1, 1.0, 10.0, 100.0].
    fit_intercept : bool, default=True
        Si True, ajusta un término independiente (intercepto).
    max_iter : int, default=1000
        Máximo de iteraciones del solver (relevante para solver='saga').

    Notas para la memoria del TFG
    ------------------------------
    Ridge es preferible a OLS (regresión ordinaria) en datos financieros
    porque las features de volatilidad están fuertemente correlacionadas
    (multicolinealidad). Ridge reduce la varianza de los coeficientes a
    costa de un pequeño sesgo, mejorando la generalización OOS.

    Interpretabilidad: los coeficientes del modelo entrenado indican
    qué features tienen más peso predictivo. Incluirlos en la memoria
    como tabla comparativa con los coeficientes de Lasso.
    """

    model_name: str = "ridge"
    task_type: str = "regression"
    requires_sequences: bool = False

    def __init__(
        self,
        alpha: float = 1.0,
        fit_intercept: bool = True,
        max_iter: int = 1000,
    ) -> None:
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self._model: Optional[Ridge] = None
        self._feature_names: Optional[list] = None
        self._is_fitted: bool = False

    # ------------------------------------------------------------------ #

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Entrena la regresión Ridge sobre los datos de entrenamiento.

        El modelo interno se reinstancia en cada llamada a fit() para
        garantizar que set_params() seguido de fit() entrena desde cero.

        Nota S1 — Limitación conocida (documentar en memoria):
          Ridge no normaliza X internamente. La regularización L2 tiene
          efecto no uniforme entre features de distinta escala: vol_5d
          (~0.02) y momentum_252d (~1.20) reciben penalización relativa
          distinta para el mismo alpha. Los coeficientes son comparables
          entre features solo si X está previamente estandarizado.
          Para el TFG: los resultados de Ridge son válidos como línea de
          base interpretable, pero la magnitud de alpha no es directamente
          comparable entre experimentos con features de escala diferente.
        """
        self._model = Ridge(
            alpha=self.alpha,
            fit_intercept=self.fit_intercept,
            max_iter=self.max_iter,
        )
        self._feature_names = list(X.columns)
        self._model.fit(X, y)
        self._is_fitted = True

        logger.info(
            "RidgeForecast entrenado: alpha=%.4f, n_features=%d, n_train=%d. "
            "[S1] X no normalizado: coeficientes sensibles a la escala de las features.",
            self.alpha,
            len(self._feature_names),
            len(X),
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Devuelve log-retornos predichos como array 1D."""
        self._check_is_fitted()
        return self._model.predict(X)

    def get_params(self) -> Dict[str, Any]:
        return {
            "alpha": self.alpha,
            "fit_intercept": self.fit_intercept,
            "max_iter": self.max_iter,
        }

    def set_params(self, **params: Any) -> None:
        """
        Actualiza hiperparámetros con validación de rangos (S3).

        Parámetros reconocidos y restricciones:
          alpha          > 0.0   (Ridge requiere regularización positiva)
          fit_intercept  bool
          max_iter       >= 1

        Raises
        ------
        ValueError
            Si algún valor está fuera del rango válido.
        """
        valid = {"alpha", "fit_intercept", "max_iter"}
        unknown = set(params) - valid
        if unknown:
            logger.warning(
                "RidgeForecast.set_params(): parámetros desconocidos ignorados: %s",
                unknown,
            )
        if "alpha" in params:
            v = float(params["alpha"])
            if v <= 0.0:
                raise ValueError(
                    f"RidgeForecast: alpha={v} debe ser > 0. "
                    "Ridge con alpha<=0 no tiene solución convexa."
                )
            self.alpha = v
        if "fit_intercept" in params:
            self.fit_intercept = bool(params["fit_intercept"])
        if "max_iter" in params:
            v = int(params["max_iter"])
            if v < 1:
                raise ValueError(f"RidgeForecast: max_iter={v} debe ser >= 1.")
            self.max_iter = v
        # Invalidar modelo entrenado
        self._model = None
        self._is_fitted = False

    def feature_importance(self) -> Optional[Dict[str, float]]:
        """
        Importancia de features como valor absoluto de coeficientes,
        normalizada a [0, 1].

        Ridge no tiene feature_importances_ nativo, pero los coeficientes
        son interpretables y útiles para la memoria del TFG.
        """
        if not self._is_fitted or self._model is None:
            return None
        coefs = np.abs(self._model.coef_)
        total = coefs.sum()
        if total == 0:
            return {name: 0.0 for name in self._feature_names}
        normalized = coefs / total
        return dict(zip(self._feature_names, normalized.tolist()))

    # ------------------------------------------------------------------ #

    @property
    def coef_(self) -> Optional[np.ndarray]:
        """Coeficientes del modelo entrenado. None si no entrenado."""
        return self._model.coef_ if self._is_fitted else None

    def _check_is_fitted(self) -> None:
        if not self._is_fitted or self._model is None:
            raise RuntimeError(
                "RidgeForecast: debes llamar a fit() antes de predict()."
            )


# =========================================================================== #
# LassoForecast                                                                #
# =========================================================================== #


class LassoForecast(BaseForecaster):
    """
    Regresión Lasso (regularización L1) con selección automática de features.

    Parámetros
    ----------
    alpha : float, default=0.001
        Fuerza de regularización L1. Valores muy altos → todos los
        coeficientes a 0. Para datos financieros con señal débil,
        alpha pequeño (0.0001 - 0.01) suele funcionar mejor.
        Candidatos: [0.0001, 0.001, 0.01, 0.1, 1.0].
    fit_intercept : bool, default=True
        Si True, ajusta un término independiente.
    max_iter : int, default=5000
        Lasso necesita más iteraciones que Ridge para convergir con
        alpha pequeño (coordinate descent es más lento).
    tol : float, default=1e-4
        Tolerancia para criterio de parada.

    Notas para la memoria del TFG
    ------------------------------
    El principal valor académico de Lasso en este contexto es la
    selección de features: después del entrenamiento, las features
    con coef_=0.0 son "irrelevantes" según el modelo.

    Hallazgo esperado: en datos del S&P500 con señal/ruido bajo,
    Lasso tiende a anular features de largo plazo (vol_252d,
    momentum_252d) y retener las de corto plazo (vol_5d, momentum_5d).
    Documentar este hallazgo en la sección de resultados de la memoria.
    """

    model_name: str = "lasso"
    task_type: str = "regression"
    requires_sequences: bool = False

    def __init__(
        self,
        alpha: float = 0.001,
        fit_intercept: bool = True,
        max_iter: int = 5000,
        tol: float = 1e-4,
    ) -> None:
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
        self._model: Optional[Lasso] = None
        self._feature_names: Optional[list] = None
        self._is_fitted: bool = False

    # ------------------------------------------------------------------ #

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Entrena la regresión Lasso.

        Tras fit(), llama a selected_features() para loggear qué
        features sobrevivieron a la regularización L1.

        Nota S1 — Limitación conocida (documentar en memoria):
          Lasso no normaliza X internamente. La selección de features
          por L1 tiene sesgo hacia features de menor escala (un coeficiente
          grande en una feature de rango pequeño "cuesta" más que el mismo
          coeficiente en una feature de rango grande). Para afirmar que
          "Lasso descarta vol_252d como irrelevante" en la memoria, es
          necesario reconocer esta limitación o aplicar StandardScaler
          antes de entrenar.
        """
        self._model = Lasso(
            alpha=self.alpha,
            fit_intercept=self.fit_intercept,
            max_iter=self.max_iter,
            tol=self.tol,
        )
        self._feature_names = list(X.columns)
        self._model.fit(X, y)
        self._is_fitted = True

        selected = self.selected_features()
        n_zero = len(self._feature_names) - len(selected)
        logger.info(
            "LassoForecast entrenado: alpha=%.5f, n_features=%d, "
            "features_anuladas=%d, features_activas=%d. "
            "Features activas: %s. "
            "[S1] X no normalizado: selección L1 sensible a la escala.",
            self.alpha,
            len(self._feature_names),
            n_zero,
            len(selected),
            selected,
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Devuelve log-retornos predichos como array 1D."""
        self._check_is_fitted()
        return self._model.predict(X)

    def get_params(self) -> Dict[str, Any]:
        return {
            "alpha": self.alpha,
            "fit_intercept": self.fit_intercept,
            "max_iter": self.max_iter,
            "tol": self.tol,
        }

    def set_params(self, **params: Any) -> None:
        """
        Actualiza hiperparámetros con validación de rangos (S3).

        Parámetros reconocidos y restricciones:
          alpha          > 0.0
          fit_intercept  bool
          max_iter       >= 1
          tol            > 0.0

        Raises
        ------
        ValueError
            Si algún valor está fuera del rango válido.
        """
        valid = {"alpha", "fit_intercept", "max_iter", "tol"}
        unknown = set(params) - valid
        if unknown:
            logger.warning(
                "LassoForecast.set_params(): parámetros desconocidos ignorados: %s",
                unknown,
            )
        if "alpha" in params:
            v = float(params["alpha"])
            if v <= 0.0:
                raise ValueError(
                    f"LassoForecast: alpha={v} debe ser > 0. "
                    "Lasso con alpha<=0 equivale a OLS sin regularización."
                )
            self.alpha = v
        if "fit_intercept" in params:
            self.fit_intercept = bool(params["fit_intercept"])
        if "max_iter" in params:
            v = int(params["max_iter"])
            if v < 1:
                raise ValueError(f"LassoForecast: max_iter={v} debe ser >= 1.")
            self.max_iter = v
        if "tol" in params:
            v = float(params["tol"])
            if v <= 0.0:
                raise ValueError(f"LassoForecast: tol={v} debe ser > 0.")
            self.tol = v
        self._model = None
        self._is_fitted = False

    def feature_importance(self) -> Optional[Dict[str, float]]:
        """
        Importancia como valor absoluto de coeficientes Lasso normalizados.

        Features con coef_=0.0 aparecen con importance=0.0,
        lo que las identifica claramente como "anuladas por L1".
        """
        if not self._is_fitted or self._model is None:
            return None
        coefs = np.abs(self._model.coef_)
        total = coefs.sum()
        if total == 0:
            # Todos los coeficientes son 0 → alpha demasiado alto
            logger.warning(
                "LassoForecast: todos los coeficientes son 0. "
                "Considera reducir alpha (actual: %.5f).",
                self.alpha,
            )
            return {name: 0.0 for name in self._feature_names}
        normalized = coefs / total
        return dict(zip(self._feature_names, normalized.tolist()))

    # ------------------------------------------------------------------ #

    def selected_features(self) -> list:
        """
        Devuelve la lista de features con coeficiente != 0.

        Útil para la memoria del TFG: documenta qué features
        el modelo Lasso considera predictivas.

        Returns
        -------
        list of str
            Nombres de features activas (coef_ != 0).
        """
        if not self._is_fitted or self._model is None:
            return []
        return [
            name
            for name, coef in zip(self._feature_names, self._model.coef_)
            if coef != 0.0
        ]

    def zeroed_features(self) -> list:
        """
        Features anuladas por la regularización L1 (coef_ == 0.0).

        Complementario a selected_features(). Documentar en la memoria:
        ¿qué features considera Lasso irrelevantes para predecir el S&P500?
        """
        if not self._is_fitted or self._model is None:
            return []
        return [
            name
            for name, coef in zip(self._feature_names, self._model.coef_)
            if coef == 0.0
        ]

    @property
    def coef_(self) -> Optional[np.ndarray]:
        """Coeficientes del modelo. None si no entrenado."""
        return self._model.coef_ if self._is_fitted else None

    def _check_is_fitted(self) -> None:
        if not self._is_fitted or self._model is None:
            raise RuntimeError(
                "LassoForecast: debes llamar a fit() antes de predict()."
            )
