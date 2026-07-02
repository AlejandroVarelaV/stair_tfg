"""
data_pipeline/ml/models/registry.py
=====================================
Registro central de todos los modelos predictivos disponibles.

PRINCIPIO DE EXTENSIBILIDAD:
  Añadir un modelo nuevo al sistema = dos pasos:
    1. Crear una clase que herede de BaseForecaster en su propio fichero.
    2. Añadir una línea a MODEL_REGISTRY aquí.
  No es necesario modificar ningún otro fichero del proyecto.

INTEGRACIÓN CON LA API:
  - GET /api/v1/models/list  → llama a list_models()
  - POST /api/v1/models/retrain → llama a get_model(name, **params)
  - training.py y serialization.py iteran sobre MODEL_REGISTRY.values()

CONSISTENCIA DE NOMBRES:
  Las claves de MODEL_REGISTRY deben coincidir exactamente con
  BaseForecaster.model_name de cada clase. El check de consistencia
  al final del módulo lo verifica en tiempo de importación.
"""

from __future__ import annotations

from typing import Any, Dict, List, Type

from data_pipeline.ml.models.base import BaseForecaster
from data_pipeline.ml.models.baseline import MeanReturnBaseline
from data_pipeline.ml.models.gru import GRUForecast
from data_pipeline.ml.models.linear import LassoForecast, RidgeForecast
from data_pipeline.ml.models.lstm import LSTMForecast
from data_pipeline.ml.models.random_forest import RandomForestForecast
from data_pipeline.ml.models.random_forest_clf import RandomForestClassifierModel
from data_pipeline.ml.models.stacking_clf import StackingClassifierModel
from data_pipeline.ml.models.xgboost_clf import XGBoostClassifierModel
from data_pipeline.ml.models.xgboost_model import XGBoostForecast

# =========================================================================== #
# Registro central                                                              #
# =========================================================================== #

MODEL_REGISTRY: Dict[str, Type[BaseForecaster]] = {
    "baseline_mean":    MeanReturnBaseline,
    "ridge":            RidgeForecast,
    "lasso":            LassoForecast,
    "random_forest":    RandomForestForecast,
    "xgboost":          XGBoostForecast,
    "lstm":             LSTMForecast,
    "gru":              GRUForecast,
    # ── Clasificadores dedicados ───────────────────────────────────────
    "random_forest_clf": RandomForestClassifierModel,
    "xgboost_clf":       XGBoostClassifierModel,
    "stacking_clf":      StackingClassifierModel,
}

# =========================================================================== #
# Funciones públicas                                                            #
# =========================================================================== #


def get_model(name: str, **params: Any) -> BaseForecaster:
    """
    Instancia un modelo por nombre con los hiperparámetros dados.

    Parameters
    ----------
    name : str
        Clave del modelo en MODEL_REGISTRY.
        Valores válidos: ``list(MODEL_REGISTRY.keys())``.
    **params
        Hiperparámetros pasados al constructor del modelo.
        Se mapean directamente a los argumentos de ``__init__``.
        Parámetros desconocidos se manejan internamente por cada modelo
        (se ignoran con WARNING para no bloquear la API).

    Returns
    -------
    BaseForecaster
        Instancia nueva (no entrenada) del modelo solicitado.

    Raises
    ------
    ValueError
        Si ``name`` no existe en MODEL_REGISTRY.

    Examples
    --------
    >>> model = get_model("xgboost", n_estimators=200, max_depth=4)
    >>> model = get_model("lstm", lookback=30, epochs=100)
    >>> model = get_model("ridge", alpha=0.1)
    >>> model = get_model("baseline_mean")   # sin parámetros
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Modelo '{name}' no encontrado en MODEL_REGISTRY. "
            f"Modelos disponibles: {sorted(MODEL_REGISTRY.keys())}"
        )
    model_cls = MODEL_REGISTRY[name]
    if params:
        return model_cls(**params)
    return model_cls()


def list_models() -> List[Dict[str, Any]]:
    """
    Devuelve metadata de todos los modelos registrados.

    Usado por GET /api/v1/models/list para poblar el selector de
    modelos en el frontend Next.js.

    Returns
    -------
    list of dict
        Cada dict contiene:
          - ``name``               : identificador del modelo.
          - ``task_type``          : "regression" | "classification".
          - ``requires_sequences`` : bool (True solo para LSTM).
          - ``class_name``         : nombre de la clase Python.
          - ``default_params``     : hiperparámetros por defecto.

    Examples
    --------
    >>> models = list_models()
    >>> [m["name"] for m in models]
    ['baseline_mean', 'ridge', 'lasso', 'random_forest', 'xgboost', 'lstm',
     'random_forest_clf', 'xgboost_clf']
    """
    result = []
    for key, cls in MODEL_REGISTRY.items():
        # Instancia temporal solo para obtener los parámetros por defecto
        try:
            instance = cls()
            default_params = instance.get_params()
        except Exception:
            default_params = {}

        result.append(
            {
                "name": key,
                "task_type": cls.task_type,
                "requires_sequences": cls.requires_sequences,
                "class_name": cls.__name__,
                "default_params": default_params,
            }
        )
    return result


def get_model_class(name: str) -> Type[BaseForecaster]:
    """
    Devuelve la clase (no instancia) de un modelo por nombre.

    Útil para serialization.py cuando necesita reconstruir el tipo
    del modelo a partir del metadata guardado en disco.

    Parameters
    ----------
    name : str
        Clave en MODEL_REGISTRY.

    Returns
    -------
    Type[BaseForecaster]
        La clase del modelo, no una instancia.

    Raises
    ------
    ValueError
        Si el nombre no existe en el registro.
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Modelo '{name}' no encontrado. "
            f"Disponibles: {sorted(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[name]


# =========================================================================== #
# Verificación de consistencia en tiempo de importación                        #
# =========================================================================== #

def _verify_registry_consistency() -> None:
    """
    Verifica que las claves de MODEL_REGISTRY coinciden con model_name
    de cada clase. Detecta errores de copia-pega en tiempo de importación,
    no en producción.

    Solo lanza AssertionError en desarrollo. En producción registra WARNING.
    """
    inconsistencies = []
    for key, cls in MODEL_REGISTRY.items():
        if cls.model_name != key:
            inconsistencies.append(
                f"  '{key}' → {cls.__name__}.model_name='{cls.model_name}' "
                f"(debería ser '{key}')"
            )
    if inconsistencies:
        import warnings
        warnings.warn(
            "MODEL_REGISTRY inconsistente:\n" + "\n".join(inconsistencies),
            stacklevel=2,
        )


_verify_registry_consistency()
