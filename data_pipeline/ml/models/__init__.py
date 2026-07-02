"""
data_pipeline/ml/models
=======================
Paquete de modelos predictivos para la Plataforma de Análisis S&P500.

Exporta directamente las clases más utilizadas y el registro central
para que el resto del proyecto pueda importar con rutas cortas:

    from data_pipeline.ml.models import get_model, list_models
    from data_pipeline.ml.models import XGBoostForecast, LSTMForecast
"""

from data_pipeline.ml.models.base import BaseForecaster
from data_pipeline.ml.models.baseline import MeanReturnBaseline
from data_pipeline.ml.models.linear import LassoForecast, RidgeForecast
from data_pipeline.ml.models.lstm import LSTMForecast
from data_pipeline.ml.models.random_forest import RandomForestForecast
from data_pipeline.ml.models.registry import MODEL_REGISTRY, get_model, list_models
from data_pipeline.ml.models.xgboost_model import XGBoostForecast

__all__ = [
    # Clase base
    "BaseForecaster",
    # Modelos concretos
    "MeanReturnBaseline",
    "RidgeForecast",
    "LassoForecast",
    "RandomForestForecast",
    "XGBoostForecast",
    "LSTMForecast",
    # Registro
    "MODEL_REGISTRY",
    "get_model",
    "list_models",
]
