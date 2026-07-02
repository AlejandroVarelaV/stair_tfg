"""
Excepciones personalizadas para el módulo ML Contract Layer.
"""


class HorizonTooLargeError(Exception):
    """
    Se lanza cuando el horizonte de predicción supera el límite
    máximo permitido (252 días de trading).

    Los modelos ML sobre retornos financieros no tienen capacidad
    predictiva fiable más allá de ~63 días de trading. Una
    predicción a este horizonte es esencialmente ruido estadístico.
    """


class DataInsufficientError(Exception):
    """
    Se lanza cuando no hay suficientes datos para construir
    la matriz de features con las condiciones solicitadas.
    """


class UnsupportedModelError(Exception):
    """
    Se lanza cuando se solicita un model_type no soportado.
    """


class UnsupportedGranularityError(Exception):
    """
    Se lanza cuando se solicita una granularidad no soportada.
    """


class FeatureColumnNotFoundError(Exception):
    """
    Se lanza cuando una columna de feature solicitada no existe
    en el DataFrame cargado desde la base de datos.
    """
