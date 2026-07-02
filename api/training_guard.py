"""api/training_guard.py — Feature flag para deshabilitar entrenamiento en producción."""
from __future__ import annotations

import os

from fastapi import HTTPException

_DISABLED_MSG = (
    "El entrenamiento de modelos está temporalmente deshabilitado por límites de "
    "capacidad de este proyecto. Los modelos se entrenan periódicamente "
    "de forma offline. Realiza tu petición de entrenamiento, se agregará a la cola y"
    "se procesará en el siguiente ciclo de entrenamiento, será usted notificado. "
)


def training_enabled() -> bool:
    return os.getenv("TRAINING_ENABLED", "true").strip().lower() in ("true", "1", "yes")


def require_training_enabled() -> None:
    """Lanza HTTP 503 si TRAINING_ENABLED != true. Llamar al inicio del endpoint."""
    if not training_enabled():
        raise HTTPException(status_code=503, detail=_DISABLED_MSG)
