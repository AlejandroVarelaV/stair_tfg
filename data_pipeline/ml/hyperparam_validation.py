"""
data_pipeline/ml/hyperparam_validation.py
===========================================
Validación de hiperparámetros para retrain CASO A (manual, sin Optuna previo).

ALCANCE: solo los modelos que Optuna sabe optimizar — xgboost, xgboost_clf,
random_forest, random_forest_clf (ver data_pipeline/ml/optuna_objectives.py).
Ridge/Lasso/LSTM/GRU/stacking_clf quedan fuera de esta versión.

FUENTE DE LOS RANGOS:
  Los rangos válidos se DERIVAN en tiempo de import de los propios
  trial.suggest_*() de optuna_objectives.py (_suggest_xgb_params /
  _suggest_rf_params), vía un objeto "trial" de solo-registro que no
  ejecuta ningún estudio real. Así la whitelist y los límites nunca
  pueden desincronizarse de los espacios que usa Optuna — no hay dos
  copias del mismo rango en el repo.

POLÍTICA: rechazo explícito, nunca capado en silencio.
  - Param fuera de rango       → ValueError citando el rango válido.
  - Param no reconocido        → ValueError "no es configurable".
  - Tipo incorrecto (float/int)→ ValueError explícito.
  - Modelo fuera de alcance    → ValueError explícito.

Función pura (sin efectos secundarios, sin acceso a BD/red) para poder
llamarse tanto desde el worker (scripts/run_job_worker.py) como, en el
futuro, desde un endpoint FastAPI que dé feedback inmediato al usuario.
"""

from __future__ import annotations

from typing import Any, Dict

# Modelos con retrain manual soportado en esta versión — deben coincidir
# exactamente con las claves de OBJECTIVE_REGISTRY (mismo alcance que Optuna).
MANUAL_RETRAIN_MODELS = ("xgboost", "xgboost_clf", "random_forest", "random_forest_clf")


class _RangeRecorderTrial:
    """
    Sustituto de optuna.Trial que registra los argumentos de cada
    suggest_*() en vez de muestrear un valor real. Se le pasa a
    _suggest_xgb_params/_suggest_rf_params para extraer su espacio de
    búsqueda sin depender de una copia manual de los rangos.
    """

    def __init__(self) -> None:
        self.specs: Dict[str, Dict[str, Any]] = {}

    def suggest_int(self, name: str, low: int, high: int, *, step: int = 1, log: bool = False) -> int:
        self.specs[name] = {"type": int, "low": low, "high": high}
        return low

    def suggest_float(self, name: str, low: float, high: float, *, step: float = None, log: bool = False) -> float:
        self.specs[name] = {"type": float, "low": low, "high": high}
        return low


def _param_specs(model_name: str) -> Dict[str, Dict[str, Any]]:
    """Espacio de hiperparámetros válido para `model_name`, derivado de optuna_objectives.py."""
    from data_pipeline.ml.optuna_objectives import _suggest_rf_params, _suggest_xgb_params  # noqa: PLC0415

    recorder = _RangeRecorderTrial()
    if model_name in ("xgboost", "xgboost_clf"):
        _suggest_xgb_params(recorder)
    elif model_name in ("random_forest", "random_forest_clf"):
        _suggest_rf_params(recorder)
    else:
        raise ValueError(f"'{model_name}' no tiene espacio de hiperparámetros definido.")
    return recorder.specs


def validate_hyperparams(model_name: str, task_type: str, hyperparams: Dict[str, Any]) -> None:
    """
    Valida `hyperparams` para un retrain manual (caso A) de `model_name`.

    Raises
    ------
    ValueError
        Con mensaje explícito citando el rango/tipo esperado, si:
          - `model_name` no admite retrain manual en esta versión.
          - `task_type` no coincide con el task_type fijo del modelo.
          - `hyperparams` no es un dict.
          - algún parámetro no está en el espacio Optuna del modelo
            ("no es configurable").
          - algún parámetro está fuera de rango.
          - algún parámetro tiene un tipo incorrecto (p.ej. float donde
            se espera int).
    """
    from data_pipeline.ml.models.registry import get_model_class  # noqa: PLC0415

    if model_name not in MANUAL_RETRAIN_MODELS:
        raise ValueError(
            f"modelo '{model_name}' no admite retrain con hiperparámetros manuales "
            f"en esta versión. Modelos soportados: {list(MANUAL_RETRAIN_MODELS)}."
        )

    expected_task_type = get_model_class(model_name).task_type
    if task_type != expected_task_type:
        raise ValueError(
            f"task_type='{task_type}' no coincide con el task_type de '{model_name}' "
            f"(debe ser '{expected_task_type}')."
        )

    if not isinstance(hyperparams, dict):
        raise ValueError(
            f"'hyperparams' debe ser un objeto/dict de nombre→valor (recibido: {type(hyperparams).__name__})."
        )

    specs = _param_specs(model_name)

    for name, value in hyperparams.items():
        if name not in specs:
            raise ValueError(
                f"hiperparámetro '{name}' no es configurable para {model_name}. "
                f"Configurables: {sorted(specs.keys())}."
            )

        spec = specs[name]
        expected_type = spec["type"]

        # bool es subclase de int en Python — nunca es un valor numérico válido aquí.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"hiperparámetro '{name}' debe ser numérico ({expected_type.__name__}), "
                f"recibido: {value!r} ({type(value).__name__})."
            )

        if expected_type is int and not isinstance(value, int):
            raise ValueError(
                f"hiperparámetro '{name}' debe ser int (recibido {type(value).__name__}: {value!r})."
            )

        low, high = spec["low"], spec["high"]
        if not (low <= value <= high):
            raise ValueError(
                f"hiperparámetro '{name}' debe estar entre {low} y {high} (recibido: {value})."
            )
