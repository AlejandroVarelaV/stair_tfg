"""
data_pipeline/ml/optuna_studies.py
=====================================
Wrapper para crear y recuperar estudios Optuna con persistencia PostgreSQL.

DISEÑO:
  - Un estudio por combo (model_name, granularity, horizon, task_type).
  - Idempotente: load_if_exists=True acumula trials entre sesiones.
  - Storage: RDBStorage en schema optuna_studies de market_data.
  - Sampler: TPESampler con seed=42 para reproducibilidad.
  - Pruner: HyperbandPruner para eliminar trials malos temprano.

NOMENCLATURA:
  study_name = "{model_name}_{granularity}_{horizon}d_{task_type}"
  Ejemplo:    "xgboost_daily_5d_regression"
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def get_or_create_study(
    model_name: str,
    granularity: str,
    horizon: int,
    task_type: str,
    db_url: str,
) -> "optuna.Study":
    """
    Crea o recupera un estudio Optuna para el combo dado.

    Idempotente: si el estudio ya existe en la BD, lo devuelve con todos
    sus trials previos. Esto permite continuar una optimización interrumpida
    o añadir más trials a un estudio completado.

    Parameters
    ----------
    model_name : str
        Nombre del modelo. E.g. "xgboost", "random_forest_clf".
    granularity : str
        "daily" | "weekly" | "monthly".
    horizon : int
        Horizonte en períodos. E.g. 1, 5, 21.
    task_type : str
        "regression" | "classification".
    db_url : str
        SQLAlchemy connection string al server PostgreSQL.
        El schema optuna_studies debe existir (migración 019).

    Returns
    -------
    optuna.Study
        Estudio Optuna listo para ejecutar trials.
        direction="maximize" (Sharpe se maximiza).

    Raises
    ------
    ImportError
        Si optuna no está instalado.
    """
    import optuna  # noqa: PLC0415
    from optuna.pruners import HyperbandPruner  # noqa: PLC0415
    from optuna.samplers import TPESampler  # noqa: PLC0415
    from optuna.storages import RDBStorage  # noqa: PLC0415

    study_name = f"{model_name}_{granularity}_{horizon}d_{task_type}"

    # Apuntar el storage al schema optuna_studies vía search_path.
    # El parámetro options=-c search_path=optuna_studies hace que las tablas
    # internas de Optuna se creen en ese schema en lugar de en public.
    storage_url = f"{db_url}?options=-c%20search_path%3Doptuna_studies"
    storage = RDBStorage(url=storage_url)

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        sampler=TPESampler(seed=42),
        pruner=HyperbandPruner(),
        load_if_exists=True,
    )

    n_trials_done = len(study.trials)
    logger.info(
        "Estudio Optuna '%s': %d trials previos, direction=%s.",
        study_name,
        n_trials_done,
        study.direction.name,
    )
    return study


def get_study_name(
    model_name: str,
    granularity: str,
    horizon: int,
    task_type: str,
) -> str:
    """Devuelve el nombre canónico de un estudio sin crear conexión a BD."""
    return f"{model_name}_{granularity}_{horizon}d_{task_type}"


def get_best_params_from_study(
    model_name: str,
    granularity: str,
    horizon: int,
    task_type: str,
    db_url: str,
) -> Optional[dict]:
    """
    Recupera los mejores hiperparámetros de un estudio existente.

    Devuelve None si el estudio no existe o no tiene trials completados.
    Útil para el script de retraining masivo: si hay estudio previo, usar
    sus mejores params; si no, usar defaults del modelo.

    Returns
    -------
    dict or None
        Mejores parámetros según el valor Sharpe del best trial.
    """
    try:
        import optuna  # noqa: PLC0415
        from optuna.storages import RDBStorage  # noqa: PLC0415

        study_name = get_study_name(model_name, granularity, horizon, task_type)
        storage_url = f"{db_url}?options=-c%20search_path%3Doptuna_studies"
        storage = RDBStorage(url=storage_url)

        study = optuna.load_study(study_name=study_name, storage=storage)

        if not study.trials:
            return None

        completed = [t for t in study.trials if t.state.name == "COMPLETE"]
        if not completed:
            return None

        return study.best_params

    except Exception as exc:
        logger.warning(
            "No se pudo recuperar best_params del estudio '%s_%s_%dd_%s': %s",
            model_name, granularity, horizon, task_type, exc,
        )
        return None
