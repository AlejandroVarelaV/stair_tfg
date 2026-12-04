"""
data_pipeline/ml/run_optuna_study.py
========================================
Núcleo compartido para ejecutar un estudio Optuna real (RF/XGBoost,
regresión/clasificación) sobre un combo (model_name, granularity, horizon,
task_type) y calcular el Deflated Sharpe Ratio (DSR) al cierre.

USADO POR: scripts/run_job_worker.py::handle_optimize (cola `jobs`, Fase 3).

NO USADO POR api/routers/optimization.py::_run_optimize_job — ese endpoint
mantiene su propia orquestación (ThreadPoolExecutor + optuna_jobs, progreso
en vivo vía polling, cancelación cooperativa) sin cambios. Ambos comparten
los mismos objectives (optuna_objectives.py) y el mismo estudio persistido
en optuna_studies (RDBStorage), pero no comparten código de orquestación:
esa lógica está entrelazada con la tabla optuna_jobs y el ciclo de vida del
executor, y refactorizarla habría arriesgado una regresión en un endpoint
ya probado sin necesidad — esta función solo extrae la parte que SÍ es
común: cargar datos, correr el estudio y calcular DSR.

DSR (OPT-04): misma fórmula que data_pipeline/ml/hpo.py usa para
model_runs.optuna_dsr — deflated_sharpe_ratio(sr_obs, T, skew, kurtosis,
n_trials, sr_std_across_trials), definida en metrics_sharpe.py. Los
insumos (returns_skew/returns_kurt/n_val_observations por trial) los
registran ahora los objectives de optuna_objectives.py vía
trial.set_user_attr(...) (antes no se registraban — ver recon de Fase 0).

CONVENCIÓN DE UNIDADES Y SOLAPAMIENTO (corregido — recon confirmó DSR
saturado a 1.0 antes de este fix, ver conversación/auditoría):
  deflated_sharpe_ratio() espera sr_obs y sr_std_across_trials POR PERÍODO
  (no anualizados) y T = observaciones IID. La conversión (sr_obs y sr_std
  divididos por sqrt(periods_per_year), T corregido a T_efectivo =
  n_val_observations // horizon) vive en el núcleo compartido
  metrics_sharpe.dsr_from_annualized(), usado también por hpo.py — ambos
  módulos delegan ahí para no poder volver a divergir en unidades/T (bug
  histórico: hpo.py pasaba unidades anualizadas y T crudo directamente a
  deflated_sharpe_ratio, saturando su DSR a ~1.0).

DSR SOBRE TRIALS DE LA SESIÓN, NO DEL ESTUDIO (ronda de arreglos Fase 3):
  Como los estudios ahora son por-usuario (user_id) y acumulan trials
  entre invocaciones sucesivas del mismo usuario (idempotente, igual que
  antes), study.best_trial puede pertenecer a una sesión anterior. El DSR
  se calcula sobre el subconjunto de trials AÑADIDOS EN ESTA LLAMADA
  (all_trials[n_trials_before:]) — sr_obs, skew, kurtosis y T salen del
  mejor trial DE ESA SESIÓN, y n_trials (para la penalización por
  selección múltiple) es el conteo de trials válidos de esa sesión, no el
  acumulado del estudio. best_params/sharpe_is siguen reflejando el mejor
  histórico del estudio (lo que se desplegaría), que puede diferir del
  trial usado para el DSR — son preguntas distintas: "¿qué hiperparámetros
  uso?" vs "¿cuánta confianza estadística tiene lo que ESTA búsqueda
  encontró?".
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


def run_optuna_study(
    model_name: str,
    granularity: str,
    horizon: int,
    task_type: str,
    n_trials: int,
    db_url: str,
    ticker: str = "SPY",
    user_id: Optional[int] = None,
    on_trial: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """
    Ejecuta (o continúa) un estudio Optuna persistido y calcula el DSR.

    Parameters
    ----------
    model_name : str
        Debe estar soportado por optuna_objectives.get_objective
        (xgboost, xgboost_clf, random_forest, random_forest_clf).
    granularity, horizon, task_type : ver optuna_studies.get_or_create_study.
    n_trials : int
        Trials a añadir en esta invocación (se suman a los ya persistidos).
    db_url : str
        Connection string SQLAlchemy hacia PostgreSQL.
    ticker : str
        Activo sobre el que se cargan features. Default "SPY".
    user_id : int, opcional
        Aísla el estudio Optuna por usuario ("{...}_u{user_id}", parte de
        cero). None (default) usa el estudio global sin sufijo — no se usa
        en la práctica desde el worker (que siempre pasa el owner_user_id
        del job), pero se mantiene el default para no romper otros
        llamadores hipotéticos de esta función.
    on_trial : callable opcional
        Invocado tras cada trial completado (p.ej. para heartbeat de un job).

    Returns
    -------
    dict
        best_params, study_name, n_trials (añadidos en esta llamada),
        sharpe_is (Sharpe anualizado del mejor trial DE TODO EL ESTUDIO,
        sin deflactar — el mejor candidato a desplegar), dsr (Deflated
        Sharpe Ratio calculado SOLO sobre los trials de ESTA sesión, ver
        docstring del módulo; None si esta sesión no tiene suficientes
        trials válidos o faltan estadísticos), dsr_n_trials (cuántos
        trials de esta sesión entraron en el cálculo del DSR),
        n_trials_total_in_study, sr_obs_session/sr_std_annualized/skew/
        kurt/t_obs (inputs agregados del DSR, dsr_inputs migración 036;
        None si dsr es None). sr_obs_session es el input real usado por
        dsr_from_annualized — distinto de sharpe_is.

    Raises
    ------
    ValueError
        Si `model_name` no tiene objective Optuna registrado (propagada
        desde get_objective — el llamador debe marcar el job como failed).
    """
    from data_pipeline.ml.optuna_objectives import get_objective
    from data_pipeline.ml.optuna_studies import get_or_create_study
    from data_pipeline.ml.ml_contract import load_feature_matrix
    from data_pipeline.ml.metrics_sharpe import _ANNUALIZATION_BY_GRANULARITY, dsr_from_annualized
    import optuna

    # Falla rápido (sin tocar la BD de features) si el modelo no es optimizable.
    objective_fn = get_objective(model_name)

    X, y, _dates = load_feature_matrix(
        db_url=db_url,
        ticker=ticker,
        granularity=granularity,
        horizon=horizon,
    )

    study = get_or_create_study(
        model_name=model_name,
        granularity=granularity,
        horizon=horizon,
        task_type=task_type,
        db_url=db_url,
        user_id=user_id,
    )

    annualization_factor = _ANNUALIZATION_BY_GRANULARITY[granularity]
    n_trials_before = len(study.trials)

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    callbacks = None
    if on_trial is not None:
        def _cb(_study: Any, _trial: Any) -> None:
            on_trial()
        callbacks = [_cb]

    study.optimize(
        lambda trial: objective_fn(trial, X, y, horizon, annualization_factor),
        n_trials=n_trials,
        callbacks=callbacks,
        show_progress_bar=False,
    )

    all_trials = study.trials
    n_trials_total_in_study = len(all_trials)
    n_trials_this_run = n_trials_total_in_study - n_trials_before

    best_params = dict(study.best_params)
    sharpe_is = float(study.best_value)

    dsr: Optional[float] = None
    t_effective: Optional[int] = None
    dsr_method: Optional[str] = None
    dsr_n_trials: int = 0
    # Inputs agregados del DSR (dsr_inputs, migración 036) — se rellenan
    # solo si dsr_n_trials >= 2 (ver bloque siguiente). sr_obs_session es
    # DISTINTO de sharpe_is: sharpe_is es el mejor de TODO el estudio
    # acumulado, sr_obs_session es el mejor SOLO de esta sesión (el que
    # realmente entra en dsr_from_annualized).
    sr_obs_session: Optional[float] = None
    sr_std_annualized: Optional[float] = None
    skew: Optional[float] = None
    kurt: Optional[float] = None
    t_obs: Optional[int] = None
    # periods_per_year (real, por granularidad+horizonte) — NO 252 fijo.
    periods_per_year = annualization_factor / float(horizon)

    # DSR calculado SOLO sobre los trials de ESTA sesión (los añadidos por
    # esta llamada a study.optimize(), no el acumulado histórico del
    # estudio) — así la penalización por selección múltiple (n_trials en
    # deflated_sharpe_ratio) corresponde exactamente a cuántos candidatos
    # se probaron en ESTA búsqueda, y sr_obs/skew/kurt/T salen del MISMO
    # trial (el mejor de la sesión), no de una mezcla del mejor histórico
    # con estadísticos de otro trial.
    session_trials = all_trials[n_trials_before:]
    session_trial_values = [t for t in session_trials if t.value is not None]
    dsr_n_trials = len(session_trial_values)

    if dsr_n_trials >= 2:
        session_best_trial = max(session_trial_values, key=lambda t: t.value)
        sr_obs_session = float(session_best_trial.value)
        sr_values_session = [t.value for t in session_trial_values]
        # Sharpes anualizados (misma escala que sr_obs_session).
        sr_std_annualized = float(np.std(sr_values_session))
        skew = float(session_best_trial.user_attrs.get("returns_skew", 0.0))
        kurt = float(session_best_trial.user_attrs.get("returns_kurt", 3.0))
        t_obs = int(session_best_trial.user_attrs.get("n_val_observations", 0))

        # T_efectivo (T // horizon) y conversión per-period: delegadas al
        # núcleo compartido dsr_from_annualized (metrics_sharpe.py) — misma
        # lógica que usa hpo.py, para que ambos no puedan volver a divergir.
        t_effective = t_obs // horizon

        try:
            dsr = dsr_from_annualized(
                sr_obs_annualized=sr_obs_session,
                sr_std_across_trials_annualized=sr_std_annualized,
                skewness=skew,
                kurtosis=kurt,
                t_obs=t_obs,
                horizon=horizon,
                periods_per_year=periods_per_year,
                n_trials=dsr_n_trials,
            )
            if dsr is not None:
                dsr_method = "per_period_Teff=T//h_session_only"
        except Exception as exc:
            logger.warning("DSR cálculo fallido para estudio '%s': %s", study.study_name, exc)

        if dsr is None:
            logger.info(
                "DSR no calculado para '%s': sr_std=%.6f, t_effective=%s "
                "(user_attrs ausentes en el mejor trial de la sesión, o "
                "T_efectivo < 2 tras la corrección de solapamiento).",
                study.study_name, sr_std_annualized, t_effective,
            )
    else:
        logger.info(
            "DSR no calculado para '%s': solo %d trial(s) válido(s) en esta "
            "sesión (mínimo 2 para estimar sr_std_across_trials).",
            study.study_name, dsr_n_trials,
        )

    logger.info(
        "Estudio '%s': +%d trials (total=%d). sharpe_is=%.4f, dsr=%s "
        "(t_effective=%s, periods_per_year=%s, dsr_n_trials=%d). best_params=%s",
        study.study_name, n_trials_this_run, n_trials_total_in_study,
        sharpe_is, f"{dsr:.4f}" if dsr is not None else "None",
        t_effective, periods_per_year, dsr_n_trials, best_params,
    )

    return {
        "best_params": best_params,
        "study_name": study.study_name,
        "n_trials": n_trials_this_run,
        "sharpe_is": sharpe_is,
        "dsr": dsr,
        "dsr_method": dsr_method,
        "dsr_n_trials": dsr_n_trials,
        "t_effective": t_effective,
        "periods_per_year": periods_per_year,
        "n_trials_total_in_study": n_trials_total_in_study,
        # Inputs agregados del DSR (dsr_inputs, migración 036), solo si
        # dsr is not None. sr_obs_session (no sharpe_is) es el input real.
        "sr_obs_session": sr_obs_session,
        "sr_std_annualized": sr_std_annualized,
        "skew": skew,
        "kurt": kurt,
        "t_obs": t_obs,
    }
