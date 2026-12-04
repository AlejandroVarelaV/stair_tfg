"""
data_pipeline/ml/hpo.py
=========================
Optimización bayesiana de hiperparámetros con Optuna (TPE sampler).

Soporta: random_forest, random_forest_clf, xgboost, xgboost_clf, ridge, lasso.

PRINCIPIO DE AISLAMIENTO (OPT-01 CORREGIDO):
  optimize_hyperparams() recibe SOLO X_ext_train del fold externo actual.
  Nunca se le pasa el dataset completo. El llamador (training.py) es el
  responsable de invocar esta función DENTRO del bucle walk-forward, después
  de la imputación fold-aware, con el slice de entrenamiento correcto.

MÉTRICA DE OPTIMIZACIÓN (OPT-02 CORREGIDO):
  Sharpe OOS vía sharpe_from_predictions() para regresión Y clasificación.
  Alineada con el objetivo económico del sistema.

GAP CORRECTO (OPT-03 CORREGIDO):
  TimeSeriesSplit(n_splits=3, gap=horizon) — el gap elimina el solapamiento
  de targets entre train y val cuando horizon > 1.

ESCALADO INTERNO PARA RIDGE/LASSO (OPT-05 CORREGIDO):
  El objetivo interno fittea un StandardScaler sobre X_int_train de cada
  split interno, excluyendo columnas _available. Reproduce exactamente la
  transformación que producción aplica en cada fold externo.

DEFLATED SHARPE RATIO (OPT-04):
  Al cierre del estudio, se calcula DSR = PSR(E[max_SR]) usando n_trials
  y std del Sharpe entre todos los trials. Se devuelve en la clave "_hpo_dsr"
  del dict retornado. El llamador debe eliminar las claves "_*" antes de
  pasar los parámetros a model.set_params().

MODELO FINAL vs MÉTRICAS OOS:
  optimize_hyperparams() es llamada DOS VECES desde training.py:
  1. Por cada fold externo (nested CV) → best_hp_i para los fold models.
     Las métricas OOS se calculan sobre estas predicciones.
  2. Una vez sobre X completo tras el walk-forward → HP del modelo final.
     Este segundo llamado NO modifica las métricas OOS ya calculadas.

DISEÑO DE AISLAMIENTO:
  hpo.py no importa training.py ni serialization.py para evitar dependencias
  circulares. Solo conoce los modelos y el contrato sklearn.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Modelos soportados (los demás retornan defaults sin HPO) ───────────── #
_HPO_SUPPORTED: frozenset = frozenset({
    "random_forest", "random_forest_clf", "xgboost", "xgboost_clf",
    "ridge", "lasso",
    "lstm", "gru",
})

# Redes neuronales — usan variante holdout 80/20 en lugar de TimeSeriesSplit.
_NETWORK_MODELS: frozenset = frozenset({"lstm", "gru"})

# Mínimas muestras de entrenamiento para ejecutar HPO.
_MIN_SAMPLES_FOR_HPO: int = 60

# Parámetros fijos para trials de redes: mismos que producción para convergencia real.
# No van en el espacio de búsqueda de Optuna — los gestiona el early stopping interno.
_NETWORK_TRIAL_EPOCHS: int = 50
_NETWORK_TRIAL_PATIENCE: int = 10


# ---------------------------------------------------------------------------
# Espacio de parámetros
# ---------------------------------------------------------------------------


def _suggest_rf_params(trial: Any) -> Dict[str, Any]:
    """Espacio de búsqueda para Random Forest (regresión y clasificación)."""
    return {
        "n_estimators":      trial.suggest_int("n_estimators", 50, 500),
        "max_depth":         trial.suggest_int("max_depth", 3, 20),
        "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 1, 30),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 30),
        "max_features":      trial.suggest_float("max_features", 0.1, 1.0),
    }


def _suggest_xgb_params(trial: Any) -> Dict[str, Any]:
    """Espacio de búsqueda para XGBoost (regresión y clasificación)."""
    return {
        "n_estimators":    trial.suggest_int("n_estimators", 50, 500),
        "max_depth":       trial.suggest_int("max_depth", 2, 8),
        "learning_rate":   trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample":       trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha":       trial.suggest_float("reg_alpha", 0.0, 2.0),
        "reg_lambda":      trial.suggest_float("reg_lambda", 0.0, 5.0),
        "gamma":           trial.suggest_float("gamma", 0.0, 1.0),
    }


def _suggest_ridge_params(trial: Any) -> Dict[str, Any]:
    """Espacio de búsqueda para Ridge (regresión)."""
    return {"alpha": trial.suggest_float("alpha", 1e-3, 1e2, log=True)}


def _suggest_lasso_params(trial: Any) -> Dict[str, Any]:
    """Espacio de búsqueda para Lasso (regresión)."""
    return {"alpha": trial.suggest_float("alpha", 1e-4, 1e-1, log=True)}


def _suggest_lstm_params(trial: Any) -> Dict[str, Any]:
    """Espacio de búsqueda para LSTM. No incluye epochs/patience (gestionados por early stopping)."""
    return {
        "lookback":    trial.suggest_int("lookback", 10, 40),
        "hidden_size": trial.suggest_int("hidden_size", 32, 128),
        "num_layers":  trial.suggest_int("num_layers", 1, 3),
        "dropout":     trial.suggest_float("dropout", 0.0, 0.5),
        "lr":          trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "batch_size":  trial.suggest_categorical("batch_size", [16, 32, 64]),
    }


def _suggest_gru_params(trial: Any) -> Dict[str, Any]:
    """Espacio de búsqueda para GRU. Idéntico a LSTM (misma arquitectura comparada)."""
    return {
        "lookback":    trial.suggest_int("lookback", 10, 40),
        "hidden_size": trial.suggest_int("hidden_size", 32, 128),
        "num_layers":  trial.suggest_int("num_layers", 1, 3),
        "dropout":     trial.suggest_float("dropout", 0.0, 0.5),
        "lr":          trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "batch_size":  trial.suggest_categorical("batch_size", [16, 32, 64]),
    }


def _suggest_params(trial: Any, model_name: str) -> Dict[str, Any]:
    if "random_forest" in model_name:
        return _suggest_rf_params(trial)
    if model_name == "ridge":
        return _suggest_ridge_params(trial)
    if model_name == "lasso":
        return _suggest_lasso_params(trial)
    if model_name == "lstm":
        return _suggest_lstm_params(trial)
    if model_name == "gru":
        return _suggest_gru_params(trial)
    return _suggest_xgb_params(trial)


# ---------------------------------------------------------------------------
# Instanciación de modelos por nombre
# ---------------------------------------------------------------------------


def _make_model_instance(model_name: str, params: Dict[str, Any]) -> Any:
    """
    Crea una instancia fresca del modelo con los parámetros dados.

    Importación deferida para evitar dependencias circulares.
    """
    if model_name == "random_forest":
        from data_pipeline.ml.models.random_forest import RandomForestForecast  # noqa: PLC0415
        return RandomForestForecast(**params)
    if model_name == "random_forest_clf":
        from data_pipeline.ml.models.random_forest_clf import RandomForestClassifierModel  # noqa: PLC0415
        return RandomForestClassifierModel(**params)
    if model_name == "xgboost":
        from data_pipeline.ml.models.xgboost_model import XGBoostForecast  # noqa: PLC0415
        return XGBoostForecast(**params)
    if model_name == "xgboost_clf":
        from data_pipeline.ml.models.xgboost_clf import XGBoostClassifierModel  # noqa: PLC0415
        return XGBoostClassifierModel(**params)
    if model_name == "ridge":
        from data_pipeline.ml.models.linear import RidgeForecast  # noqa: PLC0415
        return RidgeForecast(**params)
    if model_name == "lasso":
        from data_pipeline.ml.models.linear import LassoForecast  # noqa: PLC0415
        return LassoForecast(**params)
    if model_name == "lstm":
        from data_pipeline.ml.models.lstm import LSTMForecast  # noqa: PLC0415
        return LSTMForecast(
            **params,
            epochs=_NETWORK_TRIAL_EPOCHS,
            patience=_NETWORK_TRIAL_PATIENCE,
        )
    if model_name == "gru":
        from data_pipeline.ml.models.gru import GRUForecast  # noqa: PLC0415
        return GRUForecast(
            **params,
            epochs=_NETWORK_TRIAL_EPOCHS,
            patience=_NETWORK_TRIAL_PATIENCE,
        )
    raise ValueError(f"Modelo '{model_name}' no soportado en HPO.")


# ---------------------------------------------------------------------------
# Escalado interno para ridge/lasso (OPT-05)
# ---------------------------------------------------------------------------


def _apply_internal_scaling(
    X_tr: pd.DataFrame,
    X_val: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Aplica StandardScaler a X_tr y X_val dentro del objetivo HPO.

    Excluye columnas _available (banderas binarias) para preservar su
    semántica {0.0, 1.0}. Espejo exacto de _apply_fold_scaling() en training.py.

    El scaler se fittea SOLO sobre X_tr — cero leakage desde X_val.
    """
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415

    value_cols = [c for c in X_tr.columns if not c.endswith("_available")]
    if not value_cols:
        return X_tr, X_val

    scaler = StandardScaler()
    X_tr = X_tr.copy()
    X_val = X_val.copy()
    X_tr[value_cols] = scaler.fit_transform(X_tr[value_cols].values.astype(float))
    X_val[value_cols] = scaler.transform(X_val[value_cols].values.astype(float))
    return X_tr, X_val


# ---------------------------------------------------------------------------
# Función pública
# ---------------------------------------------------------------------------


def optimize_hyperparams(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    horizon: int,
    task_type: str,
    n_trials: int = 50,
    annualization_factor: float = 252.0,
) -> Dict[str, Any]:
    """
    Optimiza hiperparámetros usando Optuna con TPE sampler y TimeSeriesSplit.

    INVARIANTE DE AISLAMIENTO (OPT-01):
      X_train debe ser SOLO el slice del fold externo de entrenamiento.
      Nunca el dataset completo. training.py garantiza esto llamando esta
      función dentro del bucle walk-forward, después de _apply_fold_imputation.

    Parámetros a optimizar
    ----------------------
    Random Forest (random_forest / random_forest_clf):
      n_estimators [50, 500], max_depth [3, 20], min_samples_leaf [1, 30],
      min_samples_split [2, 30], max_features [0.1, 1.0].

    XGBoost (xgboost / xgboost_clf):
      n_estimators [50, 500], max_depth [2, 8],
      learning_rate [0.01, 0.3] (log scale),
      subsample [0.5, 1.0], colsample_bytree [0.5, 1.0],
      reg_alpha [0, 2], reg_lambda [0, 5], gamma [0, 1].

    Ridge: alpha [1e-3, 1e2] (log scale).
    Lasso: alpha [1e-4, 1e-1] (log scale).

    Métrica de optimización (OPT-02)
    ---------------------------------
    Sharpe OOS (sharpe_from_predictions) para regresión y clasificación.
    Alineado con el objetivo económico del sistema.

    Validación interna (OPT-03)
    ---------------------------
    TimeSeriesSplit(n_splits=3, gap=horizon) sobre X_train.

    Escalado interno ridge/lasso (OPT-05)
    -------------------------------------
    El objetivo aplica StandardScaler fitteado en X_int_train para que
    el alpha óptimo sea coherente con el que producción usará.

    Parameters
    ----------
    model_name : str
        Nombre del modelo. Debe estar en _HPO_SUPPORTED.
    X_train : pd.DataFrame
        Features del fold externo de entrenamiento (ya imputadas).
        NUNCA el dataset completo: OPT-01.
    y_train : pd.Series
        Target correspondiente a X_train.
    horizon : int
        Horizonte de la predicción. Determina el gap del CV interno
        y la anualización del Sharpe.
    task_type : str
        "regression" o "classification".
    n_trials : int
        Número de trials Optuna. Default 50.

    Returns
    -------
    dict
        Mejores hiperparámetros encontrados. Claves con prefijo "_" son
        metadatos internos (deben eliminarse antes de model.set_params()):
          "_hpo_dsr"  : Deflated Sharpe Ratio del estudio (float o None).
          "_hpo_sr"   : Sharpe del mejor trial (in-sample del estudio).
          "_hpo_n_trials" : Número de trials completados.
          "_hpo_sr_std", "_hpo_skew", "_hpo_kurt", "_hpo_t_obs" : inputs
            agregados del DSR (dsr_inputs, migración 036) — solo
            presentes si "_hpo_dsr" no es None (>=2 trials válidos).
        Si el modelo no está soportado o hay datos insuficientes, devuelve
        dict vacío.
    """
    if model_name not in _HPO_SUPPORTED:
        logger.info(
            "HPO: modelo '%s' no soportado — se usarán los defaults.", model_name
        )
        return {}

    n = len(X_train)
    if n < _MIN_SAMPLES_FOR_HPO:
        logger.warning(
            "HPO: solo %d muestras disponibles (mínimo %d) — se omite HPO.",
            n, _MIN_SAMPLES_FOR_HPO,
        )
        return {}

    try:
        import optuna  # noqa: PLC0415
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        logger.warning("HPO: optuna no instalado — se usarán los defaults.")
        return {}

    from sklearn.model_selection import TimeSeriesSplit  # noqa: PLC0415
    from data_pipeline.ml.metrics_sharpe import sharpe_from_predictions  # noqa: PLC0415
    from data_pipeline.ml.metrics_sharpe import dsr_from_annualized  # noqa: PLC0415

    is_linear  = model_name in ("ridge", "lasso")
    is_network = model_name in _NETWORK_MODELS
    cv = TimeSeriesSplit(n_splits=3, gap=horizon)   # solo para no-redes

    # ── Variante holdout temporal para redes (5×10×1) ──────────────────── #
    # En lugar de TimeSeriesSplit(3), cada trial usa un único holdout 80/20.
    # El early stopping interno de la red (Frente C) usa el 15% final del
    # 80% de entrenamiento: es disjunto del 20% de holdout de validación HPO.
    # Nivel de aislamiento: HPO holdout ⊂ X_train del fold externo (OPT-01).
    n_tr_net = int(len(X_train) * 0.80)
    n_val_net = len(X_train) - n_tr_net

    def _network_objective(trial: Any) -> float:
        params = _suggest_params(trial, model_name)
        if n_tr_net < 80 or n_val_net < 30:
            return -1e9

        X_tr_net  = X_train.iloc[:n_tr_net]
        X_val_net = X_train.iloc[n_tr_net:]
        y_tr_net  = y_train.iloc[:n_tr_net]
        y_val_net = y_train.iloc[n_tr_net:]

        try:
            model_inst = _make_model_instance(model_name, params)

            if task_type == "classification":
                y_tr_bin = (y_tr_net > 0).astype(int)
                model_inst.fit(X_tr_net, y_tr_bin)
                try:
                    y_pred = model_inst.predict_proba(X_val_net)[:, 1]
                except Exception:
                    y_pred = model_inst.predict(X_val_net).astype(float)
            else:
                model_inst.fit(X_tr_net, y_tr_net)
                y_pred = model_inst.predict(X_val_net)

            score = sharpe_from_predictions(
                y_true=y_val_net.values,
                y_pred=y_pred,
                horizon_days=horizon,
                annualization_factor=annualization_factor,
            )
        except Exception as exc:
            logger.debug("HPO red trial %d error: %s", trial.number, exc)
            return -1e9

        # Estadísticos para DSR
        position = np.clip(y_pred, -1.0, 1.0)
        strat_ret = position * y_val_net.values
        if strat_ret.std(ddof=1) > 1e-10:
            skew_val = float(np.nan_to_num(
                np.mean((strat_ret - strat_ret.mean()) ** 3) / strat_ret.std(ddof=1) ** 3
            ))
            m4 = np.mean((strat_ret - strat_ret.mean()) ** 4)
            kurt_val = float(m4 / strat_ret.std(ddof=1) ** 4)
        else:
            skew_val, kurt_val = 0.0, 3.0
        trial.set_user_attr("returns_skew", skew_val)
        trial.set_user_attr("returns_kurt", kurt_val)
        trial.set_user_attr("n_val_observations", int(n_val_net))

        return float(score)

    def objective(trial: Any) -> float:
        params = _suggest_params(trial, model_name)
        sharpe_scores: List[float] = []
        # Acumular retornos de todos los splits para calcular estadísticos DSR
        all_strategy_returns: List[np.ndarray] = []
        total_val_obs: int = 0

        for fold_tr_idx, fold_val_idx in cv.split(X_train):
            X_tr  = X_train.iloc[fold_tr_idx]
            X_val = X_train.iloc[fold_val_idx]
            y_tr  = y_train.iloc[fold_tr_idx]
            y_val = y_train.iloc[fold_val_idx]

            if len(X_tr) < 10 or len(X_val) < 5:
                continue

            # Escalado interno para modelos lineales (OPT-05):
            # El scaler se fittea SOLO sobre X_tr de este split interno.
            if is_linear:
                X_tr, X_val = _apply_internal_scaling(X_tr, X_val)

            try:
                model_inst = _make_model_instance(model_name, params)

                if task_type == "classification":
                    y_tr_bin = (y_tr > 0).astype(int)
                    model_inst.fit(X_tr, y_tr_bin)
                    try:
                        y_pred = model_inst.predict_proba(X_val)[:, 1]
                    except Exception:
                        y_pred = model_inst.predict(X_val).astype(float)
                else:
                    model_inst.fit(X_tr, y_tr)
                    y_pred = model_inst.predict(X_val)

                score = sharpe_from_predictions(
                    y_true=y_val.values,
                    y_pred=y_pred,
                    horizon_days=horizon,
                    annualization_factor=annualization_factor,
                )
                sharpe_scores.append(score)

                # Acumular retornos de estrategia para estadísticos DSR
                position = np.clip(y_pred, -1.0, 1.0)
                strat_ret = position * y_val.values
                all_strategy_returns.append(strat_ret)
                total_val_obs += len(y_val)

            except Exception as exc:
                logger.debug("HPO trial %d fold error: %s", trial.number, exc)
                continue

        if not sharpe_scores:
            return -1e9

        mean_sharpe = float(np.mean(sharpe_scores))

        # Almacenar estadísticos para DSR al cierre del estudio
        if all_strategy_returns:
            all_ret = np.concatenate(all_strategy_returns)
            trial.set_user_attr("returns_skew", float(
                float(np.nan_to_num(
                    all_ret.std(ddof=1)
                    and (np.mean((all_ret - all_ret.mean()) ** 3) / all_ret.std(ddof=1) ** 3)
                    or 0.0
                ))
            ))
            # Curtosis raw (no excess): E[(X - mu)^4] / sigma^4
            if all_ret.std(ddof=1) > 1e-10:
                m4 = np.mean((all_ret - all_ret.mean()) ** 4)
                trial.set_user_attr("returns_kurt", float(m4 / all_ret.std(ddof=1) ** 4))
            else:
                trial.set_user_attr("returns_kurt", 3.0)
            trial.set_user_attr("n_val_observations", int(total_val_obs))

        return mean_sharpe

    sampler = optuna.samplers.TPESampler(seed=42)
    pruner  = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0)
    study   = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
    )

    # Redes: variante holdout; árboles/lineales: TimeSeriesSplit(3)
    active_objective = _network_objective if is_network else objective

    logger.info(
        "HPO: iniciando optimización para '%s' (%s), n_trials=%d, "
        "n_samples=%d, variante=%s.",
        model_name, task_type, n_trials, n,
        "holdout-1" if is_network else f"TimeSeriesSplit(3,gap={horizon})",
    )

    study.optimize(active_objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    best_value  = study.best_value

    # ── Deflated Sharpe Ratio al cierre del estudio (OPT-04) ─────────────── #
    # DSR corrige el sesgo de selección del mejor de n_trials.
    # INTERPRETACIÓN (aclaración B): deflacta el Sharpe in-sample del estudio HPO,
    # NO el Sharpe OOS de la evaluación nested. Reportar por separado.
    valid_trials = [t for t in study.trials if t.value is not None and t.value > -1e8]
    hpo_dsr: Optional[float] = None
    if len(valid_trials) >= 2:
        sr_values = [t.value for t in valid_trials]
        sr_std = float(np.std(sr_values))
        best_trial = study.best_trial
        skew = float(best_trial.user_attrs.get("returns_skew", 0.0))
        kurt = float(best_trial.user_attrs.get("returns_kurt", 3.0))
        t_obs = int(best_trial.user_attrs.get("n_val_observations", max(n // 4, 30)))
        # sr_values/best_value son Sharpe ANUALIZADOS (sharpe_from_predictions) y
        # t_obs son observaciones crudas (solapadas si horizon > 1) — la
        # conversión a per-período + T_efectivo=T//horizon vive en el núcleo
        # compartido dsr_from_annualized (metrics_sharpe.py), la misma lógica
        # que usa run_optuna_study.py, para que ambos no puedan volver a
        # divergir (bug histórico: aquí se pasaban unidades anualizadas y T
        # crudo directamente a deflated_sharpe_ratio, saturando el DSR).
        try:
            hpo_dsr = dsr_from_annualized(
                sr_obs_annualized=best_value,
                sr_std_across_trials_annualized=sr_std,
                skewness=skew,
                kurtosis=kurt,
                t_obs=t_obs,
                horizon=horizon,
                periods_per_year=annualization_factor / float(horizon),
                n_trials=len(valid_trials),
            )
        except Exception as exc:
            logger.debug("HPO DSR cálculo fallido: %s", exc)

    logger.info(
        "HPO: completado. Mejor Sharpe(in-sample)=%.4f, DSR=%.4f, n_trials=%d. "
        "Params: %s",
        best_value,
        hpo_dsr if hpo_dsr is not None else float("nan"),
        len(valid_trials),
        best_params,
    )

    # Adjuntar metadatos con prefijo "_": el llamador los elimina antes de set_params
    result = dict(best_params)
    result["_hpo_dsr"]      = hpo_dsr
    result["_hpo_sr"]       = float(best_value)
    result["_hpo_n_trials"] = len(valid_trials)
    # Inputs agregados del DSR (dsr_inputs, migración 036): solo se
    # rellenan cuando hubo trials válidos suficientes (ver bloque anterior).
    if len(valid_trials) >= 2:
        result["_hpo_sr_std"] = sr_std
        result["_hpo_skew"]   = skew
        result["_hpo_kurt"]   = kurt
        result["_hpo_t_obs"]  = t_obs
    return result


def strip_hpo_meta(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Elimina las claves de metadatos HPO (prefijo "_") del dict retornado
    por optimize_hyperparams().

    Uso:
        raw = optimize_hyperparams(...)
        clean = strip_hpo_meta(raw)
        model.set_params(**clean)
    """
    return {k: v for k, v in params.items() if not k.startswith("_")}
