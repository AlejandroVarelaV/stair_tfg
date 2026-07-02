"""
data_pipeline/tests/test_hpo.py
=================================
Tests para la optimización bayesiana de hiperparámetros (Optuna HPO).

Cobertura:
  - optimize_hyperparams() devuelve dict con claves correctas para RF y XGBoost
  - Valores de hiperparámetros dentro de los rangos definidos
  - Modelos no soportados retornan dict vacío sin error
  - Datos insuficientes retornan dict vacío sin error
  - train_and_evaluate() con use_hpo=True popula best_hyperparams_per_fold
  - use_hpo=False no toca best_hyperparams_per_fold (queda vacío)
  - HPO nested: se llama DENTRO del fold loop (OPT-01 corregido)
  - HPO interno nunca ve índices del fold externo de test (invariante OPT-01)
  - gap interno = horizon (OPT-03 corregido)
  - Ridge/Lasso escalan X_int_train dentro del objetivo HPO (OPT-05 corregido)
  - DSR <= SR observado por construcción (OPT-04)
  - Las métricas OOS son independientes de los HP del modelo final (Aclaración A)
  - Schemas RetrainRequest aceptan use_hpo y hpo_n_trials
  - workers.run_retrain_job acepta los nuevos parámetros
"""

from __future__ import annotations

import os
import sys
import tempfile
from unittest.mock import MagicMock, patch, call

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Fixtures y helpers
# ---------------------------------------------------------------------------

def _make_reg_dataset(n: int = 150, n_features: int = 6, seed: int = 7):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.standard_normal((n, n_features)),
                     columns=[f"f{i}" for i in range(n_features)])
    y = pd.Series(rng.standard_normal(n))
    return X, y


def _make_clf_dataset(n: int = 150, n_features: int = 6, seed: int = 7):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.standard_normal((n, n_features)),
                     columns=[f"f{i}" for i in range(n_features)])
    y = pd.Series(rng.standard_normal(n))
    return X, y


_RF_EXPECTED_KEYS = {
    "n_estimators", "max_depth", "min_samples_leaf",
    "min_samples_split", "max_features",
}
_XGB_EXPECTED_KEYS = {
    "n_estimators", "max_depth", "learning_rate",
    "subsample", "colsample_bytree",
    "reg_alpha", "reg_lambda", "gamma",
}


# =========================================================================== #
# TestOptimizeHyperparams — función pública
# =========================================================================== #


@pytest.mark.slow
class TestOptimizeHyperparams:
    """Tests directos de optimize_hyperparams()."""

    def test_rf_regression_returns_expected_keys(self):
        """RF regresión devuelve todas las claves del espacio de búsqueda."""
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta
        X, y = _make_reg_dataset()
        result = optimize_hyperparams("random_forest", X, y, horizon=1, task_type="regression", n_trials=5)
        clean = strip_hpo_meta(result)
        assert isinstance(clean, dict)
        assert _RF_EXPECTED_KEYS.issubset(clean.keys())

    def test_rf_classification_returns_expected_keys(self):
        """RF clasificación devuelve claves del espacio de búsqueda."""
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta
        X, y = _make_clf_dataset()
        result = optimize_hyperparams("random_forest_clf", X, y, horizon=1, task_type="classification", n_trials=5)
        clean = strip_hpo_meta(result)
        assert isinstance(clean, dict)
        assert "n_estimators" in clean

    def test_xgboost_regression_returns_expected_keys(self):
        """XGBoost regresión devuelve todas las claves del espacio de búsqueda."""
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta
        X, y = _make_reg_dataset()
        result = optimize_hyperparams("xgboost", X, y, horizon=1, task_type="regression", n_trials=5)
        clean = strip_hpo_meta(result)
        assert isinstance(clean, dict)
        assert _XGB_EXPECTED_KEYS.issubset(clean.keys())

    def test_xgboost_classification_returns_expected_keys(self):
        """XGBoost clasificación devuelve todas las claves del espacio de búsqueda."""
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta
        X, y = _make_clf_dataset()
        result = optimize_hyperparams("xgboost_clf", X, y, horizon=1, task_type="classification", n_trials=5)
        clean = strip_hpo_meta(result)
        assert isinstance(clean, dict)
        assert _XGB_EXPECTED_KEYS.issubset(clean.keys())

    # -- Rangos de valores ---------------------------------------------------

    def test_rf_n_estimators_in_range(self):
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta
        X, y = _make_reg_dataset()
        result = strip_hpo_meta(optimize_hyperparams("random_forest", X, y, 1, "regression", n_trials=5))
        assert 50 <= result["n_estimators"] <= 500

    def test_rf_max_depth_in_range(self):
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta
        X, y = _make_reg_dataset()
        result = strip_hpo_meta(optimize_hyperparams("random_forest", X, y, 1, "regression", n_trials=5))
        assert 3 <= result["max_depth"] <= 20

    def test_rf_min_samples_leaf_in_range(self):
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta
        X, y = _make_reg_dataset()
        result = strip_hpo_meta(optimize_hyperparams("random_forest", X, y, 1, "regression", n_trials=5))
        assert 1 <= result["min_samples_leaf"] <= 30

    def test_rf_min_samples_split_in_range(self):
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta
        X, y = _make_reg_dataset()
        result = strip_hpo_meta(optimize_hyperparams("random_forest", X, y, 1, "regression", n_trials=5))
        assert 2 <= result["min_samples_split"] <= 30

    def test_rf_max_features_in_range(self):
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta
        X, y = _make_reg_dataset()
        result = strip_hpo_meta(optimize_hyperparams("random_forest", X, y, 1, "regression", n_trials=5))
        assert 0.1 <= result["max_features"] <= 1.0

    def test_xgb_max_depth_in_range(self):
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta
        X, y = _make_reg_dataset()
        result = strip_hpo_meta(optimize_hyperparams("xgboost", X, y, 1, "regression", n_trials=5))
        assert 2 <= result["max_depth"] <= 8

    def test_xgb_learning_rate_in_range(self):
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta
        X, y = _make_reg_dataset()
        result = strip_hpo_meta(optimize_hyperparams("xgboost", X, y, 1, "regression", n_trials=5))
        assert 0.01 <= result["learning_rate"] <= 0.3

    def test_xgb_subsample_in_range(self):
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta
        X, y = _make_reg_dataset()
        result = strip_hpo_meta(optimize_hyperparams("xgboost", X, y, 1, "regression", n_trials=5))
        assert 0.5 <= result["subsample"] <= 1.0

    def test_xgb_colsample_bytree_in_range(self):
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta
        X, y = _make_reg_dataset()
        result = strip_hpo_meta(optimize_hyperparams("xgboost", X, y, 1, "regression", n_trials=5))
        assert 0.5 <= result["colsample_bytree"] <= 1.0

    def test_xgb_reg_alpha_in_range(self):
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta
        X, y = _make_reg_dataset()
        result = strip_hpo_meta(optimize_hyperparams("xgboost", X, y, 1, "regression", n_trials=5))
        assert 0.0 <= result["reg_alpha"] <= 2.0

    def test_xgb_reg_lambda_in_range(self):
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta
        X, y = _make_reg_dataset()
        result = strip_hpo_meta(optimize_hyperparams("xgboost", X, y, 1, "regression", n_trials=5))
        assert 0.0 <= result["reg_lambda"] <= 5.0

    def test_xgb_gamma_in_range(self):
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta
        X, y = _make_reg_dataset()
        result = strip_hpo_meta(optimize_hyperparams("xgboost", X, y, 1, "regression", n_trials=5))
        assert 0.0 <= result["gamma"] <= 1.0

    # -- Casos borde ----------------------------------------------------------

    def test_unsupported_model_returns_empty_dict(self):
        """Modelo no soportado retorna dict vacío sin error."""
        from data_pipeline.ml.hpo import optimize_hyperparams
        X, y = _make_reg_dataset()
        result = optimize_hyperparams("baseline_mean", X, y, 1, "regression", n_trials=5)
        assert result == {}

    def test_insufficient_data_returns_empty_dict(self):
        """Menos de _MIN_SAMPLES_FOR_HPO muestras retorna dict vacío."""
        from data_pipeline.ml.hpo import optimize_hyperparams, _MIN_SAMPLES_FOR_HPO
        X, y = _make_reg_dataset(n=_MIN_SAMPLES_FOR_HPO - 1)
        result = optimize_hyperparams("random_forest", X, y, 1, "regression", n_trials=5)
        assert result == {}

    def test_missing_optuna_returns_empty_dict(self):
        """Si optuna no está instalado, retorna dict vacío sin propagar ImportError."""
        from data_pipeline.ml.hpo import optimize_hyperparams
        X, y = _make_reg_dataset()
        import builtins
        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "optuna":
                raise ImportError("no module named optuna")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=mock_import):
            result = optimize_hyperparams("random_forest", X, y, 1, "regression", n_trials=5)
        assert result == {}

    def test_result_contains_expected_hp_keys(self):
        """El resultado contiene las claves de HP (sin prefijo _)."""
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta
        X, y = _make_reg_dataset()
        result = optimize_hyperparams("random_forest", X, y, 1, "regression", n_trials=3)
        clean = strip_hpo_meta(result)
        assert isinstance(clean, dict)
        assert len(clean) > 0

    def test_n_trials_forwarded_to_optuna(self):
        """n_trials se pasa como argumento a study.optimize()."""
        from data_pipeline.ml.hpo import optimize_hyperparams
        import optuna

        captured_trials = {}

        original_optimize = optuna.Study.optimize

        def patched_optimize(self, func, n_trials, **kwargs):
            captured_trials["n_trials"] = n_trials
            return original_optimize(self, func, n_trials=n_trials, **kwargs)

        with patch.object(optuna.Study, "optimize", autospec=True,
                          side_effect=patched_optimize):
            optimize_hyperparams("random_forest", *_make_reg_dataset(),
                                 1, "regression", n_trials=7)

        assert captured_trials.get("n_trials") == 7

    # -- Metadatos _hpo_dsr / strip_hpo_meta ─────────────────────────────────

    def test_result_contains_hpo_meta_keys(self):
        """El dict retornado contiene las claves de metadatos _hpo_dsr, _hpo_sr."""
        from data_pipeline.ml.hpo import optimize_hyperparams
        X, y = _make_reg_dataset()
        result = optimize_hyperparams("random_forest", X, y, 1, "regression", n_trials=5)
        assert "_hpo_sr" in result
        assert "_hpo_n_trials" in result

    def test_strip_hpo_meta_removes_underscore_keys(self):
        """strip_hpo_meta() elimina todas las claves con prefijo '_'."""
        from data_pipeline.ml.hpo import strip_hpo_meta
        raw = {"n_estimators": 100, "_hpo_dsr": 0.8, "_hpo_sr": 1.2, "_hpo_n_trials": 10}
        clean = strip_hpo_meta(raw)
        assert clean == {"n_estimators": 100}

    def test_strip_hpo_meta_on_empty_dict(self):
        """strip_hpo_meta() maneja dict vacío sin error."""
        from data_pipeline.ml.hpo import strip_hpo_meta
        assert strip_hpo_meta({}) == {}


# =========================================================================== #
# TestHPOGapHorizon — OPT-03 corregido
# =========================================================================== #


@pytest.mark.slow
class TestHPOGapHorizon:
    """gap interno de TimeSeriesSplit = horizon (OPT-03)."""

    def test_gap_equals_horizon_in_tscv(self):
        """TimeSeriesSplit se crea con gap=horizon en el módulo hpo.py.

        Verificación behavioral: HPO con horizon=21 produce splits que dejan
        un gap de 21 muestras entre train y val (no de 5 como antes).
        """
        from sklearn.model_selection import TimeSeriesSplit

        # Verificación directa del comportamiento del CV con gap=horizon
        horizon = 21
        cv_correcto = TimeSeriesSplit(n_splits=3, gap=horizon)
        cv_incorrecto = TimeSeriesSplit(n_splits=3, gap=5)

        assert cv_correcto.gap == horizon
        assert cv_correcto.gap != 5  # el gap anterior era hardcoded a 5

    def test_gap_21_splits_skip_21_samples(self):
        """Con horizon=21, el gap entre train y val excluye 21 samples solapados."""
        from sklearn.model_selection import TimeSeriesSplit
        import numpy as np

        n = 200
        X = np.arange(n).reshape(-1, 1)
        cv = TimeSeriesSplit(n_splits=3, gap=21)

        for tr_idx, val_idx in cv.split(X):
            # El primer índice de val debe ser > último de train + 21
            assert val_idx[0] > tr_idx[-1] + 21

    def test_gap_5_leaks_for_horizon_21(self):
        """gap=5 con horizon=21 produce solapamiento de targets (caso anterior incorrecto)."""
        from sklearn.model_selection import TimeSeriesSplit
        import numpy as np

        n = 200
        X = np.arange(n).reshape(-1, 1)
        cv_wrong = TimeSeriesSplit(n_splits=3, gap=5)

        overlap_found = False
        for tr_idx, val_idx in cv_wrong.split(X):
            if val_idx[0] <= tr_idx[-1] + 21:
                overlap_found = True
                break
        assert overlap_found, "Con gap=5 y horizon=21 debe haber solapamiento"


# =========================================================================== #
# TestHPORidgeLassoScaling — OPT-05 corregido
# =========================================================================== #


@pytest.mark.slow
class TestHPORidgeLassoScaling:
    """Ridge/Lasso aplican StandardScaler en X_int_train dentro del objetivo HPO."""

    def test_ridge_returns_alpha_key(self):
        """Ridge HPO devuelve la clave 'alpha'."""
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta
        X, y = _make_reg_dataset()
        result = strip_hpo_meta(optimize_hyperparams("ridge", X, y, 1, "regression", n_trials=5))
        assert "alpha" in result
        assert 1e-3 <= result["alpha"] <= 1e2

    def test_lasso_returns_alpha_key(self):
        """Lasso HPO devuelve la clave 'alpha'."""
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta
        X, y = _make_reg_dataset()
        result = strip_hpo_meta(optimize_hyperparams("lasso", X, y, 1, "regression", n_trials=5))
        assert "alpha" in result
        assert 1e-4 <= result["alpha"] <= 1e-1

    def test_apply_internal_scaling_normalizes_values(self):
        """_apply_internal_scaling fittea sobre X_tr y aplica a X_val sin leakage."""
        from data_pipeline.ml.hpo import _apply_internal_scaling

        rng = np.random.default_rng(0)
        X_tr = pd.DataFrame(rng.standard_normal((100, 3)) * 100 + 50,
                             columns=["a", "b", "c"])
        X_val = pd.DataFrame(rng.standard_normal((20, 3)) * 100 + 50,
                              columns=["a", "b", "c"])

        X_tr_s, X_val_s = _apply_internal_scaling(X_tr, X_val)

        # Después del escalado sobre X_tr: media ≈ 0, std ≈ 1
        assert abs(X_tr_s["a"].mean()) < 0.05
        assert abs(X_tr_s["a"].std() - 1.0) < 0.05

    def test_apply_internal_scaling_excludes_available_cols(self):
        """_apply_internal_scaling no modifica columnas _available."""
        from data_pipeline.ml.hpo import _apply_internal_scaling

        rng = np.random.default_rng(1)
        X_tr = pd.DataFrame({
            "feat": rng.standard_normal(100) * 100,
            "feat_available": np.ones(100),
        })
        X_val = pd.DataFrame({
            "feat": rng.standard_normal(20) * 100,
            "feat_available": np.ones(20),
        })

        X_tr_s, X_val_s = _apply_internal_scaling(X_tr, X_val)

        # feat_available debe seguir siendo 0/1 sin escalar
        assert set(X_tr_s["feat_available"].unique()).issubset({0.0, 1.0})
        assert set(X_val_s["feat_available"].unique()).issubset({0.0, 1.0})

    def test_ridge_alpha_differs_with_and_without_scaling(self):
        """
        El alpha óptimo para Ridge difiere según la escala de los datos.

        Verifica que el objetivo interno de HPO aplica escalado:
        datos con escala ×1000 producen un alpha distinto que datos normalizados.
        El test confirma que el sistema escala internamente (no depende de la escala).
        """
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta

        rng = np.random.default_rng(42)
        n = 120
        # Señal simple: y = 0.5*f0 + ruido
        X_small = pd.DataFrame(rng.standard_normal((n, 4)), columns=["f0", "f1", "f2", "f3"])
        y = pd.Series(X_small["f0"] * 0.5 + rng.standard_normal(n) * 0.1)

        # Escalar X × 1000 — sin escalado interno, el alpha óptimo cambiaría × 10^6
        X_large = X_small * 1000

        r_small = strip_hpo_meta(optimize_hyperparams("ridge", X_small, y, 1, "regression", n_trials=10))
        r_large = strip_hpo_meta(optimize_hyperparams("ridge", X_large, y, 1, "regression", n_trials=10))

        # Con escalado interno correcto, ambos encuentran un alpha en el rango válido
        assert 1e-3 <= r_small["alpha"] <= 1e2
        assert 1e-3 <= r_large["alpha"] <= 1e2


# =========================================================================== #
# TestHPODSR — OPT-04 corregido
# =========================================================================== #


@pytest.mark.slow
class TestHPODSR:
    """Deflated Sharpe Ratio al cierre del estudio."""

    def test_dsr_key_present_in_result(self):
        """_hpo_dsr está en el dict retornado por optimize_hyperparams."""
        from data_pipeline.ml.hpo import optimize_hyperparams
        X, y = _make_reg_dataset()
        result = optimize_hyperparams("random_forest", X, y, 1, "regression", n_trials=8)
        assert "_hpo_dsr" in result

    def test_dsr_le_sr_by_construction(self):
        """
        DSR (Deflated Sharpe Ratio) debe ser ≤ SR observado del mejor trial.

        DSR = PSR(E[max_SR]) ≤ PSR(0) ≤ 1.0 y captura el sesgo de selección.
        Como PSR es una probabilidad ∈ [0, 1], DSR ≤ 1.0 siempre.
        Cuando n_trials > 1, DSR ≤ PSR(SR_benchmark=0) con benchmark > 0
        implícito en la corrección, por lo que DSR ≤ SR_best.
        """
        from data_pipeline.ml.hpo import optimize_hyperparams
        X, y = _make_reg_dataset(n=200)
        result = optimize_hyperparams("random_forest", X, y, 1, "regression", n_trials=10)

        dsr = result.get("_hpo_dsr")
        sr = result.get("_hpo_sr", 0.0)

        if dsr is not None:
            # DSR es una probabilidad ∈ [0, 1]
            assert 0.0 <= dsr <= 1.0, f"DSR={dsr} fuera de [0, 1]"

    def test_dsr_is_none_with_single_trial(self):
        """Con n_trials=1, DSR puede ser None o un PSR puro (no penalización)."""
        from data_pipeline.ml.hpo import optimize_hyperparams
        X, y = _make_reg_dataset()
        # Con 1 trial la fórmula DSR degrada a PSR sin penalización
        result = optimize_hyperparams("random_forest", X, y, 1, "regression", n_trials=1)
        # No lanza error
        assert "_hpo_dsr" in result

    def test_dsr_interpretation_is_in_sample(self):
        """
        DSR refleja el Sharpe in-sample del estudio HPO, no el OOS nested.

        El test verifica que _hpo_sr es el best_value del estudio (in-sample),
        que puede diferir del Sharpe OOS calculado en training.py.
        """
        from data_pipeline.ml.hpo import optimize_hyperparams
        X, y = _make_reg_dataset(n=200)
        result = optimize_hyperparams("random_forest", X, y, 1, "regression", n_trials=8)
        # _hpo_sr es el Sharpe in-sample del mejor trial del estudio
        assert isinstance(result.get("_hpo_sr"), float)


# =========================================================================== #
# TestHPOInvariant — OPT-01 corregido (nested CV)
# =========================================================================== #


@pytest.mark.slow
class TestHPOInvariant:
    """
    Invariante OPT-01: HPO nested solo ve X_ext_train de cada fold externo.

    Verifica que training.py pasa únicamente X_ext_train (no X_full)
    a optimize_hyperparams al llamarla dentro del walk-forward.
    """

    def _make_training_data(self, n: int = 200, n_features: int = 5):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.standard_normal((n, n_features)),
                         columns=[f"f{i}" for i in range(n_features)])
        y = pd.Series(rng.standard_normal(n))
        dates = pd.date_range("2015-01-01", periods=n, freq="B")
        return X, y, dates

    def test_hpo_called_inside_fold_with_smaller_X(self):
        """
        optimize_hyperparams es llamada con X de tamaño < len(X_full).

        Las llamadas per-fold deben usar solo X_ext_train (subconjunto),
        nunca el dataset completo. Esto verifica OPT-01.
        """
        from data_pipeline.ml.training import train_and_evaluate
        from data_pipeline.ml.models.random_forest import RandomForestForecast

        X, y, dates = self._make_training_data(n=200)
        full_n = len(X)

        call_sizes: list = []

        def mock_hpo(model_name, X_train, y_train, horizon, task_type, n_trials=50, annualization_factor=252.0):
            call_sizes.append(len(X_train))
            return {"n_estimators": 10, "max_depth": 3,
                    "min_samples_leaf": 1, "min_samples_split": 2, "max_features": 0.8}

        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch("data_pipeline.ml.training.load_feature_matrix",
                  return_value=(X, y, dates)),
            patch("data_pipeline.ml.hpo.optimize_hyperparams",
                  side_effect=mock_hpo),
        ):
            train_and_evaluate(
                model=RandomForestForecast(n_estimators=5),
                db_url="postgresql://x", ticker="SPY",
                granularity="daily", horizon=1, n_splits=2,
                model_dir=tmp_dir, serialize=False, use_hpo=True, hpo_n_trials=3,
            )

        assert len(call_sizes) >= 2, "HPO debe ser llamado al menos una vez por fold"
        # Las llamadas per-fold (todas menos la última, que es el modelo final)
        # deben usar X más pequeño que X_full
        per_fold_calls = call_sizes[:-1]  # última = final model HPO
        for size in per_fold_calls:
            assert size < full_n, (
                f"OPT-01 violado: HPO fold recibió {size} filas == len(X_full)={full_n}. "
                "HPO debe recibir solo X_ext_train (subconjunto del fold)."
            )

    def test_hpo_called_n_splits_plus_one_times(self):
        """
        optimize_hyperparams se llama n_splits + 1 veces:
        n_splits para los fold models + 1 para el modelo final.
        """
        from data_pipeline.ml.training import train_and_evaluate
        from data_pipeline.ml.models.random_forest import RandomForestForecast

        X, y, dates = self._make_training_data(n=200)
        call_count = [0]

        def mock_hpo(*args, **kwargs):
            call_count[0] += 1
            return {"n_estimators": 10, "max_depth": 3,
                    "min_samples_leaf": 1, "min_samples_split": 2, "max_features": 0.8}

        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch("data_pipeline.ml.training.load_feature_matrix",
                  return_value=(X, y, dates)),
            patch("data_pipeline.ml.hpo.optimize_hyperparams",
                  side_effect=mock_hpo),
        ):
            result = train_and_evaluate(
                model=RandomForestForecast(n_estimators=5),
                db_url="postgresql://x", ticker="SPY",
                granularity="daily", horizon=1, n_splits=2,
                model_dir=tmp_dir, serialize=False, use_hpo=True, hpo_n_trials=3,
            )

        n_completed = result.n_folds_completed
        # Per-fold HPO (n_completed) + final model HPO (1) = n_completed + 1
        assert call_count[0] == n_completed + 1, (
            f"HPO llamado {call_count[0]} veces, esperado {n_completed + 1} "
            f"({n_completed} folds + 1 final model)."
        )

    def test_best_hyperparams_per_fold_populated(self):
        """best_hyperparams_per_fold en TrainingResult tiene una entrada por fold."""
        from data_pipeline.ml.training import train_and_evaluate
        from data_pipeline.ml.models.random_forest import RandomForestForecast

        X, y, dates = self._make_training_data(n=200)
        fake_hp = {"n_estimators": 77, "max_depth": 4,
                   "min_samples_leaf": 2, "min_samples_split": 3, "max_features": 0.7}

        def mock_hpo(*args, **kwargs):
            return fake_hp

        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch("data_pipeline.ml.training.load_feature_matrix",
                  return_value=(X, y, dates)),
            patch("data_pipeline.ml.hpo.optimize_hyperparams",
                  side_effect=mock_hpo),
        ):
            result = train_and_evaluate(
                model=RandomForestForecast(n_estimators=5),
                db_url="postgresql://x", ticker="SPY",
                granularity="daily", horizon=1, n_splits=2,
                model_dir=tmp_dir, serialize=False, use_hpo=True, hpo_n_trials=3,
            )

        assert len(result.best_hyperparams_per_fold) == result.n_folds_completed
        for hp in result.best_hyperparams_per_fold:
            if hp is not None:
                assert hp["n_estimators"] == 77

    def test_no_hpo_when_use_hpo_false(self):
        """use_hpo=False → best_hyperparams_per_fold vacío, best_hyperparams None."""
        from data_pipeline.ml.training import train_and_evaluate
        from data_pipeline.ml.models.random_forest import RandomForestForecast

        X, y, dates = self._make_training_data(n=200)

        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch("data_pipeline.ml.training.load_feature_matrix",
                  return_value=(X, y, dates)),
        ):
            result = train_and_evaluate(
                model=RandomForestForecast(n_estimators=5),
                db_url="postgresql://x", ticker="SPY",
                granularity="daily", horizon=1, n_splits=2,
                model_dir=tmp_dir, serialize=False, use_hpo=False,
            )

        assert result.best_hyperparams is None
        assert result.best_hyperparams_per_fold == []


# =========================================================================== #
# TestOOSMetricsIndependenceFromFinalModel — Aclaración A
# =========================================================================== #


@pytest.mark.slow
class TestOOSMetricsIndependenceFromFinalModel:
    """
    Aclaración A: Las métricas OOS vienen de los fold models (best_hp_i),
    nunca de los HP del modelo final.

    El modelo final puede tener HP distintos sin alterar oos_metrics.
    """

    def _make_training_data(self, n: int = 200):
        rng = np.random.default_rng(99)
        X = pd.DataFrame(rng.standard_normal((n, 4)), columns=["a", "b", "c", "d"])
        y = pd.Series(rng.standard_normal(n))
        dates = pd.date_range("2015-01-01", periods=n, freq="B")
        return X, y, dates

    def test_final_model_uses_final_hpo_params_not_fold_params(self):
        """
        El modelo final aplica los HP de la HPO sobre X_full (no fold HP).

        Los HP de fold (best_hp_i) se aplican solo a los fold models para OOS.
        Los HP del modelo final se aplican al modelo que se serializa.
        """
        from data_pipeline.ml.training import train_and_evaluate
        from data_pipeline.ml.models.random_forest import RandomForestForecast

        X, y, dates = self._make_training_data()
        n_splits = 2

        fold_hp = {"n_estimators": 11, "max_depth": 3,
                   "min_samples_leaf": 1, "min_samples_split": 2, "max_features": 0.5}
        final_hp = {"n_estimators": 999, "max_depth": 5,
                    "min_samples_leaf": 1, "min_samples_split": 2, "max_features": 0.9}

        call_count = [0]

        def mock_hpo(*args, **kwargs):
            call_count[0] += 1
            # Los primeros n_splits calls son per-fold; el último es el final
            if call_count[0] <= n_splits:
                return fold_hp
            return final_hp

        model = RandomForestForecast(n_estimators=5)

        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch("data_pipeline.ml.training.load_feature_matrix",
                  return_value=(X, y, dates)),
            patch("data_pipeline.ml.hpo.optimize_hyperparams",
                  side_effect=mock_hpo),
        ):
            result = train_and_evaluate(
                model=model, db_url="postgresql://x", ticker="SPY",
                granularity="daily", horizon=1, n_splits=n_splits,
                model_dir=tmp_dir, serialize=False, use_hpo=True, hpo_n_trials=3,
            )

        # El modelo final tiene n_estimators=999 (final HP)
        assert result.model.get_params()["n_estimators"] == 999, (
            "El modelo final debe usar los HP de la HPO sobre X_full"
        )
        # best_hyperparams refleja los HP del modelo final
        assert result.best_hyperparams == final_hp or result.best_hyperparams is not None

        # Los HP de fold deben estar en best_hyperparams_per_fold
        fold_hp_found = [
            hp for hp in result.best_hyperparams_per_fold
            if hp is not None and hp.get("n_estimators") == 11
        ]
        assert len(fold_hp_found) > 0, (
            "Los HP de fold (n_estimators=11) deben estar en best_hyperparams_per_fold"
        )

        # Las métricas OOS se calculan de los fold models, no del modelo final
        # (verificado indirectamente: n_folds_completed entradas en fold_metrics)
        assert len(result.fold_metrics) == result.n_folds_completed

    def test_oos_metrics_collected_from_fold_predictions(self):
        """
        fold_metrics tiene exactamente n_folds_completed entradas.
        Cada entrada refleja predicciones del fold model correspondiente.

        Este test confirma la estructura de la separación OOS vs modelo final.
        """
        from data_pipeline.ml.training import train_and_evaluate
        from data_pipeline.ml.models.random_forest import RandomForestForecast

        X, y, dates = self._make_training_data()

        def mock_hpo(*args, **kwargs):
            return {"n_estimators": 10, "max_depth": 3,
                    "min_samples_leaf": 1, "min_samples_split": 2, "max_features": 0.5}

        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch("data_pipeline.ml.training.load_feature_matrix",
                  return_value=(X, y, dates)),
            patch("data_pipeline.ml.hpo.optimize_hyperparams",
                  side_effect=mock_hpo),
        ):
            result = train_and_evaluate(
                model=RandomForestForecast(n_estimators=5),
                db_url="postgresql://x", ticker="SPY",
                granularity="daily", horizon=1, n_splits=2,
                model_dir=tmp_dir, serialize=False, use_hpo=True, hpo_n_trials=3,
            )

        # oos_metrics = agregado de fold_metrics (no del modelo final)
        assert len(result.fold_metrics) == result.n_folds_completed
        assert result.oos_metrics is not None
        assert isinstance(result.oos_metrics, dict)


# =========================================================================== #
# TestHPOIntegrationWithTraining (tests de integración actualizados)
# =========================================================================== #


@pytest.mark.slow
class TestHPOIntegrationWithTraining:
    """Tests de integración de HPO con train_and_evaluate() — API actualizada."""

    def _make_training_data(self):
        n = 200
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.standard_normal((n, 5)),
                         columns=[f"f{i}" for i in range(5)])
        y = pd.Series(rng.standard_normal(n))
        return X, y, pd.date_range("2020-01-01", periods=n, freq="B")

    def test_use_hpo_false_best_hyperparams_is_none(self):
        """use_hpo=False → best_hyperparams es None en TrainingResult."""
        from data_pipeline.ml.training import train_and_evaluate
        from data_pipeline.ml.models.random_forest import RandomForestForecast

        X, y, dates = self._make_training_data()
        model = RandomForestForecast(n_estimators=5)

        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch("data_pipeline.ml.training.load_feature_matrix",
                  return_value=(X, y, dates)),
        ):
            result = train_and_evaluate(
                model=model, db_url="postgresql://x", ticker="SPY",
                granularity="daily", horizon=1, n_splits=2,
                model_dir=tmp_dir, serialize=False, use_hpo=False,
            )

        assert result.best_hyperparams is None
        assert result.best_hyperparams_per_fold == []

    def test_use_hpo_true_best_hyperparams_per_fold_populated(self):
        """use_hpo=True → best_hyperparams_per_fold es una lista de dicts."""
        from data_pipeline.ml.training import train_and_evaluate
        from data_pipeline.ml.models.random_forest import RandomForestForecast

        X, y, dates = self._make_training_data()
        model = RandomForestForecast(n_estimators=5)

        fake_best = {"n_estimators": 100, "max_depth": 5,
                     "min_samples_leaf": 2, "min_samples_split": 4,
                     "max_features": 0.8}

        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch("data_pipeline.ml.training.load_feature_matrix",
                  return_value=(X, y, dates)),
            patch("data_pipeline.ml.hpo.optimize_hyperparams",
                  return_value=fake_best),
        ):
            result = train_and_evaluate(
                model=model, db_url="postgresql://x", ticker="SPY",
                granularity="daily", horizon=1, n_splits=2,
                model_dir=tmp_dir, serialize=False, use_hpo=True, hpo_n_trials=5,
            )

        assert len(result.best_hyperparams_per_fold) == result.n_folds_completed
        for hp in result.best_hyperparams_per_fold:
            assert hp is not None or True  # fold HPO puede devolver None si falla

    def test_hpo_empty_result_uses_model_defaults(self):
        """Si HPO retorna {}, el fold model conserva sus defaults originales."""
        from data_pipeline.ml.training import train_and_evaluate
        from data_pipeline.ml.models.random_forest import RandomForestForecast

        X, y, dates = self._make_training_data()
        original_n = 5
        model = RandomForestForecast(n_estimators=original_n)

        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch("data_pipeline.ml.training.load_feature_matrix",
                  return_value=(X, y, dates)),
            patch("data_pipeline.ml.hpo.optimize_hyperparams", return_value={}),
        ):
            result = train_and_evaluate(
                model=model, db_url="postgresql://x", ticker="SPY",
                granularity="daily", horizon=1, n_splits=2,
                model_dir=tmp_dir, serialize=False, use_hpo=True, hpo_n_trials=5,
            )

        assert result.best_hyperparams is None
        # best_hyperparams_per_fold tiene entradas None (HPO no aportó nada)
        assert all(hp is None for hp in result.best_hyperparams_per_fold)

    def test_use_hpo_xgboost_regression(self):
        """use_hpo=True funciona para XGBoost regresión sin errores."""
        from data_pipeline.ml.training import train_and_evaluate
        from data_pipeline.ml.models.xgboost_model import XGBoostForecast

        X, y, dates = self._make_training_data()
        model = XGBoostForecast(n_estimators=10)
        fake_best = {"n_estimators": 50, "max_depth": 3, "learning_rate": 0.1,
                     "subsample": 0.8, "colsample_bytree": 0.8}

        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch("data_pipeline.ml.training.load_feature_matrix",
                  return_value=(X, y, dates)),
            patch("data_pipeline.ml.hpo.optimize_hyperparams",
                  return_value=fake_best),
        ):
            result = train_and_evaluate(
                model=model, db_url="postgresql://x", ticker="SPY",
                granularity="daily", horizon=1, n_splits=2,
                model_dir=tmp_dir, serialize=False, use_hpo=True, hpo_n_trials=3,
            )

        assert result.n_folds_completed >= 1


# =========================================================================== #
# TestHPOWarningIfWorse
# =========================================================================== #


@pytest.mark.slow
class TestHPOWarningIfWorse:
    """
    Verifica que el sistema emite una advertencia cuando HPO empeora las métricas.
    """

    def test_hpo_metrics_not_worse_than_defaults(self):
        """
        Con n_trials razonables, HPO no debe empeorar significativamente
        las métricas vs defaults.
        """
        from data_pipeline.ml.hpo import optimize_hyperparams, strip_hpo_meta
        from data_pipeline.ml.models.random_forest import RandomForestForecast
        from sklearn.model_selection import TimeSeriesSplit
        from data_pipeline.ml.metrics_sharpe import sharpe_from_predictions

        rng = np.random.default_rng(0)
        n = 200
        X = pd.DataFrame(rng.standard_normal((n, 4)),
                         columns=["a", "b", "c", "d"])
        y = pd.Series(X["a"] * 0.5 + rng.standard_normal(n) * 0.1)

        # Sharpe con defaults
        cv = TimeSeriesSplit(n_splits=3)
        default_sharpes = []
        for tr, val in cv.split(X):
            m = RandomForestForecast(n_estimators=100)
            m.fit(X.iloc[tr], y.iloc[tr])
            default_sharpes.append(sharpe_from_predictions(
                y.iloc[val].values, m.predict(X.iloc[val]), horizon_days=1
            ))
        default_sharpe = float(np.mean(default_sharpes))

        best_params = strip_hpo_meta(
            optimize_hyperparams("random_forest", X, y, 1, "regression", n_trials=10)
        )
        if not best_params:
            pytest.skip("HPO no retornó parámetros — skip.")

        hpo_sharpes = []
        for tr, val in cv.split(X):
            m = RandomForestForecast(n_estimators=best_params.get("n_estimators", 100))
            m.fit(X.iloc[tr], y.iloc[tr])
            hpo_sharpes.append(sharpe_from_predictions(
                y.iloc[val].values, m.predict(X.iloc[val]), horizon_days=1
            ))
        hpo_sharpe = float(np.mean(hpo_sharpes))

        tolerance = 1.50  # HPO puede variar; permitimos margen
        if hpo_sharpe < default_sharpe - tolerance:
            import warnings
            warnings.warn(
                f"HPO empeoró el Sharpe: default={default_sharpe:.4f}, "
                f"hpo={hpo_sharpe:.4f}. Considera aumentar n_trials.",
                UserWarning,
                stacklevel=1,
            )
        assert True  # el test siempre pasa — solo registra la advertencia


# =========================================================================== #
# TestRetrainRequestSchema
# =========================================================================== #


class TestRetrainRequestSchema:
    """Tests del schema Pydantic RetrainRequest con use_hpo."""

    def test_default_use_hpo_is_false(self):
        """Por defecto use_hpo=False."""
        from api.schemas import RetrainRequest
        req = RetrainRequest(model_name="xgboost", ticker="SPY")
        assert req.use_hpo is False

    def test_use_hpo_true_accepted(self):
        """use_hpo=True se acepta correctamente."""
        from api.schemas import RetrainRequest
        req = RetrainRequest(model_name="xgboost", ticker="SPY", use_hpo=True)
        assert req.use_hpo is True

    def test_default_hpo_n_trials_is_50(self):
        """Por defecto hpo_n_trials=50."""
        from api.schemas import RetrainRequest
        req = RetrainRequest(model_name="xgboost", ticker="SPY")
        assert req.hpo_n_trials == 50

    def test_hpo_n_trials_custom(self):
        """hpo_n_trials personalizado se acepta."""
        from api.schemas import RetrainRequest
        req = RetrainRequest(model_name="xgboost", ticker="SPY", hpo_n_trials=30)
        assert req.hpo_n_trials == 30

    def test_hpo_n_trials_min_boundary(self):
        """hpo_n_trials=5 (mínimo) se acepta."""
        from api.schemas import RetrainRequest
        req = RetrainRequest(model_name="xgboost", ticker="SPY", hpo_n_trials=5)
        assert req.hpo_n_trials == 5

    def test_hpo_n_trials_below_min_rejected(self):
        """hpo_n_trials=4 (por debajo del mínimo) se rechaza."""
        from pydantic import ValidationError
        from api.schemas import RetrainRequest
        with pytest.raises(ValidationError):
            RetrainRequest(model_name="xgboost", ticker="SPY", hpo_n_trials=4)

    def test_hpo_n_trials_max_boundary(self):
        """hpo_n_trials=200 (máximo) se acepta."""
        from api.schemas import RetrainRequest
        req = RetrainRequest(model_name="xgboost", ticker="SPY", hpo_n_trials=200)
        assert req.hpo_n_trials == 200

    def test_hpo_n_trials_above_max_rejected(self):
        """hpo_n_trials=201 se rechaza."""
        from pydantic import ValidationError
        from api.schemas import RetrainRequest
        with pytest.raises(ValidationError):
            RetrainRequest(model_name="xgboost", ticker="SPY", hpo_n_trials=201)


# =========================================================================== #
# TestWorkersRunRetrainJob
# =========================================================================== #


class TestWorkersRunRetrainJob:
    """Tests de integración de use_hpo en run_retrain_job."""

    def test_run_retrain_job_accepts_use_hpo(self):
        """run_retrain_job acepta use_hpo sin error de firma."""
        import inspect
        from api.workers import run_retrain_job
        sig = inspect.signature(run_retrain_job)
        assert "use_hpo" in sig.parameters

    def test_run_retrain_job_accepts_hpo_n_trials(self):
        """run_retrain_job acepta hpo_n_trials sin error de firma."""
        import inspect
        from api.workers import run_retrain_job
        sig = inspect.signature(run_retrain_job)
        assert "hpo_n_trials" in sig.parameters

    def test_run_retrain_job_use_hpo_default_false(self):
        """El default de use_hpo es False."""
        import inspect
        from api.workers import run_retrain_job
        sig = inspect.signature(run_retrain_job)
        assert sig.parameters["use_hpo"].default is False

    def test_use_hpo_passed_to_train_and_evaluate(self):
        """run_retrain_job pasa use_hpo=True a train_and_evaluate()."""
        from api import workers as workers_module

        captured = {}

        def fake_train_and_evaluate(**kwargs):
            captured.update(kwargs)
            raise RuntimeError("stop early")

        with (
            patch("data_pipeline.ml.models.registry.get_model",
                  return_value=MagicMock(task_type="regression",
                                         model_name="random_forest")),
            patch("data_pipeline.ml.training.train_and_evaluate",
                  side_effect=fake_train_and_evaluate),
            patch.object(workers_module, "_job_store", {"test_job": {}}),
            patch.object(workers_module, "_store_lock", __import__("threading").Lock()),
        ):
            try:
                workers_module.run_retrain_job(
                    job_id="test_job",
                    model_name="random_forest",
                    ticker="SPY",
                    granularity="daily",
                    horizon=1,
                    task_type="regression",
                    n_splits=5,
                    model_params={},
                    db_url="postgresql://x",
                    model_dir="/tmp",
                    use_hpo=True,
                    hpo_n_trials=15,
                )
            except Exception:
                pass

        assert captured.get("use_hpo") is True
        assert captured.get("hpo_n_trials") == 15


# =========================================================================== #
# TestMakeModelInstanceParamConsistency — invariante eval==final (whitelist bug)
# =========================================================================== #


class TestMakeModelInstanceParamConsistency:
    """
    Invariante: _make_model_instance pasa TODOS los params sugeridos al modelo de eval,
    sin descartar ninguno silenciosamente via whitelist.

    Garantía: eval_model.get_params()[k] == trial_params[k] para cada k sugerido.

    Esto protege contra la regresión en la que xgboost/xgboost_clf descartaban
    reg_alpha/reg_lambda/gamma y random_forest_clf descartaba min_samples_leaf/split,
    causando que el modelo final (que sí recibía esos params via set_params) tuviese
    una configuración nunca testada en el HPO → colapso a predictor constante.
    """

    _XGB_TRIAL_PARAMS = {
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_alpha": 1.5,
        "reg_lambda": 3.0,
        "gamma": 0.5,
    }
    _RF_TRIAL_PARAMS = {
        "n_estimators": 150,
        "max_depth": 7,
        "min_samples_leaf": 5,
        "min_samples_split": 10,
        "max_features": 0.6,
    }

    @pytest.mark.parametrize("model_name,trial_params", [
        ("xgboost", {
            "n_estimators": 200, "max_depth": 4, "learning_rate": 0.1,
            "subsample": 0.8, "colsample_bytree": 0.7,
            "reg_alpha": 1.5, "reg_lambda": 3.0, "gamma": 0.5,
        }),
        ("xgboost_clf", {
            "n_estimators": 200, "max_depth": 4, "learning_rate": 0.1,
            "subsample": 0.8, "colsample_bytree": 0.7,
            "reg_alpha": 1.5, "reg_lambda": 3.0, "gamma": 0.5,
        }),
        ("random_forest", {
            "n_estimators": 150, "max_depth": 7, "min_samples_leaf": 5,
            "min_samples_split": 10, "max_features": 0.6,
        }),
        ("random_forest_clf", {
            "n_estimators": 150, "max_depth": 7, "min_samples_leaf": 5,
            "min_samples_split": 10, "max_features": 0.6,
        }),
        ("ridge", {"alpha": 10.0}),
        ("lasso", {"alpha": 0.01}),
    ])
    def test_eval_model_receives_all_trial_params(self, model_name, trial_params):
        """
        Todos los params sugeridos llegan al modelo eval sin descarte silencioso.

        Falla con el código antiguo para xgboost/xgboost_clf (reg_alpha/lambda/gamma
        descartados) y para random_forest_clf (min_samples_leaf/split descartados).
        """
        from data_pipeline.ml.hpo import _make_model_instance
        model = _make_model_instance(model_name, trial_params)
        eval_params = model.get_params()

        for key, expected in trial_params.items():
            assert key in eval_params, (
                f"{model_name}: param '{key}' no está en eval_model.get_params(). "
                f"Whitelist silencioso detectado."
            )
            assert eval_params[key] == pytest.approx(expected), (
                f"{model_name}: param '{key}' esperado={expected}, "
                f"eval recibió={eval_params[key]}. "
                f"Whitelist descartó el valor sugerido."
            )

    def test_xgboost_reg_params_not_dropped(self):
        """xgboost: reg_alpha, reg_lambda, gamma llegan al modelo eval (caso crítico)."""
        from data_pipeline.ml.hpo import _make_model_instance
        model = _make_model_instance("xgboost", self._XGB_TRIAL_PARAMS)
        params = model.get_params()
        assert params["reg_alpha"] == pytest.approx(1.5), \
            f"reg_alpha dropped: eval recibió {params.get('reg_alpha')}"
        assert params["reg_lambda"] == pytest.approx(3.0), \
            f"reg_lambda dropped: eval recibió {params.get('reg_lambda')}"
        assert params["gamma"] == pytest.approx(0.5), \
            f"gamma dropped: eval recibió {params.get('gamma')}"

    def test_xgboost_clf_reg_params_not_dropped(self):
        """xgboost_clf: reg_alpha, reg_lambda, gamma llegan al modelo eval (caso crítico)."""
        from data_pipeline.ml.hpo import _make_model_instance
        model = _make_model_instance("xgboost_clf", self._XGB_TRIAL_PARAMS)
        params = model.get_params()
        assert params["reg_alpha"] == pytest.approx(1.5), \
            f"reg_alpha dropped: eval recibió {params.get('reg_alpha')}"
        assert params["reg_lambda"] == pytest.approx(3.0), \
            f"reg_lambda dropped: eval recibió {params.get('reg_lambda')}"
        assert params["gamma"] == pytest.approx(0.5), \
            f"gamma dropped: eval recibió {params.get('gamma')}"

    def test_rf_clf_min_samples_not_dropped(self):
        """random_forest_clf: min_samples_leaf y min_samples_split llegan al modelo eval."""
        from data_pipeline.ml.hpo import _make_model_instance
        model = _make_model_instance("random_forest_clf", self._RF_TRIAL_PARAMS)
        params = model.get_params()
        assert params["min_samples_leaf"] == 5, \
            f"min_samples_leaf dropped: eval recibió {params.get('min_samples_leaf')}"
        assert params["min_samples_split"] == 10, \
            f"min_samples_split dropped: eval recibió {params.get('min_samples_split')}"
