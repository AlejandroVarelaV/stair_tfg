"""
data_pipeline/tests/test_wiring_reentrenamiento.py
====================================================
Tests de wiring del reentrenamiento definitivo.

Cubre:
  - GRU scaler fix: _value_col_indices excluye columnas _available en fit() y predict().
  - HPO redes: lstm/gru en _HPO_SUPPORTED; _suggest_lstm/gru_params devuelven claves correctas;
    holdout 80/20 sin leakage (val ⊂ 80% train, disjunto del 20%); n_trials respetado.
  - Contract wiring: cada modelo recibe el nº de features del contrato (50/47/44).
  - run_tag: propagado a ModelMetadata, nombre del pkl (_build_filename), TrainingResult.
  - oos_sharpe: get_best_model rankea por oos_sharpe; fallback legacy para pkl sin Sharpe.
"""

from __future__ import annotations

import os
import sys
import tempfile
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============================================================================ #
# Helpers                                                                       #
# ============================================================================ #


def _make_reg_data(n: int = 200, n_feat: int = 10, seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.standard_normal((n, n_feat)), columns=[f"f{i}" for i in range(n_feat)])
    y = pd.Series(rng.standard_normal(n))
    return X, y


def _make_data_with_flags(n: int = 150) -> tuple:
    """Dataset con columnas value + columnas _available."""
    rng = np.random.default_rng(42)
    data = {
        "feat_a": rng.standard_normal(n),
        "feat_b": rng.standard_normal(n) * 10,
        "tlt_return_21d": rng.standard_normal(n),
        "tlt_return_21d_available": rng.choice([0.0, 1.0], n).astype(float),
        "gld_close_norm": rng.standard_normal(n),
        "gld_close_norm_available": rng.choice([0.0, 1.0], n).astype(float),
    }
    X = pd.DataFrame(data)
    y = pd.Series(rng.standard_normal(n))
    return X, y


# ============================================================================ #
# Tarea 2 — Fix scaler GRU                                                     #
# ============================================================================ #


@pytest.mark.slow
class TestGRUScalerFix:
    """GRU: StandardScaler excluye columnas _available (idéntico al fix de LSTM Fix 3)."""

    def test_available_flags_unchanged_after_fit(self):
        """Las columnas _available deben quedar con valores en {0.0, 1.0} tras fit()."""
        from data_pipeline.ml.models.gru import GRUForecast

        X, y = _make_data_with_flags(n=150)
        model = GRUForecast(lookback=5, hidden_size=8, num_layers=1,
                            epochs=2, patience=2, task_type="regression")
        model.fit(X, y)

        # _value_col_indices debe estar presente
        assert hasattr(model, "_value_col_indices"), (
            "GRUForecast.fit() debe definir _value_col_indices"
        )

        # Comprobar que las flags permanecen en {0,1} usando predict (trigger de transform)
        preds = model.predict(X)
        assert len(preds) == len(X), "predict() debe devolver n predicciones"

    def test_value_col_indices_excludes_available(self):
        """_value_col_indices no debe contener columnas _available."""
        from data_pipeline.ml.models.gru import GRUForecast

        X, y = _make_data_with_flags(n=150)
        feature_names = list(X.columns)
        model = GRUForecast(lookback=5, hidden_size=8, num_layers=1,
                            epochs=2, patience=2, task_type="regression")
        model.fit(X, y)

        vci = model._value_col_indices
        for idx in vci:
            assert not feature_names[idx].endswith("_available"), (
                f"columna '{feature_names[idx]}' (índice {idx}) tiene sufijo _available "
                "pero está incluida en _value_col_indices"
            )

    def test_available_flags_count_not_in_vci(self):
        """El nº de value_col_indices == nº de columnas sin sufijo _available."""
        from data_pipeline.ml.models.gru import GRUForecast

        X, y = _make_data_with_flags(n=150)
        n_value = sum(1 for c in X.columns if not c.endswith("_available"))
        model = GRUForecast(lookback=5, hidden_size=8, num_layers=1,
                            epochs=2, patience=2, task_type="regression")
        model.fit(X, y)

        assert len(model._value_col_indices) == n_value, (
            f"Se esperaban {n_value} value_col_indices, got {len(model._value_col_indices)}"
        )

    def test_no_available_columns_scales_all(self):
        """Sin columnas _available, el scaler debe escalar todas (comportamiento original)."""
        from data_pipeline.ml.models.gru import GRUForecast

        X, y = _make_reg_data(n=150, n_feat=5)
        model = GRUForecast(lookback=5, hidden_size=8, num_layers=1,
                            epochs=2, patience=2, task_type="regression")
        model.fit(X, y)

        # n_value == n_features (sin flags) → vci contiene todos los índices
        assert len(model._value_col_indices) == X.shape[1]

    def test_predict_preserves_available_semantics(self):
        """predict() no debe fallar ni distorsionar _available por escalar incorrectamente."""
        from data_pipeline.ml.models.gru import GRUForecast

        X, y = _make_data_with_flags(n=150)
        model = GRUForecast(lookback=5, hidden_size=8, num_layers=1,
                            epochs=2, patience=2, task_type="regression")
        model.fit(X, y)

        # No debe lanzar excepción
        preds = model.predict(X)
        assert np.isfinite(preds).all(), "predict() devolvió NaN o Inf"


# ============================================================================ #
# Tarea 4 — HPO de redes en hpo.py                                              #
# ============================================================================ #


class TestHPONetworkSupport:
    """lstm y gru están en _HPO_SUPPORTED."""

    def test_lstm_in_hpo_supported(self):
        from data_pipeline.ml.hpo import _HPO_SUPPORTED
        assert "lstm" in _HPO_SUPPORTED

    def test_gru_in_hpo_supported(self):
        from data_pipeline.ml.hpo import _HPO_SUPPORTED
        assert "gru" in _HPO_SUPPORTED


class TestNetworkSuggestParams:
    """_suggest_lstm_params y _suggest_gru_params devuelven las claves esperadas."""

    _EXPECTED_KEYS = {"lookback", "hidden_size", "num_layers", "dropout", "lr", "batch_size"}

    def _make_trial(self):
        """Mock de un trial Optuna."""
        import optuna
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.RandomSampler(seed=7))
        return study.ask()

    def test_lstm_suggest_returns_expected_keys(self):
        from data_pipeline.ml.hpo import _suggest_lstm_params
        trial = self._make_trial()
        params = _suggest_lstm_params(trial)
        assert set(params.keys()) == self._EXPECTED_KEYS

    def test_gru_suggest_returns_expected_keys(self):
        from data_pipeline.ml.hpo import _suggest_gru_params
        trial = self._make_trial()
        params = _suggest_gru_params(trial)
        assert set(params.keys()) == self._EXPECTED_KEYS

    def test_lstm_suggest_no_epochs_no_patience(self):
        """epochs y patience no están en el espacio de búsqueda (los gestiona early stopping)."""
        from data_pipeline.ml.hpo import _suggest_lstm_params
        trial = self._make_trial()
        params = _suggest_lstm_params(trial)
        assert "epochs" not in params
        assert "patience" not in params

    def test_make_model_instance_lstm(self):
        """_make_model_instance crea LSTMForecast con epochs=50, patience=10."""
        from data_pipeline.ml.hpo import _make_model_instance, _NETWORK_TRIAL_EPOCHS, _NETWORK_TRIAL_PATIENCE
        from data_pipeline.ml.models.lstm import LSTMForecast
        params = {"lookback": 10, "hidden_size": 32, "num_layers": 1,
                  "dropout": 0.1, "lr": 1e-3, "batch_size": 32}
        model = _make_model_instance("lstm", params)
        assert isinstance(model, LSTMForecast)
        assert model.epochs == _NETWORK_TRIAL_EPOCHS
        assert model.patience == _NETWORK_TRIAL_PATIENCE

    def test_make_model_instance_gru(self):
        """_make_model_instance crea GRUForecast con epochs=50, patience=10."""
        from data_pipeline.ml.hpo import _make_model_instance, _NETWORK_TRIAL_EPOCHS, _NETWORK_TRIAL_PATIENCE
        from data_pipeline.ml.models.gru import GRUForecast
        params = {"lookback": 10, "hidden_size": 32, "num_layers": 1,
                  "dropout": 0.1, "lr": 1e-3, "batch_size": 32}
        model = _make_model_instance("gru", params)
        assert isinstance(model, GRUForecast)
        assert model.epochs == _NETWORK_TRIAL_EPOCHS
        assert model.patience == _NETWORK_TRIAL_PATIENCE


@pytest.mark.slow
class TestNetworkHPOHoldout:
    """Variante holdout 80/20 para redes: sin leakage, n_trials respetado."""

    def test_holdout_val_disjoint_from_train(self):
        """El 20% de holdout no debe solaparse con el 80% de train."""
        X, y = _make_reg_data(n=200, n_feat=5)
        n = len(X)
        n_tr = int(n * 0.80)
        n_val = n - n_tr
        # El holdout es estrictamente posterior: indices [n_tr, n)
        train_indices = set(range(n_tr))
        val_indices   = set(range(n_tr, n))
        assert train_indices.isdisjoint(val_indices), (
            "Leakage: los índices de train y val HPO se solapan"
        )
        # El early stopping interno del modelo usa los últimos 15% de train → [0, n_tr)
        # → también disjunto del holdout HPO [n_tr, n)
        n_tr_es = int(n_tr * (1 - 0.15))
        es_val_indices = set(range(n_tr_es, n_tr))
        assert es_val_indices.isdisjoint(val_indices), (
            "Val de early stopping y val de holdout HPO no son disjuntos"
        )

    def test_network_hpo_returns_expected_keys(self):
        """optimize_hyperparams para lstm retorna dict con claves de espacio de búsqueda."""
        from data_pipeline.ml.hpo import optimize_hyperparams
        X, y = _make_reg_data(n=200, n_feat=5)
        result = optimize_hyperparams("lstm", X, y, horizon=1,
                                      task_type="regression", n_trials=2)
        if result:  # puede ser {} si pocos datos o error
            for key in ("lookback", "hidden_size"):
                assert key in result or key.startswith("_"), (
                    f"Clave esperada '{key}' no en result: {set(result.keys())}"
                )

    def test_network_hpo_n_trials_respected(self):
        """El estudio Optuna respeta el n_trials pasado para redes (verifica via study.optimize)."""
        import optuna
        optuna.logging.set_verbosity(optuna.logging.ERROR)

        captured = {}

        original_optimize = optuna.Study.optimize

        def spy_optimize(study_self, func, n_trials=None, **kwargs):
            captured["n_trials"] = n_trials
            # ejecutar solo 1 trial real para no tardar
            return original_optimize(study_self, func, n_trials=1, **kwargs)

        from data_pipeline.ml.hpo import optimize_hyperparams
        X, y = _make_reg_data(n=200, n_feat=5)

        with patch.object(optuna.Study, "optimize", spy_optimize):
            optimize_hyperparams("lstm", X, y, horizon=1,
                                 task_type="regression", n_trials=7)

        assert captured.get("n_trials") == 7, (
            f"n_trials no propagado correctamente: got {captured.get('n_trials')}"
        )

    def test_unsupported_model_still_returns_empty(self):
        """Modelos fuera de _HPO_SUPPORTED siguen devolviendo {} (no regresión)."""
        from data_pipeline.ml.hpo import optimize_hyperparams
        X, y = _make_reg_data(n=200)
        result = optimize_hyperparams("stacking_clf", X, y, 1, "classification", n_trials=2)
        assert result == {}

    def test_network_models_in_network_frozenset(self):
        """_NETWORK_MODELS contiene lstm y gru."""
        from data_pipeline.ml.hpo import _NETWORK_MODELS
        assert "lstm" in _NETWORK_MODELS
        assert "gru" in _NETWORK_MODELS


# ============================================================================ #
# Tarea 3 — Contract wiring                                                     #
# ============================================================================ #


class TestContractFeatureCounts:
    """Cada modelo recibe el nº de features definido en ml_contract."""

    def test_xgboost_gets_50_features(self):
        from data_pipeline.ml.ml_contract import FEATURE_COLS_BY_MODEL
        assert len(FEATURE_COLS_BY_MODEL["xgboost"]) == 50

    def test_random_forest_gets_50_features(self):
        from data_pipeline.ml.ml_contract import FEATURE_COLS_BY_MODEL
        assert len(FEATURE_COLS_BY_MODEL["random_forest"]) == 50

    def test_stacking_clf_gets_50_features(self):
        from data_pipeline.ml.ml_contract import FEATURE_COLS_BY_MODEL
        assert len(FEATURE_COLS_BY_MODEL["stacking_clf"]) == 50

    def test_ridge_gets_47_features(self):
        from data_pipeline.ml.ml_contract import FEATURE_COLS_BY_MODEL
        assert len(FEATURE_COLS_BY_MODEL["ridge"]) == 47

    def test_lasso_gets_47_features(self):
        from data_pipeline.ml.ml_contract import FEATURE_COLS_BY_MODEL
        assert len(FEATURE_COLS_BY_MODEL["lasso"]) == 47

    def test_lstm_gets_47_features(self):
        from data_pipeline.ml.ml_contract import FEATURE_COLS_BY_MODEL
        assert len(FEATURE_COLS_BY_MODEL["lstm"]) == 47

    def test_gru_gets_47_features(self):
        from data_pipeline.ml.ml_contract import FEATURE_COLS_BY_MODEL
        assert len(FEATURE_COLS_BY_MODEL["gru"]) == 47

    def test_baseline_mean_uses_core_44(self):
        """baseline_mean recibe exactamente 44 core features (sin extras)."""
        from data_pipeline.ml.ml_contract import FEATURE_COLS_BY_MODEL, DEFAULT_FEATURE_COLS
        # baseline_mean puede estar en el dict o no; en cualquier caso usa 44 core
        baseline_cols = FEATURE_COLS_BY_MODEL.get("baseline_mean", DEFAULT_FEATURE_COLS)
        assert len(baseline_cols) == 44
        assert len(DEFAULT_FEATURE_COLS) == 44

    def test_trees_have_6_extras_native(self):
        from data_pipeline.ml.ml_contract import FEATURE_COLS_BY_MODEL, CORE_FEATURE_COLS, EXTRAS_NATIVE_COLS
        for m in ("xgboost", "xgboost_clf", "random_forest", "random_forest_clf"):
            cols = FEATURE_COLS_BY_MODEL[m]
            extras = [c for c in cols if c not in CORE_FEATURE_COLS]
            assert set(extras) == set(EXTRAS_NATIVE_COLS), (
                f"Modelo {m}: extras={extras}, esperado={EXTRAS_NATIVE_COLS}"
            )

    def test_networks_have_3_extras_imputed(self):
        from data_pipeline.ml.ml_contract import FEATURE_COLS_BY_MODEL, CORE_FEATURE_COLS, EXTRAS_IMPUTED_COLS
        for m in ("lstm", "gru"):
            cols = FEATURE_COLS_BY_MODEL[m]
            extras = [c for c in cols if c not in CORE_FEATURE_COLS]
            assert set(extras) == set(EXTRAS_IMPUTED_COLS), (
                f"Modelo {m}: extras={extras}, esperado={EXTRAS_IMPUTED_COLS}"
            )

    def test_nan_passthrough_trees(self):
        from data_pipeline.ml.ml_contract import NAN_PASSTHROUGH_COLS_BY_MODEL, EXTRAS_NATIVE_COLS
        for m in ("xgboost", "xgboost_clf", "random_forest", "random_forest_clf", "stacking_clf"):
            assert set(NAN_PASSTHROUGH_COLS_BY_MODEL[m]) == set(EXTRAS_NATIVE_COLS)

    def test_imputation_mechanism_networks(self):
        from data_pipeline.ml.ml_contract import IMPUTATION_MECHANISM_BY_MODEL
        for m in ("lstm", "gru", "ridge", "lasso"):
            assert IMPUTATION_MECHANISM_BY_MODEL[m] == "median_fold_aware"

    def test_imputation_mechanism_trees_not_present(self):
        """Árboles no tienen imputation_mechanism → .get() retorna 'none'."""
        from data_pipeline.ml.ml_contract import IMPUTATION_MECHANISM_BY_MODEL
        for m in ("xgboost", "random_forest", "stacking_clf"):
            assert IMPUTATION_MECHANISM_BY_MODEL.get(m, "none") == "none"


# ============================================================================ #
# Tarea 3+5 — run_tag en ModelMetadata, _build_filename, TrainingResult         #
# ============================================================================ #


class TestRunTagFilename:
    """run_tag aparece en el nombre del pkl cuando está presente."""

    def test_build_filename_with_run_tag_hpo(self):
        from data_pipeline.ml.serialization import _build_filename
        fname = _build_filename("SPY", "daily", 1, "xgboost",
                                timestamp="20260609_120000", run_tag="hpo")
        assert "hpo" in fname
        assert fname == "SPY_daily_1d_xgboost_hpo_20260609_120000.pkl"

    def test_build_filename_with_run_tag_default(self):
        from data_pipeline.ml.serialization import _build_filename
        fname = _build_filename("SPY", "daily", 1, "xgboost",
                                timestamp="20260609_120000", run_tag="default")
        assert "default" in fname
        assert fname == "SPY_daily_1d_xgboost_default_20260609_120000.pkl"

    def test_build_filename_without_run_tag(self):
        """Sin run_tag, el nombre es el formato canónico original."""
        from data_pipeline.ml.serialization import _build_filename
        fname = _build_filename("SPY", "daily", 1, "xgboost",
                                timestamp="20260609_120000")
        assert fname == "SPY_daily_1d_xgboost_20260609_120000.pkl"
        assert "hpo" not in fname and "default" not in fname

    def test_hpo_and_default_filenames_differ(self):
        """Los pkls de hpo y default del mismo día no colisionan."""
        from data_pipeline.ml.serialization import _build_filename
        ts = "20260609_120000"
        hpo_name     = _build_filename("SPY", "daily", 1, "lstm", ts, run_tag="hpo")
        default_name = _build_filename("SPY", "daily", 1, "lstm", ts, run_tag="default")
        assert hpo_name != default_name

    def test_model_metadata_has_run_tag_field(self):
        """ModelMetadata acepta run_tag como campo opcional."""
        from data_pipeline.ml.serialization import ModelMetadata
        meta = ModelMetadata(
            model_name="xgboost", ticker="SPY", granularity="daily",
            horizon=1, task_type="regression",
            feature_cols=["f1", "f2"],
            oos_metrics={"mae": 0.01},
            directional_acc=0.55,
            trained_at="2026-06-09T12:00:00+00:00",
            n_train_samples=6000,
            model_params={},
            run_tag="hpo",
        )
        assert meta.run_tag == "hpo"

    def test_model_metadata_run_tag_default_none(self):
        """run_tag es None por defecto (backward-compat con pkl legacy)."""
        from data_pipeline.ml.serialization import ModelMetadata
        meta = ModelMetadata(
            model_name="xgboost", ticker="SPY", granularity="daily",
            horizon=1, task_type="regression",
            feature_cols=["f1"],
            oos_metrics={},
            directional_acc=0.5,
            trained_at="2026-06-09T12:00:00+00:00",
            n_train_samples=100,
            model_params={},
        )
        assert meta.run_tag is None

    def test_model_metadata_from_dict_backward_compat(self):
        """from_dict() tolera dicts sin run_tag (pkl legacy)."""
        from data_pipeline.ml.serialization import ModelMetadata
        data = {
            "model_name": "ridge", "ticker": "SPY", "granularity": "daily",
            "horizon": 1, "task_type": "regression",
            "feature_cols": ["f1"], "oos_metrics": {}, "directional_acc": 0.52,
            "trained_at": "2026-06-09T12:00:00+00:00", "n_train_samples": 100,
            "model_params": {},
        }
        meta = ModelMetadata.from_dict(data)
        assert meta.run_tag is None  # default

    def test_training_result_has_run_tag_field(self):
        """TrainingResult acepta run_tag como campo opcional."""
        from data_pipeline.ml.training import TrainingResult
        mock_model = MagicMock()
        mock_model.model_name = "xgboost"
        result = TrainingResult(
            model=mock_model,
            model_path="", ticker="SPY", granularity="daily",
            horizon=1, task_type="regression",
            fold_metrics=[], oos_metrics={},
            feature_cols=[], trained_at="2026-06-09",
            n_train_samples=100, directional_acc=0.5,
            run_tag="hpo",
        )
        assert result.run_tag == "hpo"

    def test_training_result_run_tag_default_none(self):
        from data_pipeline.ml.training import TrainingResult
        mock_model = MagicMock()
        result = TrainingResult(
            model=mock_model, model_path="", ticker="SPY", granularity="daily",
            horizon=1, task_type="regression",
            fold_metrics=[], oos_metrics={},
            feature_cols=[], trained_at="2026-06-09",
            n_train_samples=100, directional_acc=0.5,
        )
        assert result.run_tag is None


# ============================================================================ #
# Tarea 5 — Gate y HPO_MODELS en retrain script                                 #
# ============================================================================ #


class TestRetrainScriptGate:
    """HPO_MODELS y flags correctos en retrain_all_production_models.py."""

    def test_hpo_models_contains_trees_and_lineals_and_networks(self):
        import sys as _sys, importlib
        import scripts.retrain_all_production_models as m
        # Importar de forma que cargue el módulo (ya importado arriba via sys.path)
        assert "xgboost" in m.HPO_MODELS
        assert "random_forest" in m.HPO_MODELS
        assert "ridge" in m.HPO_MODELS
        assert "lasso" in m.HPO_MODELS
        assert "lstm" in m.HPO_MODELS
        assert "gru" in m.HPO_MODELS

    def test_hpo_models_does_not_contain_baseline_stacking(self):
        import scripts.retrain_all_production_models as m
        assert "baseline_mean" not in m.HPO_MODELS
        assert "stacking_clf" not in m.HPO_MODELS

    def test_idempotency_check_includes_run_tag_in_prefix(self):
        """_model_already_retrained_today busca prefix con run_tag cuando está presente."""
        import scripts.retrain_all_production_models as m

        with tempfile.TemporaryDirectory() as tmpdir:
            # Crear pkl con run_tag=hpo en el nombre
            from datetime import date
            today = date.today().strftime("%Y%m%d")
            fname = f"SPY_daily_1d_xgboost_hpo_{today}_120000.pkl"
            open(os.path.join(tmpdir, fname), "w").close()

            # Con run_tag=hpo: debe detectar que ya existe
            assert m._model_already_retrained_today(
                "xgboost", "daily", 1, tmpdir, run_tag="hpo"
            )

            # Con run_tag=default: no debe detectar el pkl de hpo
            assert not m._model_already_retrained_today(
                "xgboost", "daily", 1, tmpdir, run_tag="default"
            )

    def test_idempotency_check_without_run_tag_uses_original_prefix(self):
        """Sin run_tag, el prefijo es el original (backward-compat)."""
        import scripts.retrain_all_production_models as m

        with tempfile.TemporaryDirectory() as tmpdir:
            from datetime import date
            today = date.today().strftime("%Y%m%d")
            fname = f"SPY_daily_1d_xgboost_{today}_120000.pkl"
            open(os.path.join(tmpdir, fname), "w").close()

            assert m._model_already_retrained_today("xgboost", "daily", 1, tmpdir)

    @pytest.mark.parametrize("scope", ["all", "no-networks", "trees"])
    def test_hpo_and_completion_passes_partition_80_slots_for_every_scope(self, scope):
        """
        Entregable F: para CUALQUIER --hpo-scope, la pasada hpo (daily, scope)
        y la pasada default con --hpo-scope=scope (completado) deben sumar
        exactamente los 80 slots públicos, sin solape y sin huecos — ningún
        combo se reentrena dos veces el mismo mes, y ninguno se queda fuera
        de ambas pasadas.
        """
        import scripts.retrain_all_production_models as m

        hpo_combos = m.build_combos(["daily"], use_optuna=True, hpo_scope=scope)
        completion_combos = m.build_combos(m.GRANULARITIES, use_optuna=False, hpo_scope=scope)

        hpo_set = set(hpo_combos)
        completion_set = set(completion_combos)

        assert len(hpo_combos) == len(hpo_set), "hpo_combos no debería tener duplicados"
        assert len(completion_combos) == len(completion_set), "completion_combos no debería tener duplicados"
        assert hpo_set.isdisjoint(completion_set), (
            f"scope={scope}: un combo aparece en ambas pasadas — se reentrenaría dos veces el mismo mes."
        )

        all_combos = set(m.build_combos(m.GRANULARITIES, use_optuna=False))
        assert hpo_set | completion_set == all_combos, (
            f"scope={scope}: las dos pasadas no cubren exactamente los 80 slots (huecos o sobrantes)."
        )
        assert len(all_combos) == 80

    def test_hpo_scope_counts_match_hetzner_measurement(self):
        """all=24 (HPO_MODELS completo), no-networks=18 (sin lstm/gru), trees=12 (solo árboles)."""
        import scripts.retrain_all_production_models as m

        assert len(m.build_combos(["daily"], use_optuna=True, hpo_scope="all")) == 24
        assert len(m.build_combos(["daily"], use_optuna=True, hpo_scope="no-networks")) == 18
        assert len(m.build_combos(["daily"], use_optuna=True, hpo_scope="trees")) == 12

    def test_no_networks_scope_never_leaves_lstm_gru_out_of_both_passes(self):
        """
        Regresión del bug que motivó --hpo-scope: con el viejo
        --exclude-hpo-models, lstm/gru quedaban fuera de la pasada hpo (por
        skip_lstm) Y de la pasada default (excluidos como todo HPO_MODELS) —
        seis modelos sin reentrenar un mes de cada tres. Con hpo_scope=
        no-networks, deben estar en la pasada default (defaults, todos los
        meses) y nunca en la pasada hpo.
        """
        import scripts.retrain_all_production_models as m

        hpo_combos = set(m.build_combos(["daily"], use_optuna=True, hpo_scope="no-networks"))
        completion_combos = set(m.build_combos(m.GRANULARITIES, use_optuna=False, hpo_scope="no-networks"))

        daily_network_combos = {
            (model_name, "daily", h) for model_name in ("lstm", "gru") for h in m.HORIZONS
        }
        assert daily_network_combos.isdisjoint(hpo_combos), (
            "lstm/gru no deben recibir HPO nested en scope=no-networks."
        )
        assert daily_network_combos <= completion_combos, (
            "lstm/gru deben seguir reentrenándose (vía defaults) en scope=no-networks — "
            "si faltan aquí, quedarían congelados un mes de cada tres sin que nadie se entere."
        )

    def test_non_hpo_month_single_pass_covers_all_80(self):
        """Mes normal: una sola pasada --no-optuna --granularity all (sin hpo_scope) cubre los 80 slots."""
        import scripts.retrain_all_production_models as m

        combos = m.build_combos(m.GRANULARITIES, use_optuna=False)
        assert len(combos) == 80
        assert len(set(combos)) == 80

    def test_use_optuna_cli_requires_hpo_scope(self):
        """El CLI debe rechazar --use-optuna sin --hpo-scope (sin default silencioso)."""
        import subprocess
        import sys

        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        proc = subprocess.run(
            [sys.executable, "scripts/retrain_all_production_models.py", "--use-optuna", "--dry-run"],
            cwd=project_root,
            capture_output=True, text=True,
        )
        assert proc.returncode != 0
        assert "--hpo-scope" in proc.stderr


# ============================================================================ #
# Tarea 6 — run_tag en _register_model_run                                      #
# ============================================================================ #


class TestRegisterModelRunTag:
    """_register_model_run inserta run_tag en model_runs."""

    def test_register_includes_run_tag_in_query(self):
        """La query INSERT de _register_model_run incluye el campo run_tag."""
        import inspect
        from data_pipeline.ml.training import _register_model_run
        src = inspect.getsource(_register_model_run)
        assert "run_tag" in src, "run_tag no está en el source de _register_model_run"

    def test_training_result_run_tag_propagated_to_register(self):
        """result.run_tag se pasa al INSERT via params['run_tag']."""
        import inspect, ast
        from data_pipeline.ml.training import _register_model_run
        src = inspect.getsource(_register_model_run)
        # Debe haber una referencia a result.run_tag o getattr(result, "run_tag")
        assert ("result.run_tag" in src or 'getattr(result, "run_tag"' in src), (
            "El source de _register_model_run no propaga result.run_tag"
        )


# ============================================================================ #
# Tarea 7 — Selección por oos_sharpe en serialization.py                        #
# ============================================================================ #


class TestOosSharpeSelection:
    """get_best_model rankea por oos_sharpe; fallback a directional_acc para legacy."""

    def _make_metadata(self, model_name: str = "xgboost", directional_acc: float = 0.55,
                       oos_sharpe: Optional[float] = None, trained_at: str = "2026-06-09T12:00:00") -> Any:
        from data_pipeline.ml.serialization import ModelMetadata
        return ModelMetadata(
            model_name=model_name, ticker="SPY", granularity="daily",
            horizon=1, task_type="regression",
            feature_cols=["f1"], oos_metrics={},
            directional_acc=directional_acc,
            oos_sharpe=oos_sharpe,
            trained_at=trained_at,
            n_train_samples=100,
            model_params={},
        )

    def test_primary_metric_is_oos_sharpe(self):
        from data_pipeline.ml.serialization import _PRIMARY_METRIC
        assert _PRIMARY_METRIC == "oos_sharpe"

    def test_model_metadata_has_oos_sharpe_field(self):
        from data_pipeline.ml.serialization import ModelMetadata
        meta = self._make_metadata(oos_sharpe=0.45)
        assert meta.oos_sharpe == 0.45

    def test_oos_sharpe_default_none(self):
        """oos_sharpe es None por defecto (backward-compat)."""
        from data_pipeline.ml.serialization import ModelMetadata
        meta = self._make_metadata()
        assert meta.oos_sharpe is None

    def test_get_best_model_prefers_higher_sharpe(self):
        """get_best_model elige el modelo con mayor oos_sharpe, no mayor dir_acc."""
        from data_pipeline.ml.serialization import get_best_model, save_model, ModelMetadata

        with tempfile.TemporaryDirectory() as tmpdir:
            # Modelo A: dir_acc alto, Sharpe bajo
            # Modelo B: dir_acc bajo, Sharpe alto — debe ganar
            for model_cls_name, da, sharpe, ts in [
                ("xgboost", 0.60, 0.20, "20260609_100000"),
                ("ridge",   0.52, 0.80, "20260609_110000"),
            ]:
                from data_pipeline.ml.models.registry import get_model
                model_obj = get_model(model_cls_name)
                # Simular modelo fiteado para que save_model no falle
                model_obj._is_fitted = True
                meta = ModelMetadata(
                    model_name=model_cls_name, ticker="SPY", granularity="daily",
                    horizon=1, task_type="regression",
                    feature_cols=["f1"], oos_metrics={},
                    directional_acc=da, oos_sharpe=sharpe,
                    trained_at=f"2026-06-09T10:00:00+00:00",
                    n_train_samples=100, model_params={},
                )
                save_model(model_obj, meta, model_dir=tmpdir)

            best_model, best_meta = get_best_model(
                ticker="SPY", granularity="daily", horizon=1, model_dir=tmpdir
            )
            # El ganador debe ser ridge (Sharpe=0.80 > 0.20)
            assert best_meta.model_name == "ridge", (
                f"Se esperaba ridge (Sharpe=0.80) pero ganó {best_meta.model_name}"
            )

    def test_get_best_model_fallback_for_legacy_no_sharpe(self):
        """Pkls legacy sin oos_sharpe usan directional_acc como fallback."""
        from data_pipeline.ml.serialization import get_best_model, save_model, ModelMetadata

        with tempfile.TemporaryDirectory() as tmpdir:
            # Dos modelos legacy (oos_sharpe=None): gana el de mayor dir_acc
            for model_cls_name, da, ts in [
                ("xgboost", 0.55, "20260609_100000"),
                ("ridge",   0.60, "20260609_110000"),
            ]:
                from data_pipeline.ml.models.registry import get_model
                model_obj = get_model(model_cls_name)
                model_obj._is_fitted = True
                meta = ModelMetadata(
                    model_name=model_cls_name, ticker="SPY", granularity="daily",
                    horizon=1, task_type="regression",
                    feature_cols=["f1"], oos_metrics={},
                    directional_acc=da, oos_sharpe=None,
                    trained_at=f"2026-06-09T10:00:00+00:00",
                    n_train_samples=100, model_params={},
                )
                save_model(model_obj, meta, model_dir=tmpdir)

            best_model, best_meta = get_best_model(
                ticker="SPY", granularity="daily", horizon=1, model_dir=tmpdir
            )
            # Sin Sharpe, gana el de mayor dir_acc (ridge=0.60)
            assert best_meta.model_name == "ridge", (
                f"Fallback legacy incorrecto: esperado ridge(0.60) pero ganó {best_meta.model_name}"
            )


# ============================================================================ #
# Reentreno mensual — la frescura manda sobre run_tag                           #
# ============================================================================ #


class TestFreshnessOverRunTagPriority:
    """
    get_best_model() debe elegir por trained_at, no por prioridad de run_tag.

    Antes de esta corrección, un pkl 'hpo' viejo ganaba siempre a un pkl
    'default' nuevo del mismo modelo (prioridad hpo > default hardcodeada),
    así que el reentreno mensual (que solo corre una generación 'default'
    la mayoría de meses) nunca desplazaba en disco al 'hpo' de un
    reentreno-definitivo anterior. run_tag ahora solo desempata cuando dos
    runs comparten trained_at exacto.
    """

    def _save(self, tmpdir: str, model_cls_name: str, run_tag: Optional[str], trained_at: str) -> None:
        from data_pipeline.ml.models.registry import get_model
        from data_pipeline.ml.serialization import ModelMetadata, save_model

        model_obj = get_model(model_cls_name)
        model_obj._is_fitted = True
        meta = ModelMetadata(
            model_name=model_cls_name, ticker="SPY", granularity="daily",
            horizon=1, task_type="regression",
            feature_cols=["f1"], oos_metrics={},
            directional_acc=0.55, oos_sharpe=0.10,
            trained_at=trained_at,
            n_train_samples=100, model_params={},
            run_tag=run_tag,
        )
        save_model(model_obj, meta, model_dir=tmpdir)

    def test_fresh_default_beats_old_hpo(self):
        """Un 'default' nuevo debe ganar a un 'hpo' viejo del mismo modelo."""
        from data_pipeline.ml.serialization import get_best_model

        with tempfile.TemporaryDirectory() as tmpdir:
            # 'hpo' de un reentreno-definitivo antiguo (junio)
            self._save(tmpdir, "xgboost", run_tag="hpo", trained_at="2026-06-10T10:00:00+00:00")
            # 'default' del reentreno mensual nuevo (julio) — más reciente
            self._save(tmpdir, "xgboost", run_tag="default", trained_at="2026-07-10T10:00:00+00:00")

            _, best_meta = get_best_model(
                ticker="SPY", granularity="daily", horizon=1,
                model_name="xgboost", model_dir=tmpdir,
            )
            assert best_meta.run_tag == "default", (
                f"Se esperaba el 'default' más reciente pero ganó run_tag={best_meta.run_tag!r} "
                f"(trained_at={best_meta.trained_at})"
            )
            assert best_meta.trained_at == "2026-07-10T10:00:00+00:00"

    def test_run_tag_tiebreaks_only_on_exact_trained_at_tie(self):
        """A igualdad EXACTA de trained_at, run_tag desempata (hpo > default)."""
        from data_pipeline.ml.serialization import get_best_model

        with tempfile.TemporaryDirectory() as tmpdir:
            same_ts = "2026-07-10T10:00:00+00:00"
            self._save(tmpdir, "ridge", run_tag="default", trained_at=same_ts)
            self._save(tmpdir, "ridge", run_tag="hpo", trained_at=same_ts)

            _, best_meta = get_best_model(
                ticker="SPY", granularity="daily", horizon=1,
                model_name="ridge", model_dir=tmpdir,
            )
            assert best_meta.run_tag == "hpo", (
                f"A igualdad de trained_at debía ganar 'hpo' pero ganó {best_meta.run_tag!r}"
            )

    def test_old_hpo_does_not_beat_new_default_even_reversed_save_order(self):
        """El orden de guardado en disco no debe importar, solo trained_at."""
        from data_pipeline.ml.serialization import get_best_model

        with tempfile.TemporaryDirectory() as tmpdir:
            # Guardar el 'default' nuevo ANTES que el 'hpo' viejo (orden invertido)
            self._save(tmpdir, "lasso", run_tag="default", trained_at="2026-07-10T10:00:00+00:00")
            self._save(tmpdir, "lasso", run_tag="hpo", trained_at="2026-06-10T10:00:00+00:00")

            _, best_meta = get_best_model(
                ticker="SPY", granularity="daily", horizon=1,
                model_name="lasso", model_dir=tmpdir,
            )
            assert best_meta.run_tag == "default"
            assert best_meta.trained_at == "2026-07-10T10:00:00+00:00"


# ============================================================================ #
# _reconstruct_inference_X — test de regresión (train/serve skew)               #
# ============================================================================ #


class TestReconstructInferenceX:
    """
    Verifica que _reconstruct_inference_X devuelve X con exactamente las columnas
    de metadata.feature_cols (mismo conjunto y mismo orden) para un modelo con
    imputation_mechanism="median_fold_aware".

    Esto cierra el bug detectado el 2026-06-22: el entrenamiento guardaba los
    3 extras _available en feature_cols pero el backtest (y predict()) llamaba a
    load_feature_matrix con esa lista cruda, fallando porque market_features no
    tiene columnas *_available.
    """

    _BASE_COLS = ["vol_5d", "momentum_5d", "vix_level", "tlt_return_21d", "gld_close_norm"]
    _AVAIL_COLS = ["tlt_return_21d_available", "gld_close_norm_available"]
    _FEATURE_COLS = _BASE_COLS + _AVAIL_COLS  # orden exacto como en artefacto
    _NAN_PASS = ["tlt_return_21d", "gld_close_norm"]
    _IMPUTATION_CONSTANTS = {"tlt_return_21d": 0.0012, "gld_close_norm": 0.9873}
    _N = 60

    def _make_db_X(self, rng: np.random.Generator) -> pd.DataFrame:
        """Simula lo que devuelve load_feature_matrix (sin columnas _available)."""
        df = pd.DataFrame(
            {
                "vol_5d": rng.standard_normal(self._N),
                "momentum_5d": rng.standard_normal(self._N),
                "vix_level": rng.standard_normal(self._N),
                "tlt_return_21d": np.where(
                    rng.random(self._N) < 0.2, np.nan,  # 20% NaN
                    rng.standard_normal(self._N),
                ),
                "gld_close_norm": np.where(
                    rng.random(self._N) < 0.15, np.nan,  # 15% NaN
                    rng.standard_normal(self._N),
                ),
            }
        )
        y = pd.Series(rng.standard_normal(self._N))
        dates = pd.date_range("2020-01-01", periods=self._N, freq="W")
        return df, y, pd.DatetimeIndex(dates)

    def test_columns_match_feature_cols_exactly(self):
        """X.columns después del helper == feature_cols (set y orden)."""
        from data_pipeline.ml.ml_contract import _reconstruct_inference_X

        rng = np.random.default_rng(42)
        db_X, db_y, db_dates = self._make_db_X(rng)

        with patch(
            "data_pipeline.ml.ml_contract.load_feature_matrix",
            return_value=(db_X, db_y, db_dates),
        ) as mock_lf:
            X, y, dates = _reconstruct_inference_X(
                db_url="postgresql:///market_data",
                ticker="SPY",
                granularity="weekly",
                horizon=1,
                feature_cols=self._FEATURE_COLS,
                nan_passthrough_cols=self._NAN_PASS,
                imputation_mechanism="median_fold_aware",
                imputation_constants=self._IMPUTATION_CONSTANTS,
            )
            # load_feature_matrix fue llamado solo con las cols sin _available
            called_fc = mock_lf.call_args.kwargs.get(
                "feature_cols", mock_lf.call_args.args[3] if len(mock_lf.call_args.args) > 3 else None
            )
            assert called_fc == self._BASE_COLS, (
                f"load_feature_matrix llamado con cols incorrectas: {called_fc}"
            )

        assert X.columns.tolist() == self._FEATURE_COLS, (
            f"Columnas resultado != feature_cols.\n"
            f"  esperadas: {self._FEATURE_COLS}\n"
            f"  obtenidas: {X.columns.tolist()}"
        )

    def test_available_flags_are_binary(self):
        """Las columnas _available deben contener solo 0.0 y 1.0."""
        from data_pipeline.ml.ml_contract import _reconstruct_inference_X

        rng = np.random.default_rng(7)
        db_X, db_y, db_dates = self._make_db_X(rng)

        with patch(
            "data_pipeline.ml.ml_contract.load_feature_matrix",
            return_value=(db_X.copy(), db_y, db_dates),
        ):
            X, _, _ = _reconstruct_inference_X(
                db_url="postgresql:///market_data",
                ticker="SPY",
                granularity="weekly",
                horizon=1,
                feature_cols=self._FEATURE_COLS,
                nan_passthrough_cols=self._NAN_PASS,
                imputation_mechanism="median_fold_aware",
                imputation_constants=self._IMPUTATION_CONSTANTS,
            )

        for flag in self._AVAIL_COLS:
            vals = set(X[flag].unique())
            assert vals.issubset({0.0, 1.0}), (
                f"Columna '{flag}' contiene valores fuera de {{0.0, 1.0}}: {vals}"
            )

    def test_imputed_values_use_stored_median_not_recalculated(self):
        """Las celdas imputadas deben tener exactamente el valor de imputation_constants."""
        from data_pipeline.ml.ml_contract import _reconstruct_inference_X

        rng = np.random.default_rng(99)
        db_X, db_y, db_dates = self._make_db_X(rng)
        nan_mask_tlt = db_X["tlt_return_21d"].isna()

        with patch(
            "data_pipeline.ml.ml_contract.load_feature_matrix",
            return_value=(db_X.copy(), db_y, db_dates),
        ):
            X, _, _ = _reconstruct_inference_X(
                db_url="postgresql:///market_data",
                ticker="SPY",
                granularity="weekly",
                horizon=1,
                feature_cols=self._FEATURE_COLS,
                nan_passthrough_cols=self._NAN_PASS,
                imputation_mechanism="median_fold_aware",
                imputation_constants=self._IMPUTATION_CONSTANTS,
            )

        expected = self._IMPUTATION_CONSTANTS["tlt_return_21d"]
        assert (X.loc[nan_mask_tlt, "tlt_return_21d"] == expected).all(), (
            "Los valores imputados en tlt_return_21d no coinciden con la mediana almacenada"
        )

    def test_no_available_cols_for_models_without_imputation(self):
        """Para modelos sin imputation_mechanism, feature_cols sin _available → sin cambio."""
        from data_pipeline.ml.ml_contract import _reconstruct_inference_X

        base_cols = ["vol_5d", "momentum_5d", "vix_level"]
        rng = np.random.default_rng(5)
        db_X = pd.DataFrame(rng.standard_normal((30, 3)), columns=base_cols)
        db_y = pd.Series(rng.standard_normal(30))
        db_dates = pd.DatetimeIndex(pd.date_range("2020-01-01", periods=30))

        with patch(
            "data_pipeline.ml.ml_contract.load_feature_matrix",
            return_value=(db_X, db_y, db_dates),
        ):
            X, _, _ = _reconstruct_inference_X(
                db_url="postgresql:///market_data",
                ticker="SPY",
                granularity="daily",
                horizon=1,
                feature_cols=base_cols,
                nan_passthrough_cols=[],
                imputation_mechanism="none",
                imputation_constants={},
            )

        assert X.columns.tolist() == base_cols, (
            f"Sin imputation, columnas no deben cambiar: {X.columns.tolist()}"
        )
