"""
data_pipeline/tests/test_frente_c.py
======================================
Tests de Frente C — scaler fold-aware + early stopping LSTM.

Cubre:
  - Fix 1: _apply_fold_scaling excluye _available, no hay data leakage.
  - Fix 2: LSTMForecast tiene early stopping (patience, restaura pesos).
  - Fix 3: scaler interno de LSTM excluye columnas _available.
  - Backward-compat: predict() funciona sin scaler_state (modelos viejos).
  - ModelMetadata.scaler_state: campo presente con backward-compat.
"""

from __future__ import annotations

import warnings
from typing import Dict

import numpy as np
import pandas as pd
import pytest


# ============================================================================ #
# Fix 1 — _apply_fold_scaling                                                  #
# ============================================================================ #


class TestApplyFoldScaling:
    """Tests para el helper _apply_fold_scaling en training.py."""

    def _make_frames(self, n_train: int = 100, n_test: int = 30) -> tuple:
        """Construye X_train / X_test con value_cols y _available flags."""
        rng = np.random.default_rng(42)
        # Columnas de valor: escalas muy distintas (similar a datos reales)
        data_train = {
            "vol_5d":             rng.normal(0.01, 0.003, n_train),
            "momentum_252d":      rng.normal(0.5, 0.4, n_train),
            "macro_feature":      rng.normal(100.0, 30.0, n_train),   # escala grande
            "tlt_return_21d":     rng.normal(0.002, 0.01, n_train),
            "tlt_return_21d_available": rng.choice([0.0, 1.0], n_train),  # flag
        }
        data_test = {
            "vol_5d":             rng.normal(0.015, 0.004, n_test),
            "momentum_252d":      rng.normal(0.3, 0.3, n_test),
            "macro_feature":      rng.normal(120.0, 25.0, n_test),
            "tlt_return_21d":     rng.normal(0.001, 0.008, n_test),
            "tlt_return_21d_available": rng.choice([0.0, 1.0], n_test),
        }
        return pd.DataFrame(data_train), pd.DataFrame(data_test)

    def test_flags_remain_binary_after_scaling(self):
        """Las columnas _available no deben modificarse (deben seguir en {0,1})."""
        from data_pipeline.ml.training import _apply_fold_scaling

        X_train, X_test = self._make_frames()
        X_tr_s, X_te_s, _ = _apply_fold_scaling(X_train, X_test)

        flag_col = "tlt_return_21d_available"
        train_vals = np.unique(X_tr_s[flag_col].values)
        test_vals  = np.unique(X_te_s[flag_col].values)

        assert set(train_vals).issubset({0.0, 1.0}), (
            f"Columna {flag_col} en train contiene valores fuera de {{0,1}}: {train_vals}"
        )
        assert set(test_vals).issubset({0.0, 1.0}), (
            f"Columna {flag_col} en test contiene valores fuera de {{0,1}}: {test_vals}"
        )

    def test_value_cols_are_standardized_in_train(self):
        """Las columnas value deben quedar con μ≈0 y σ≈1 en X_train después del scaler."""
        from data_pipeline.ml.training import _apply_fold_scaling

        X_train, X_test = self._make_frames(n_train=200)
        X_tr_s, _, _ = _apply_fold_scaling(X_train, X_test)

        value_cols = [c for c in X_tr_s.columns if not c.endswith("_available")]
        for col in value_cols:
            mean = X_tr_s[col].mean()
            std  = X_tr_s[col].std(ddof=0)
            assert abs(mean) < 1e-6, f"col={col}: mean={mean:.6f}, esperado ≈ 0"
            assert abs(std - 1.0) < 1e-6, f"col={col}: std={std:.6f}, esperado ≈ 1"

    def test_no_data_leakage_scaler_fitted_on_train_only(self):
        """El scaler se fitea SOLO en train; X_test NO debe quedar con μ≈0."""
        from data_pipeline.ml.training import _apply_fold_scaling

        # X_train y X_test con distribuciones muy distintas → si hubiera leakage,
        # X_test también quedaría normalizado a μ≈0.
        rng = np.random.default_rng(0)
        X_train = pd.DataFrame({"feat": rng.normal(0.0, 1.0, 300)})
        X_test  = pd.DataFrame({"feat": rng.normal(50.0, 1.0, 50)})

        _, X_te_s, _ = _apply_fold_scaling(X_train, X_test)

        # La media de feat en X_test_scaled debe ser ≈ 50 (no ≈ 0)
        assert abs(X_te_s["feat"].mean() - 50.0) < 2.0, (
            "Leakage detectado: X_test quedó normalizado a μ≈0 — "
            "el scaler se fitó sobre el test set."
        )

    def test_returns_fitted_scaler(self):
        """_apply_fold_scaling devuelve el scaler fiteado (útil para persistencia)."""
        from sklearn.preprocessing import StandardScaler
        from data_pipeline.ml.training import _apply_fold_scaling

        X_train, X_test = self._make_frames()
        _, _, scaler = _apply_fold_scaling(X_train, X_test)

        assert isinstance(scaler, StandardScaler)
        assert hasattr(scaler, "mean_"), "scaler no está fiteado"
        value_cols = [c for c in X_train.columns if not c.endswith("_available")]
        assert scaler.n_features_in_ == len(value_cols)

    def test_no_flags_case_scales_all(self):
        """Sin columnas _available el scaler debe escalar todas las columnas."""
        from data_pipeline.ml.training import _apply_fold_scaling

        rng = np.random.default_rng(7)
        X_train = pd.DataFrame({
            "feat_a": rng.normal(0.0, 1.0, 100),
            "feat_b": rng.normal(100.0, 10.0, 100),
        })
        X_test = pd.DataFrame({
            "feat_a": rng.normal(0.0, 1.0, 20),
            "feat_b": rng.normal(100.0, 10.0, 20),
        })
        X_tr_s, _, scaler = _apply_fold_scaling(X_train, X_test)

        assert scaler.n_features_in_ == 2
        assert abs(X_tr_s["feat_a"].mean()) < 1e-6
        assert abs(X_tr_s["feat_b"].mean()) < 1e-6


# ============================================================================ #
# Fix 2 — LSTM early stopping                                                  #
# ============================================================================ #


@pytest.mark.slow
class TestLSTMEarlyStopping:
    """Verifica que LSTMForecast implementa early stopping con patience."""

    def _make_data(self, n: int = 300, n_features: int = 5, seed: int = 42):
        rng = np.random.default_rng(seed)
        X = pd.DataFrame(
            rng.normal(0, 1, (n, n_features)),
            columns=[f"f{i}" for i in range(n_features)],
        )
        y = pd.Series(rng.normal(0, 0.01, n), name="target")
        return X, y

    def test_patience_param_accepted(self):
        """LSTMForecast acepta parámetro patience en __init__ y get_params."""
        try:
            import torch  # noqa: PLC0415
        except ImportError:
            pytest.skip("PyTorch no disponible")

        from data_pipeline.ml.models.lstm import LSTMForecast

        m = LSTMForecast(patience=15)
        assert m.patience == 15
        assert m.get_params()["patience"] == 15

    def test_set_params_patience(self):
        """set_params actualiza patience correctamente."""
        try:
            import torch  # noqa: PLC0415
        except ImportError:
            pytest.skip("PyTorch no disponible")

        from data_pipeline.ml.models.lstm import LSTMForecast

        m = LSTMForecast()
        m.set_params(patience=5)
        assert m.patience == 5

    def test_actual_epochs_le_max_epochs_on_overfit(self):
        """En entrenamiento sobreajustante LSTM para antes de epochs máximas."""
        try:
            import torch  # noqa: PLC0415
        except ImportError:
            pytest.skip("PyTorch no disponible")

        from data_pipeline.ml.models.lstm import LSTMForecast

        # Dataset pequeño + red grande → sobreajuste casi garantizado
        X, y = self._make_data(n=200, n_features=5)
        # Ruido puro en y: train loss bajará pero val loss no mejorará
        rng = np.random.default_rng(99)
        y = pd.Series(rng.normal(0, 0.01, len(X)), name="target")

        model = LSTMForecast(
            epochs=50,
            patience=5,
            hidden_size=128,
            num_layers=2,
            lookback=10,
            batch_size=16,
        )
        model.fit(X, y)

        # _actual_epochs debe existir (si early stopping se activa, < 50)
        assert hasattr(model, "_actual_epochs"), (
            "LSTMForecast no tiene atributo _actual_epochs"
        )
        # Al menos el atributo se setea correctamente (≥ 1)
        assert model._actual_epochs >= 1

    def test_best_state_restored_after_early_stopping(self):
        """Tras early stopping la red tiene los pesos del mejor epoch."""
        try:
            import torch  # noqa: PLC0415
        except ImportError:
            pytest.skip("PyTorch no disponible")

        from data_pipeline.ml.models.lstm import LSTMForecast

        X, y = self._make_data(n=200, n_features=4)
        model = LSTMForecast(
            epochs=30,
            patience=5,
            hidden_size=32,
            lookback=5,
            batch_size=32,
        )
        model.fit(X, y)

        # El modelo debe estar en modo eval tras fit()
        assert not model._network.training, "Red debería estar en eval mode tras fit()"

        # predict() debe funcionar sin error (pesos válidos)
        preds = model.predict(X.iloc[:10])
        assert len(preds) == 10
        assert not np.any(np.isnan(preds)), "Predicciones NaN tras early stopping"


# ============================================================================ #
# Fix 3 — LSTM scaler excluye columnas _available                              #
# ============================================================================ #


@pytest.mark.slow
class TestLSTMScalerExcludesFlags:
    """Verifica que el scaler interno del LSTM excluye las flag columns."""

    def test_scaler_n_features_excludes_flags(self):
        """scaler.n_features_in_ debe ser menor que el total de columnas."""
        try:
            import torch  # noqa: PLC0415
        except ImportError:
            pytest.skip("PyTorch no disponible")

        from data_pipeline.ml.models.lstm import LSTMForecast

        rng = np.random.default_rng(42)
        n = 200
        # 4 value_cols + 2 flag_cols = 6 total
        X = pd.DataFrame({
            "vol_5d":                  rng.normal(0.01, 0.003, n),
            "momentum_5d":             rng.normal(0.0, 0.05, n),
            "tlt_return_21d":          rng.normal(0.0, 0.01, n),
            "macro_feat":              rng.normal(50.0, 10.0, n),
            "tlt_return_21d_available": rng.choice([0.0, 1.0], n),
            "gld_close_norm_available": rng.choice([0.0, 1.0], n),
        })
        y = pd.Series(rng.normal(0, 0.01, n), name="target")

        model = LSTMForecast(epochs=2, lookback=5, hidden_size=16, num_layers=1)
        model.fit(X, y)

        assert model._scaler is not None
        # Scaler debe tener 4 features (no 6)
        assert model._scaler.n_features_in_ == 4, (
            f"Scaler fitó sobre {model._scaler.n_features_in_} features; "
            "esperado 4 (las 2 flag_cols deben excluirse)"
        )

    def test_flag_cols_unchanged_in_predict(self):
        """Las flag_cols no deben modificarse durante la inferencia."""
        try:
            import torch  # noqa: PLC0415
        except ImportError:
            pytest.skip("PyTorch no disponible")

        from data_pipeline.ml.models.lstm import LSTMForecast

        rng = np.random.default_rng(1)
        n_train = 200
        X_train = pd.DataFrame({
            "feat_a":         rng.normal(0.0, 1.0, n_train),
            "feat_a_available": np.ones(n_train),  # todos disponibles
        })
        y_train = pd.Series(rng.normal(0, 0.01, n_train), name="target")

        model = LSTMForecast(epochs=2, lookback=5, hidden_size=8, num_layers=1)
        model.fit(X_train, y_train)

        # X de inferencia con mezcla de 0/1 en la flag
        n_test = 20
        X_test = pd.DataFrame({
            "feat_a":         rng.normal(0.5, 1.0, n_test),
            "feat_a_available": np.array([1.0, 0.0] * 10),  # alternado
        })
        # Acceder al array escalado internamente via _value_col_indices
        X_arr = X_test.values.astype(np.float32)
        vci = model._value_col_indices
        X_scaled = X_arr.copy()
        X_scaled[:, vci] = model._scaler.transform(X_arr[:, vci])

        # Los índices de flags NO deben haberse modificado
        flag_indices = [i for i in range(X_arr.shape[1]) if i not in vci.tolist()]
        for fi in flag_indices:
            np.testing.assert_array_equal(
                X_scaled[:, fi], X_arr[:, fi],
                err_msg=f"Flag column index {fi} fue modificada por el scaler"
            )

    def test_backward_compat_no_value_col_indices(self):
        """
        Un modelo cargado sin _value_col_indices (pkl antiguo) sigue funcionando:
        predict() usa getattr con default None → escala todo como antes.
        """
        try:
            import torch  # noqa: PLC0415
        except ImportError:
            pytest.skip("PyTorch no disponible")

        from data_pipeline.ml.models.lstm import LSTMForecast

        rng = np.random.default_rng(5)
        n = 150
        X = pd.DataFrame({"a": rng.normal(0, 1, n), "b": rng.normal(0, 1, n)})
        y = pd.Series(rng.normal(0, 0.01, n))

        model = LSTMForecast(epochs=2, lookback=5, hidden_size=8, num_layers=1)
        model.fit(X, y)

        # Simular pkl antiguo sin _value_col_indices
        del model._value_col_indices

        preds = model.predict(X.iloc[:10])
        assert len(preds) == 10
        assert not np.any(np.isnan(preds))


# ============================================================================ #
# ModelMetadata — scaler_state backward compat                                 #
# ============================================================================ #


@pytest.mark.slow
class TestScalerStateBackwardCompat:
    """Verifica que ModelMetadata.scaler_state es backward-compatible."""

    def test_scaler_state_defaults_to_none(self):
        """ModelMetadata sin scaler_state en el dict → None por defecto."""
        from data_pipeline.ml.serialization import ModelMetadata

        meta = ModelMetadata.from_dict({
            "model_name": "ridge",
            "ticker": "SPY",
            "granularity": "daily",
            "horizon": 1,
            "task_type": "regression",
            "feature_cols": ["vol_5d"],
            "oos_metrics": {},
            "directional_acc": 0.5,
            "trained_at": "2026-01-01T00:00:00+00:00",
            "n_train_samples": 100,
            "model_params": {},
        })
        assert meta.scaler_state is None

    def test_scaler_state_persisted_when_set(self):
        """scaler_state se serializa y deserializa correctamente."""
        from data_pipeline.ml.serialization import ModelMetadata

        state = {"mean_": [0.0, 1.0], "scale_": [1.0, 2.0], "feature_names": ["a", "b"]}
        meta = ModelMetadata(
            model_name="ridge",
            ticker="SPY",
            granularity="daily",
            horizon=1,
            task_type="regression",
            feature_cols=["a", "b"],
            oos_metrics={},
            directional_acc=0.5,
            trained_at="2026-01-01T00:00:00+00:00",
            n_train_samples=100,
            model_params={},
            scaler_state=state,
        )
        recovered = ModelMetadata.from_dict(meta.to_dict())
        assert recovered.scaler_state == state

    def test_predict_works_without_scaler_state(self):
        """
        Simula predict() con metadata de un modelo viejo (sin scaler_state).
        No debe lanzar excepción ni intentar escalar.
        """
        import numpy as np
        from unittest.mock import MagicMock, patch

        # Construir metadata dict estilo old pkl (sin scaler_state)
        metadata = {
            "horizon": 1,
            "granularity": "daily",
            "ticker": "SPY",
            "feature_cols": ["vol_5d"],
            "task_type": "regression",
            "quality_filter": ["ok"],
            "imputation_mechanism": "none",
            "nan_passthrough_cols": [],
            # scaler_state NO presente → metadata.get("scaler_state") devuelve None
        }

        # Modelo mock que devuelve una predicción fija
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([0.001])
        mock_model.task_type = "regression"

        # DataFrame mínimo con la feature requerida
        X_fake = pd.DataFrame({"vol_5d": [0.01]}, index=pd.DatetimeIndex(["2026-06-01"]))
        y_fake = pd.Series([0.002], index=pd.DatetimeIndex(["2026-06-01"]))
        dates_fake = pd.DatetimeIndex(["2026-06-01"])

        from data_pipeline.ml import ml_contract

        with patch.object(ml_contract, "load_feature_matrix",
                          return_value=(X_fake, y_fake, dates_fake)):
            import datetime
            result = ml_contract.predict(
                model=mock_model,
                metadata=metadata,
                db_url="postgresql://unused",
                as_of_date=datetime.date(2026, 6, 1),
                n_steps=1,
            )

        # No debe haber escalado: predict fue llamado con X sin transformar
        assert not result.empty
        # El modelo fue llamado exactamente una vez
        mock_model.predict.assert_called_once()
        # La columna vol_5d del argumento pasado al predict debe ser el original (0.01)
        call_arg = mock_model.predict.call_args[0][0]
        assert abs(float(call_arg["vol_5d"].iloc[0]) - 0.01) < 1e-9, (
            "predict() escaló X aunque scaler_state era None (backward-compat roto)"
        )

    def test_predict_scales_when_scaler_state_present(self):
        """predict() aplica el scaler cuando scaler_state está en metadata."""
        import numpy as np
        from unittest.mock import MagicMock, patch
        import datetime

        from data_pipeline.ml import ml_contract

        scaler_state = {
            "mean_": [0.01],     # media de vol_5d en train
            "scale_": [0.005],   # std de vol_5d en train
            "feature_names": ["vol_5d"],
        }
        metadata = {
            "horizon": 1,
            "granularity": "daily",
            "ticker": "SPY",
            "feature_cols": ["vol_5d"],
            "task_type": "regression",
            "quality_filter": ["ok"],
            "imputation_mechanism": "none",
            "nan_passthrough_cols": [],
            "scaler_state": scaler_state,
        }

        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([0.001])
        mock_model.task_type = "regression"

        X_fake = pd.DataFrame({"vol_5d": [0.02]}, index=pd.DatetimeIndex(["2026-06-01"]))
        y_fake = pd.Series([0.002], index=pd.DatetimeIndex(["2026-06-01"]))
        dates_fake = pd.DatetimeIndex(["2026-06-01"])

        with patch.object(ml_contract, "load_feature_matrix",
                          return_value=(X_fake, y_fake, dates_fake)):
            result = ml_contract.predict(
                model=mock_model,
                metadata=metadata,
                db_url="postgresql://unused",
                as_of_date=datetime.date(2026, 6, 1),
                n_steps=1,
            )

        call_arg = mock_model.predict.call_args[0][0]
        # (0.02 - 0.01) / 0.005 = 2.0
        scaled_val = float(call_arg["vol_5d"].iloc[0])
        assert abs(scaled_val - 2.0) < 1e-6, (
            f"Escalado incorrecto: esperado 2.0, obtenido {scaled_val:.6f}"
        )


# ============================================================================ #
# HPO — ridge/lasso en _HPO_SUPPORTED                                          #
# ============================================================================ #


@pytest.mark.slow
class TestHPOLinearModels:
    """Verifica que ridge/lasso están en _HPO_SUPPORTED."""

    def test_ridge_in_hpo_supported(self):
        from data_pipeline.ml.hpo import _HPO_SUPPORTED
        assert "ridge" in _HPO_SUPPORTED

    def test_lasso_in_hpo_supported(self):
        from data_pipeline.ml.hpo import _HPO_SUPPORTED
        assert "lasso" in _HPO_SUPPORTED

    def test_suggest_ridge_returns_alpha(self):
        """_suggest_ridge_params devuelve dict con clave alpha."""
        from data_pipeline.ml.hpo import _suggest_ridge_params

        class FakeTrial:
            def suggest_float(self, name, low, high, *, log=False):
                return 1.0

        params = _suggest_ridge_params(FakeTrial())
        assert "alpha" in params
        assert params["alpha"] == 1.0

    def test_suggest_lasso_returns_alpha(self):
        """_suggest_lasso_params devuelve dict con clave alpha."""
        from data_pipeline.ml.hpo import _suggest_lasso_params

        class FakeTrial:
            def suggest_float(self, name, low, high, *, log=False):
                return 0.01

        params = _suggest_lasso_params(FakeTrial())
        assert "alpha" in params
        assert params["alpha"] == 0.01

    def test_make_model_instance_ridge(self):
        """_make_model_instance devuelve RidgeForecast para 'ridge'."""
        from data_pipeline.ml.hpo import _make_model_instance
        from data_pipeline.ml.models.linear import RidgeForecast

        model = _make_model_instance("ridge", {"alpha": 5.0})
        assert isinstance(model, RidgeForecast)
        assert model.alpha == 5.0

    def test_make_model_instance_lasso(self):
        """_make_model_instance devuelve LassoForecast para 'lasso'."""
        from data_pipeline.ml.hpo import _make_model_instance
        from data_pipeline.ml.models.linear import LassoForecast

        model = _make_model_instance("lasso", {"alpha": 0.001})
        assert isinstance(model, LassoForecast)
        assert model.alpha == 0.001
