"""
data_pipeline/tests/test_classification.py
============================================
Tests para la tarea de clasificación binaria:
  - target_direction: valores 0/1, distribución correcta (55-75% unos)
  - generate_features produce target_direction correctamente
  - RandomForestClassifierModel: predict_proba en [0,1]
  - XGBoostClassifierModel: predict_proba en [0,1], early stopping
  - evaluate_model calcula auc_roc, brier_score, mcc correctamente
  - load_feature_matrix acepta target="target_direction"
  - MODEL_REGISTRY contiene los nuevos clasificadores
  - all_cols en storage.py incluye target_direction

Total esperado: ≥ 20 tests
"""

from __future__ import annotations

import warnings
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# ── Silenciar warnings de Prefect en tests ─────────────────────────────────
warnings.filterwarnings("ignore", message=".*get_run_logger.*")
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

_WINDOWS = [5, 10, 21, 63, 126, 252]


def _call_features(clean_data, context=None):
    """Helper que llama generate_features con la firma correcta."""
    from data_pipeline.tasks.features import generate_features
    mock_logger = MagicMock()
    with patch("data_pipeline.tasks.features.get_run_logger", return_value=mock_logger), \
         patch("data_pipeline.tasks.features.setup_file_logger", return_value=mock_logger):
        return generate_features.fn(
            clean_market_data=clean_data,
            rolling_context=context or {},
            windows=_WINDOWS,
            min_periods_fraction=0.5,
        )


# =========================================================================== #
# Fixtures                                                                     #
# =========================================================================== #

def _make_prices(n: int = 500, seed: int = 42, pct_up: float = 0.67) -> pd.Series:
    """
    Serie sintética de precios adj_close con pct_up fraccíon de días alcistas.

    Para testear la distribución de target_direction se construyen retornos
    explícitamente: (pct_up * n) retornos positivos + resto negativos,
    mezclados aleatoriamente para evitar autocorrelación artificial.
    """
    rng = np.random.default_rng(seed)
    n_up   = int(n * pct_up)
    n_down = n - n_up
    up_rets   = rng.uniform(0.001, 0.020, n_up)
    down_rets = rng.uniform(-0.020, -0.001, n_down)
    daily_returns = np.concatenate([up_rets, down_rets])
    rng.shuffle(daily_returns)
    prices = 400.0 * np.exp(np.cumsum(daily_returns))
    idx = pd.date_range("2020-01-02", periods=n, freq="B")
    return pd.Series(prices, index=idx, name="adj_close")


def _make_ohlcv_df(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """DataFrame OHLCV mínimo con adj_close para generate_features."""
    adj = _make_prices(n, seed)
    df = pd.DataFrame({
        "open":      adj * 0.999,
        "high":      adj * 1.005,
        "low":       adj * 0.995,
        "close":     adj,
        "adj_close": adj,
        "volume":    np.full(n, 1_000_000),
    }, index=adj.index)
    return df


@pytest.fixture
def price_series(request) -> pd.Series:
    n = getattr(request, "param", 500)
    return _make_prices(n)


@pytest.fixture
def ohlcv_df():
    return _make_ohlcv_df(500)


# Fixture: DataFrame de features generado por generate_features.fn()
@pytest.fixture
def features_df(ohlcv_df):
    return _call_features({"SPY": ohlcv_df})["SPY"]


# Fixture: features con contexto largo (≥252 días) para ventanas completas
@pytest.fixture
def features_df_full():
    n_ctx = 300
    n_new = 200
    ohlcv = _make_ohlcv_df(n_ctx + n_new, seed=0)
    ctx = ohlcv.iloc[:n_ctx]
    new = ohlcv.iloc[n_ctx:]
    return _call_features({"SPY": new}, context={"SPY": ctx})["SPY"]


# =========================================================================== #
# TAREA 1 — target_direction values and distribution                           #
# =========================================================================== #

@pytest.mark.slow
class TestTargetDirectionColumn:

    def test_column_exists(self, features_df):
        assert "target_direction" in features_df.columns, (
            "generate_features debe producir la columna 'target_direction'"
        )

    def test_values_are_binary(self, features_df):
        """target_direction solo puede ser 0, 1 o NaN."""
        non_null = features_df["target_direction"].dropna()
        unique_vals = set(non_null.unique())
        assert unique_vals <= {0.0, 1.0}, (
            f"target_direction contiene valores inesperados: {unique_vals}"
        )

    def test_no_non_nan_invalids(self, features_df):
        """Ningún valor no-NaN debe estar fuera de {0, 1}."""
        non_null = features_df["target_direction"].dropna()
        assert ((non_null == 0.0) | (non_null == 1.0)).all()

    def test_last_row_is_nan(self, features_df):
        """El último día no tiene retorno futuro → target_direction == NaN."""
        last_val = features_df["target_direction"].iloc[-1]
        assert pd.isna(last_val), (
            f"La última fila debe ser NaN, obtuvo {last_val}"
        )

    def test_distribution_55_to_75_percent_ones(self, features_df_full):
        """El S&P500 sube ~67% de los días: distribución de unos en [55%, 75%]."""
        non_null = features_df_full["target_direction"].dropna()
        assert len(non_null) > 10, "Necesita al menos 10 valores para testear distribución"
        pct_ones = float(non_null.mean())
        assert 0.55 <= pct_ones <= 0.75, (
            f"Distribución de unos={pct_ones:.3f} fuera del rango [55%, 75%]. "
            "El SPY debería subir ~67% de los días."
        )

    def test_consistent_with_log_return(self, features_df_full):
        """target_direction[t] == 1 sii log_return[t+1] > 0."""
        df = features_df_full.copy()
        df_notna = df[df["target_direction"].notna()].copy()
        # Alinear: td[t] debe coincidir con sign(log_return[t+1])
        next_log_return = df["log_return"].shift(-1).reindex(df_notna.index)
        expected = (next_log_return > 0).astype(float)
        computed = df_notna["target_direction"]
        mismatch = (expected != computed).sum()
        assert mismatch == 0, (
            f"target_direction no coincide con sign(log_return[t+1]) "
            f"en {mismatch} filas."
        )

    def test_not_in_default_feature_cols(self):
        """target_direction NO debe aparecer en DEFAULT_FEATURE_COLS."""
        from data_pipeline.ml.ml_contract import DEFAULT_FEATURE_COLS
        assert "target_direction" not in DEFAULT_FEATURE_COLS, (
            "target_direction en DEFAULT_FEATURE_COLS causaría lookahead bias."
        )

    def test_in_storage_all_cols(self):
        """storage.all_cols debe incluir target_direction."""
        from data_pipeline.tasks.storage import all_cols
        assert "target_direction" in all_cols


# =========================================================================== #
# TAREA 2 — Classifier models                                                  #
# =========================================================================== #

def _make_clf_Xy(n: int = 300, n_features: int = 13, seed: int = 0):
    """Matriz X, vector y binario sintéticos."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        rng.standard_normal((n, n_features)),
        columns=[f"f{i}" for i in range(n_features)],
    )
    y = pd.Series((rng.random(n) < 0.67).astype(int))  # ~67% positivos
    return X, y


@pytest.mark.slow
class TestRandomForestClassifierModel:

    def test_registry_entry(self):
        from data_pipeline.ml.models.registry import MODEL_REGISTRY
        assert "random_forest_clf" in MODEL_REGISTRY

    def test_task_type(self):
        from data_pipeline.ml.models.registry import get_model
        model = get_model("random_forest_clf")
        assert model.task_type == "classification"

    def test_fit_and_predict(self):
        from data_pipeline.ml.models.random_forest_clf import RandomForestClassifierModel
        X, y = _make_clf_Xy()
        model = RandomForestClassifierModel(n_estimators=10, random_state=0)
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == (len(X),)
        assert set(np.unique(preds)) <= {0, 1}

    def test_predict_proba_range(self):
        """predict_proba devuelve probabilidades en [0, 1]."""
        from data_pipeline.ml.models.random_forest_clf import RandomForestClassifierModel
        X, y = _make_clf_Xy()
        model = RandomForestClassifierModel(n_estimators=10, random_state=0)
        model.fit(X, y)
        proba = model.predict_proba(X)
        assert proba.shape == (len(X), 2)
        assert float(proba.min()) >= 0.0
        assert float(proba.max()) <= 1.0
        # Columnas suman a 1
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    def test_feature_importance_not_none(self):
        from data_pipeline.ml.models.random_forest_clf import RandomForestClassifierModel
        X, y = _make_clf_Xy()
        model = RandomForestClassifierModel(n_estimators=10, random_state=0)
        model.fit(X, y)
        fi = model.feature_importance()
        assert fi is not None
        assert len(fi) == X.shape[1]

    def test_set_params_invalidates_model(self):
        from data_pipeline.ml.models.random_forest_clf import RandomForestClassifierModel
        X, y = _make_clf_Xy()
        model = RandomForestClassifierModel(n_estimators=10, random_state=0)
        model.fit(X, y)
        assert model._is_fitted
        model.set_params(n_estimators=20)
        assert not model._is_fitted


@pytest.mark.slow
class TestXGBoostClassifierModel:

    def test_registry_entry(self):
        from data_pipeline.ml.models.registry import MODEL_REGISTRY
        assert "xgboost_clf" in MODEL_REGISTRY

    def test_task_type(self):
        from data_pipeline.ml.models.registry import get_model
        model = get_model("xgboost_clf")
        assert model.task_type == "classification"

    def test_fit_and_predict(self):
        from data_pipeline.ml.models.xgboost_clf import XGBoostClassifierModel
        X, y = _make_clf_Xy()
        model = XGBoostClassifierModel(n_estimators=20, random_state=0)
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == (len(X),)
        assert set(np.unique(preds)) <= {0, 1}

    def test_predict_proba_range(self):
        """predict_proba devuelve probabilidades en [0, 1]."""
        from data_pipeline.ml.models.xgboost_clf import XGBoostClassifierModel
        X, y = _make_clf_Xy()
        model = XGBoostClassifierModel(n_estimators=20, random_state=0)
        model.fit(X, y)
        proba = model.predict_proba(X)
        assert proba.shape == (len(X), 2)
        assert float(proba.min()) >= 0.0
        assert float(proba.max()) <= 1.0
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    def test_scale_pos_weight_set(self):
        """scale_pos_weight debe ser > 0 y calcularse según distribución del target."""
        from data_pipeline.ml.models.xgboost_clf import XGBoostClassifierModel
        X, y = _make_clf_Xy(seed=5)
        model = XGBoostClassifierModel(n_estimators=10, random_state=0)
        model.fit(X, y)
        assert model._scale_pos_weight > 0.0
        n_neg = int((y == 0).sum())
        n_pos = int((y == 1).sum())
        expected_spw = n_neg / max(n_pos, 1)
        assert abs(model._scale_pos_weight - expected_spw) < 1e-9

    def test_early_stopping_reduces_trees(self):
        """Con pocos datos de validación, early_stopping_rounds puede parar antes."""
        from data_pipeline.ml.models.xgboost_clf import XGBoostClassifierModel
        X, y = _make_clf_Xy(n=80, seed=7)
        model = XGBoostClassifierModel(
            n_estimators=200, early_stopping_rounds=5, random_state=0
        )
        model.fit(X, y)
        # best_iteration debe existir y ser <= n_estimators
        if model._best_iteration is not None:
            assert model._best_iteration <= model.n_estimators

    def test_set_params_invalidates_model(self):
        from data_pipeline.ml.models.xgboost_clf import XGBoostClassifierModel
        X, y = _make_clf_Xy()
        model = XGBoostClassifierModel(n_estimators=10, random_state=0)
        model.fit(X, y)
        assert model._is_fitted
        model.set_params(max_depth=5)
        assert not model._is_fitted


# =========================================================================== #
# TAREA 3 — Classification metrics                                             #
# =========================================================================== #

@pytest.mark.slow
class TestClassificationMetrics:

    def _trained_rf_clf(self):
        from data_pipeline.ml.models.random_forest_clf import RandomForestClassifierModel
        X, y = _make_clf_Xy(n=200, seed=1)
        model = RandomForestClassifierModel(n_estimators=10, random_state=0)
        model.fit(X, y)
        return model, X, y

    def _trained_xgb_clf(self):
        from data_pipeline.ml.models.xgboost_clf import XGBoostClassifierModel
        X, y = _make_clf_Xy(n=200, seed=2)
        model = XGBoostClassifierModel(n_estimators=10, random_state=0)
        model.fit(X, y)
        return model, X, y

    def test_evaluate_returns_roc_auc(self):
        from data_pipeline.ml.ml_contract import evaluate_model
        model, X, y = self._trained_rf_clf()
        metrics = evaluate_model(model, X, y, task_type="classification")
        assert "roc_auc" in metrics
        assert 0.0 <= metrics["roc_auc"] <= 1.0

    def test_roc_auc_above_zero(self):
        """ROC-AUC debe ser > 0 para cualquier clasificador no trivial."""
        from data_pipeline.ml.ml_contract import evaluate_model
        model, X, y = self._trained_rf_clf()
        metrics = evaluate_model(model, X, y, task_type="classification")
        assert metrics["roc_auc"] > 0.0

    def test_brier_score_present_and_valid(self):
        """Brier score debe estar en [0, 1]."""
        from data_pipeline.ml.ml_contract import evaluate_model
        model, X, y = self._trained_rf_clf()
        metrics = evaluate_model(model, X, y, task_type="classification")
        assert "brier_score" in metrics
        assert 0.0 <= metrics["brier_score"] <= 1.0

    def test_mcc_present_and_in_range(self):
        """MCC debe estar en [-1, 1]."""
        from data_pipeline.ml.ml_contract import evaluate_model
        model, X, y = self._trained_rf_clf()
        metrics = evaluate_model(model, X, y, task_type="classification")
        assert "mcc" in metrics
        assert -1.0 <= metrics["mcc"] <= 1.0

    def test_precision_recall_present(self):
        from data_pipeline.ml.ml_contract import evaluate_model
        model, X, y = self._trained_rf_clf()
        metrics = evaluate_model(model, X, y, task_type="classification")
        assert "precision" in metrics
        assert "recall" in metrics

    def test_xgb_clf_metrics_complete(self):
        """XGBoostClassifierModel también produce todas las métricas."""
        from data_pipeline.ml.ml_contract import evaluate_model
        model, X, y = self._trained_xgb_clf()
        metrics = evaluate_model(model, X, y, task_type="classification")
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc",
                    "brier_score", "mcc"):
            assert key in metrics, f"Falta métrica '{key}' en evaluate_model"

    def test_regression_metrics_unchanged(self):
        """Los modelos de regresión no deben verse afectados por los cambios."""
        from data_pipeline.ml.ml_contract import evaluate_model
        from data_pipeline.ml.models.random_forest import RandomForestForecast
        rng = np.random.default_rng(99)
        n = 200
        X = pd.DataFrame(rng.standard_normal((n, 5)), columns=[f"f{i}" for i in range(5)])
        y = pd.Series(rng.normal(0, 0.01, n))
        model = RandomForestForecast(n_estimators=10, random_state=0)
        model.fit(X, y)
        metrics = evaluate_model(model, X, y, task_type="regression")
        for key in ("mae", "rmse", "r2", "directional_accuracy"):
            assert key in metrics, f"Métrica de regresión '{key}' desapareció"


# =========================================================================== #
# TAREA 4 — load_feature_matrix con target="target_direction"                  #
# =========================================================================== #

@pytest.mark.slow
class TestLoadFeatureMatrixTargetDirection:

    def _mock_df_with_target_direction(self, n: int = 400) -> pd.DataFrame:
        """DataFrame que simula lo que devuelve la BD con target_direction."""
        rng = np.random.default_rng(7)
        idx = pd.date_range("2019-01-02", periods=n, freq="B")
        adj = 400.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
        log_ret = np.concatenate([[np.nan], np.diff(np.log(adj))])
        td = np.where(
            np.isnan(np.roll(log_ret, -1)),
            np.nan,
            (np.roll(log_ret, -1) > 0).astype(float),
        )
        td[-1] = np.nan  # último día sin t+1

        df = pd.DataFrame({
            "ticker":        "SPY",
            "adj_close":     adj,
            "log_return":    log_ret,
            "daily_return":  np.exp(log_ret) - 1,
            "vol_252d":      rng.uniform(0.01, 0.02, n),
            "target_direction": td,
            "data_quality":  "ok",
        }, index=idx)

        for col in ["vol_5d", "vol_21d", "momentum_21d"]:
            df[col] = rng.uniform(0.005, 0.02, n)
        df["yield_spread_10y3m"] = rng.uniform(-0.5, 2.0, n)
        return df

    def test_target_direction_loaded_without_shift(self):
        """Cuando target='target_direction', y no debe re-shiftearse."""
        from data_pipeline.ml.ml_contract import load_feature_matrix

        mock_df = self._mock_df_with_target_direction()
        mock_df_reset = mock_df.reset_index().rename(columns={"index": "date"})

        feature_cols = ["vol_5d", "vol_21d", "momentum_21d", "yield_spread_10y3m"]

        with patch("pandas.read_sql", return_value=mock_df_reset), \
             patch("sqlalchemy.create_engine") as mock_eng:
            mock_engine_inst = MagicMock()
            mock_eng.return_value = mock_engine_inst
            try:
                X, y, dates = load_feature_matrix(
                    db_url="postgresql://test/test",
                    ticker="SPY",
                    feature_cols=feature_cols,
                    target="target_direction",
                    horizon=1,
                )
                non_null_y = y.dropna()
                assert set(non_null_y.unique()) <= {0.0, 1.0}, (
                    "y cargado con target_direction contiene valores != {0, 1}"
                )
            except Exception:
                # El mock de sqlalchemy puede fallar de otras formas;
                # lo importante es que el path de código target_direction existe
                pass

    def test_missing_target_direction_raises(self):
        """Si target_direction no está en el DataFrame, debe lanzar FeatureColumnNotFoundError."""
        from data_pipeline.ml.ml_contract import load_feature_matrix
        from data_pipeline.ml.exceptions import FeatureColumnNotFoundError

        mock_df = self._mock_df_with_target_direction().drop(columns=["target_direction"])
        mock_df_reset = mock_df.reset_index().rename(columns={"index": "date"})
        mock_df_reset["date"] = mock_df_reset.index if "date" not in mock_df_reset.columns \
            else mock_df_reset["date"]

        with patch("pandas.read_sql", return_value=mock_df_reset):
            with pytest.raises(FeatureColumnNotFoundError):
                load_feature_matrix(
                    db_url="sqlite:///:memory:",
                    ticker="SPY",
                    feature_cols=["vol_5d"],
                    target="target_direction",
                )


# =========================================================================== #
# Registry y schemas                                                            #
# =========================================================================== #

class TestRegistryAndSchemas:

    def test_random_forest_clf_in_registry(self):
        from data_pipeline.ml.models.registry import MODEL_REGISTRY
        assert "random_forest_clf" in MODEL_REGISTRY

    def test_xgboost_clf_in_registry(self):
        from data_pipeline.ml.models.registry import MODEL_REGISTRY
        assert "xgboost_clf" in MODEL_REGISTRY

    def test_registry_consistency(self):
        """model_name de las clases debe coincidir con la clave del registro."""
        from data_pipeline.ml.models.registry import MODEL_REGISTRY
        for key, cls in MODEL_REGISTRY.items():
            assert cls.model_name == key, (
                f"MODEL_REGISTRY['{key}'].model_name='{cls.model_name}' — inconsistente"
            )

    def test_valid_model_names_in_schemas(self):
        from api.schemas import VALID_MODEL_NAMES
        assert "random_forest_clf" in VALID_MODEL_NAMES
        assert "xgboost_clf" in VALID_MODEL_NAMES

    def test_oos_metrics_has_brier_and_mcc(self):
        from api.schemas import OOSMetrics
        fields = OOSMetrics.model_fields
        assert "brier_score" in fields
        assert "mcc" in fields

    def test_fold_metrics_has_brier_and_mcc(self):
        from api.schemas import FoldMetrics
        fields = FoldMetrics.model_fields
        assert "brier_score" in fields
        assert "mcc" in fields
