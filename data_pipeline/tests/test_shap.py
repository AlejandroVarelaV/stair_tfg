"""
data_pipeline/tests/test_shap.py
==================================
Tests para la integración SHAP:
  - _compute_fold_shap(): retorna lista de (feature, float), vacía para modelos sin soporte
  - _save_shap_importance(): inserta correctamente en BD (mock SQLAlchemy)
  - TrainingResult.fold_shap_data: se popula en train_and_evaluate()
  - _register_model_run(): devuelve Optional[int]
  - Schemas ShapFeature y ModelShapImportanceResponse
  - Endpoint GET /api/v1/models/{model_name}/feature-importance
"""

from __future__ import annotations

import os
import sys
from typing import List, Tuple
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_X(n: int = 50, n_features: int = 5, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.standard_normal((n, n_features)),
        columns=[f"feat_{i}" for i in range(n_features)],
    )


def _make_binary_y(n: int = 50, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.integers(0, 2, n))


def _make_reg_y(n: int = 50, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.standard_normal(n))


# ---------------------------------------------------------------------------
# Module-level imports under test
# ---------------------------------------------------------------------------

from data_pipeline.ml.training import _compute_fold_shap, _save_shap_importance


# =========================================================================== #
# TestComputeFoldShap
# =========================================================================== #


@pytest.mark.slow
class TestComputeFoldShap:
    """Tests para _compute_fold_shap()."""

    def test_returns_list_of_tuples(self):
        """Resultado es lista de (str, float) o lista vacía."""
        from data_pipeline.ml.models.random_forest import RandomForestForecast
        model = RandomForestForecast(n_estimators=5)
        X = _make_X()
        y = _make_reg_y()
        model.fit(X, y)
        result = _compute_fold_shap(model, X)
        assert isinstance(result, list)
        for item in result:
            assert isinstance(item, tuple) and len(item) == 2
            assert isinstance(item[0], str)
            assert isinstance(item[1], float)

    def test_max_10_features(self):
        """Retorna como máximo 10 features."""
        from data_pipeline.ml.models.random_forest import RandomForestForecast
        X = _make_X(n=80, n_features=15)
        y = _make_reg_y(n=80)
        model = RandomForestForecast(n_estimators=5)
        model.fit(X, y)
        result = _compute_fold_shap(model, X)
        assert len(result) <= 10

    def test_sorted_descending(self):
        """SHAP values están ordenados de mayor a menor."""
        from data_pipeline.ml.models.random_forest import RandomForestForecast
        X = _make_X(n=80)
        y = _make_reg_y(n=80)
        model = RandomForestForecast(n_estimators=5)
        model.fit(X, y)
        result = _compute_fold_shap(model, X)
        if len(result) >= 2:
            vals = [v for _, v in result]
            assert vals == sorted(vals, reverse=True)

    def test_empty_for_model_without_sklearn_model(self):
        """Modelos sin atributo _model retornan lista vacía."""
        from data_pipeline.ml.models.baseline import MeanReturnBaseline
        model = MeanReturnBaseline()
        X = _make_X()
        y = _make_reg_y()
        model.fit(X, y)
        result = _compute_fold_shap(model, X)
        assert result == []

    def test_nonnegative_shap_values(self):
        """Mean abs SHAP nunca es negativo."""
        from data_pipeline.ml.models.xgboost_model import XGBoostForecast
        X = _make_X(n=80)
        y = _make_reg_y(n=80)
        model = XGBoostForecast(n_estimators=10)
        model.fit(X, y)
        result = _compute_fold_shap(model, X)
        for _, v in result:
            assert v >= 0.0

    def test_feature_names_match_columns(self):
        """Los nombres de feature coinciden con columnas de X."""
        from data_pipeline.ml.models.xgboost_model import XGBoostForecast
        X = _make_X(n=80)
        y = _make_reg_y(n=80)
        model = XGBoostForecast(n_estimators=10)
        model.fit(X, y)
        result = _compute_fold_shap(model, X)
        col_set = set(X.columns)
        for name, _ in result:
            assert name in col_set

    def test_respects_max_samples(self):
        """Con X grande, solo pasa _SHAP_MAX_SAMPLES a TreeExplainer."""
        from data_pipeline.ml.models.random_forest import RandomForestForecast
        from data_pipeline.ml import training as tr_module
        X = _make_X(n=tr_module._SHAP_MAX_SAMPLES + 50, n_features=4)
        y = _make_reg_y(n=len(X))
        model = RandomForestForecast(n_estimators=5)
        model.fit(X, y)
        result = _compute_fold_shap(model, X)
        assert isinstance(result, list)

    def test_rf_classifier_positive_class(self):
        """RF clasificador devuelve SHAP de la clase positiva (sin error ndim=3)."""
        from data_pipeline.ml.models.random_forest_clf import RandomForestClassifierModel
        X = _make_X(n=80)
        y = _make_binary_y(n=80)
        model = RandomForestClassifierModel(n_estimators=5)
        model.fit(X, y)
        result = _compute_fold_shap(model, X)
        assert isinstance(result, list)
        for _, v in result:
            assert v >= 0.0

    def test_xgboost_classifier(self):
        """XGBoost clasificador devuelve SHAP sin error."""
        from data_pipeline.ml.models.xgboost_clf import XGBoostClassifierModel
        X = _make_X(n=80)
        y = _make_binary_y(n=80)
        model = XGBoostClassifierModel(n_estimators=10)
        model.fit(X, y)
        result = _compute_fold_shap(model, X)
        assert isinstance(result, list)

    def test_graceful_on_exception(self):
        """Si TreeExplainer falla, retorna lista vacía sin propagar excepción."""
        from data_pipeline.ml.models.random_forest import RandomForestForecast
        X = _make_X(n=50)
        y = _make_reg_y(n=50)
        model = RandomForestForecast(n_estimators=5)
        model.fit(X, y)

        with patch("shap.TreeExplainer", side_effect=RuntimeError("mock error")):
            result = _compute_fold_shap(model, X)
        assert result == []

    def test_shap_returns_empty_for_lstm_or_ridge(self):
        """Ridge (modelo lineal) retorna [] — TreeExplainer no soporta modelos lineales."""
        from data_pipeline.ml.models.linear import RidgeForecast

        X = _make_X(n=60)
        y = _make_reg_y(n=60)
        model = RidgeForecast()
        model.fit(X, y)

        result = _compute_fold_shap(model, X)
        assert result == [], (
            f"RidgeForecast debería devolver [] desde _compute_fold_shap, "
            f"obtenido: {result}"
        )

    def test_shap_top_k_are_descending(self):
        """Los SHAP values están ordenados de mayor a menor (XGBoost clasificador)."""
        from data_pipeline.ml.models.xgboost_clf import XGBoostClassifierModel

        X = _make_X(n=80)
        y = _make_binary_y(n=80)
        model = XGBoostClassifierModel(n_estimators=10)
        model.fit(X, y)
        result = _compute_fold_shap(model, X)
        if len(result) >= 2:
            vals = [v for _, v in result]
            assert vals == sorted(vals, reverse=True), (
                f"SHAP values no están en orden descendente: {vals}"
            )

    def test_shap_no_duplicate_features(self):
        """No hay features duplicadas en el resultado de _compute_fold_shap."""
        from data_pipeline.ml.models.random_forest import RandomForestForecast

        X = _make_X(n=80, n_features=8)
        y = _make_reg_y(n=80)
        model = RandomForestForecast(n_estimators=5)
        model.fit(X, y)
        result = _compute_fold_shap(model, X)
        feature_names = [name for name, _ in result]
        assert len(feature_names) == len(set(feature_names)), (
            f"Features duplicadas en SHAP: {feature_names}"
        )

    def test_shap_uses_class1_for_rf_classifier(self):
        """
        RF clasificador: _compute_fold_shap produce resultados deterministas y
        todos los nombres de features pertenecen a las columnas de X.
        Verifica que el slice de clase 1 no genera errores con arrays 3D.
        """
        from data_pipeline.ml.models.random_forest_clf import RandomForestClassifierModel

        X = _make_X(n=80, n_features=5)
        y = _make_binary_y(n=80)
        model = RandomForestClassifierModel(n_estimators=10, random_state=42)
        model.fit(X, y)

        result1 = _compute_fold_shap(model, X)
        result2 = _compute_fold_shap(model, X)

        assert result1 == result2, "_compute_fold_shap no es determinista para RF clf"
        col_set = set(X.columns)
        for name, val in result1:
            assert name in col_set, f"Feature '{name}' no existe en X"
            assert val >= 0.0, f"SHAP value negativo: {val}"


# =========================================================================== #
# TestSaveShapImportance
# =========================================================================== #


@pytest.mark.slow
class TestSaveShapImportance:
    """
    Tests para _save_shap_importance().

    create_engine es un import deferido dentro de la función, por lo que
    se parchea en sqlalchemy directamente.
    """

    def _make_fold_shap_data(self) -> list:
        return [
            {
                "fold": 1,
                "shap_top10": [("feat_0", 0.05), ("feat_1", 0.03), ("feat_2", 0.01)],
            },
            {
                "fold": 2,
                "shap_top10": [("feat_0", 0.04), ("feat_2", 0.02)],
            },
        ]

    def test_empty_fold_shap_data_does_nothing(self):
        """Lista vacía no llama a create_engine."""
        with patch("sqlalchemy.create_engine") as mock_eng:
            _save_shap_importance("postgresql://x", None, "SPY", "rf", "regression", [])
        mock_eng.assert_not_called()

    def test_inserts_correct_number_of_rows(self):
        """Inserta una fila por (fold, feature): 3 + 2 = 5 filas."""
        captured_rows = []

        def fake_execute(query, rows):
            captured_rows.extend(rows)
            return MagicMock()

        mock_conn = MagicMock()
        mock_conn.execute.side_effect = fake_execute
        mock_engine = MagicMock()
        mock_engine.begin.return_value.__enter__ = MagicMock(return_value=mock_conn)
        mock_engine.begin.return_value.__exit__ = MagicMock(return_value=False)

        fold_data = self._make_fold_shap_data()
        with patch("sqlalchemy.create_engine", return_value=mock_engine):
            _save_shap_importance(
                "postgresql://x", 42, "SPY", "random_forest", "regression", fold_data
            )

        assert len(captured_rows) == 5

    def test_row_fields_correct(self):
        """Cada fila tiene todos los campos obligatorios con valores correctos."""
        captured_rows = []

        def fake_execute(query, rows):
            captured_rows.extend(rows)
            return MagicMock()

        mock_conn = MagicMock()
        mock_conn.execute.side_effect = fake_execute
        mock_engine = MagicMock()
        mock_engine.begin.return_value.__enter__ = MagicMock(return_value=mock_conn)
        mock_engine.begin.return_value.__exit__ = MagicMock(return_value=False)

        fold_data = [{"fold": 1, "shap_top10": [("feat_0", 0.1)]}]
        with patch("sqlalchemy.create_engine", return_value=mock_engine):
            _save_shap_importance(
                "postgresql://x", 7, "SPY", "xgboost", "regression", fold_data
            )

        assert len(captured_rows) == 1
        row = captured_rows[0]
        assert row["model_run_id"] == 7
        assert row["ticker"] == "SPY"
        assert row["model_name"] == "xgboost"
        assert row["task_type"] == "regression"
        assert row["fold_index"] == 1
        assert row["feature_name"] == "feat_0"
        assert abs(row["mean_abs_shap"] - 0.1) < 1e-9
        assert row["rank_in_fold"] == 1

    def test_rank_starts_at_1(self):
        """rank_in_fold es [1, 2, 3, ...] dentro de cada fold."""
        captured_rows = []

        def fake_execute(query, rows):
            captured_rows.extend(rows)
            return MagicMock()

        mock_conn = MagicMock()
        mock_conn.execute.side_effect = fake_execute
        mock_engine = MagicMock()
        mock_engine.begin.return_value.__enter__ = MagicMock(return_value=mock_conn)
        mock_engine.begin.return_value.__exit__ = MagicMock(return_value=False)

        fold_data = [{
            "fold": 1,
            "shap_top10": [("f0", 0.5), ("f1", 0.3), ("f2", 0.1)],
        }]
        with patch("sqlalchemy.create_engine", return_value=mock_engine):
            _save_shap_importance("postgresql://x", None, "SPY", "rf", "reg", fold_data)

        ranks = [r["rank_in_fold"] for r in captured_rows]
        assert ranks == [1, 2, 3]

    def test_none_model_run_id_allowed(self):
        """model_run_id=None (registro en DB fallido) no impide guardar SHAP."""
        mock_conn = MagicMock()
        mock_engine = MagicMock()
        mock_engine.begin.return_value.__enter__ = MagicMock(return_value=mock_conn)
        mock_engine.begin.return_value.__exit__ = MagicMock(return_value=False)

        fold_data = [{"fold": 1, "shap_top10": [("f0", 0.1)]}]
        with patch("sqlalchemy.create_engine", return_value=mock_engine):
            _save_shap_importance("postgresql://x", None, "SPY", "rf", "reg", fold_data)

        mock_conn.execute.assert_called_once()

    def test_db_exception_does_not_propagate(self):
        """Si la BD falla, la función retorna None sin propagar la excepción."""
        with patch(
            "sqlalchemy.create_engine",
            side_effect=Exception("connection refused"),
        ):
            _save_shap_importance(
                "postgresql://x", 1, "SPY", "rf", "reg",
                [{"fold": 1, "shap_top10": [("f0", 0.1)]}],
            )


# =========================================================================== #
# TestRegisterModelRunReturnsId
# =========================================================================== #


@pytest.mark.slow
class TestRegisterModelRunReturnsId:
    """_register_model_run() debe devolver Optional[int]."""

    def _make_result(self):
        from data_pipeline.ml.training import TrainingResult
        from data_pipeline.ml.models.random_forest import RandomForestForecast
        model = RandomForestForecast(n_estimators=5)
        return TrainingResult(
            model=model,
            model_path="",
            ticker="SPY",
            granularity="daily",
            horizon=1,
            task_type="regression",
            fold_metrics=[],
            oos_metrics={"directional_accuracy": 0.55},
            feature_cols=[],
            trained_at="2026-01-01T00:00:00+00:00",
            n_train_samples=100,
            directional_acc=0.55,
        )

    def test_returns_int_on_success(self):
        """Devuelve el ID de la fila insertada como int."""
        from data_pipeline.ml.training import _register_model_run

        mock_row = (42,)
        mock_conn = MagicMock()
        mock_conn.execute.return_value.fetchone.return_value = mock_row
        mock_engine = MagicMock()
        mock_engine.begin.return_value.__enter__ = MagicMock(return_value=mock_conn)
        mock_engine.begin.return_value.__exit__ = MagicMock(return_value=False)

        with patch("sqlalchemy.create_engine", return_value=mock_engine):
            result = _register_model_run("postgresql://x", self._make_result())

        assert result == 42

    def test_returns_none_on_db_error(self):
        """Devuelve None si la BD falla (best-effort)."""
        from data_pipeline.ml.training import _register_model_run

        with patch(
            "sqlalchemy.create_engine",
            side_effect=Exception("DB down"),
        ):
            result = _register_model_run("postgresql://x", self._make_result())

        assert result is None


# =========================================================================== #
# TestFoldShapDataInTrainingResult
# =========================================================================== #


@pytest.mark.slow
class TestFoldShapDataInTrainingResult:
    """TrainingResult.fold_shap_data debe poblarse tras train_and_evaluate()."""

    def test_fold_shap_data_default_empty(self):
        """Por defecto fold_shap_data es lista vacía."""
        from data_pipeline.ml.training import TrainingResult
        from data_pipeline.ml.models.random_forest import RandomForestForecast
        model = RandomForestForecast(n_estimators=5)
        result = TrainingResult(
            model=model,
            model_path="",
            ticker="SPY",
            granularity="daily",
            horizon=1,
            task_type="regression",
            fold_metrics=[],
            oos_metrics={},
            feature_cols=[],
            trained_at="2026-01-01T00:00:00+00:00",
            n_train_samples=0,
            directional_acc=0.0,
        )
        assert result.fold_shap_data == []

    def test_fold_shap_data_populated_by_train_and_evaluate(self):
        """
        train_and_evaluate() popula fold_shap_data para RandomForestForecast.
        """
        import tempfile
        from data_pipeline.ml.training import train_and_evaluate
        from data_pipeline.ml.models.random_forest import RandomForestForecast

        n = 120
        rng = np.random.default_rng(99)
        X_data = pd.DataFrame(rng.standard_normal((n, 5)), columns=[f"f{i}" for i in range(5)])
        y_data = pd.Series(rng.standard_normal(n))
        dates_data = pd.date_range("2020-01-01", periods=n, freq="B")

        model = RandomForestForecast(n_estimators=5)

        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch(
                "data_pipeline.ml.training.load_feature_matrix",
                return_value=(X_data, y_data, dates_data),
            ),
        ):
            result = train_and_evaluate(
                model=model,
                db_url="postgresql://x",
                ticker="SPY",
                granularity="daily",
                horizon=1,
                n_splits=2,
                model_dir=tmp_dir,
                serialize=False,
            )

        assert isinstance(result.fold_shap_data, list)
        for entry in result.fold_shap_data:
            assert "fold" in entry
            assert "shap_top10" in entry
            assert isinstance(entry["shap_top10"], list)


# =========================================================================== #
# TestShapSchemas
# =========================================================================== #


class TestShapSchemas:
    """Tests de validación de schemas Pydantic para SHAP."""

    def test_shap_feature_fields(self):
        """ShapFeature acepta campos correctos."""
        from api.schemas import ShapFeature
        sf = ShapFeature(feature_name="vol_21d", mean_abs_shap=0.05, rank=1, n_folds=5)
        assert sf.feature_name == "vol_21d"
        assert sf.mean_abs_shap == 0.05
        assert sf.rank == 1
        assert sf.n_folds == 5

    def test_model_shap_importance_response_fields(self):
        """ModelShapImportanceResponse con lista de features."""
        from api.schemas import ModelShapImportanceResponse, ShapFeature
        features = [
            ShapFeature(feature_name=f"feat_{i}", mean_abs_shap=0.1 - i * 0.01, rank=i + 1, n_folds=3)
            for i in range(5)
        ]
        resp = ModelShapImportanceResponse(
            model_name="random_forest",
            ticker="SPY",
            method="shap",
            n_folds_total=15,
            features=features,
        )
        assert resp.model_name == "random_forest"
        assert resp.ticker == "SPY"
        assert resp.n_folds_total == 15
        assert len(resp.features) == 5

    def test_model_shap_importance_ticker_optional(self):
        """ticker puede ser None (todos los tickers)."""
        from api.schemas import ModelShapImportanceResponse
        resp = ModelShapImportanceResponse(
            model_name="xgboost",
            ticker=None,
            method="shap",
            n_folds_total=10,
            features=[],
        )
        assert resp.ticker is None

    def test_shap_feature_rank_is_int(self):
        """rank debe ser int."""
        from api.schemas import ShapFeature
        sf = ShapFeature(feature_name="f", mean_abs_shap=0.1, rank=3, n_folds=2)
        assert isinstance(sf.rank, int)

    def test_shap_feature_n_folds_is_int(self):
        """n_folds debe ser int."""
        from api.schemas import ShapFeature
        sf = ShapFeature(feature_name="f", mean_abs_shap=0.1, rank=1, n_folds=7)
        assert isinstance(sf.n_folds, int)


# =========================================================================== #
# TestFeatureImportanceEndpoint
# =========================================================================== #


class TestFeatureImportanceEndpoint:
    """Tests del endpoint GET /api/v1/models/{model_name}/feature-importance."""

    def _make_client(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        import api.routers.models as models_module

        app = FastAPI()
        app.include_router(models_module.router, prefix="/api/v1/models")
        return TestClient(app)

    def _mock_engine(self, shap_rows):
        """
        Crea un mock de create_engine cuyo connect() devuelve filas SHAP
        en la primera llamada a execute().fetchall() y el count en fetchone().
        """
        mock_conn = MagicMock()

        call_count = {"n": 0}
        def fake_execute(query, params):
            call_count["n"] += 1
            mock_result = MagicMock()
            if call_count["n"] == 1:
                mock_result.fetchall.return_value = shap_rows
            else:
                mock_result.fetchone.return_value = (len(shap_rows),)
            return mock_result

        mock_conn.execute.side_effect = fake_execute
        mock_engine = MagicMock()
        mock_engine.connect.return_value.__enter__ = MagicMock(return_value=mock_conn)
        mock_engine.connect.return_value.__exit__ = MagicMock(return_value=False)
        return mock_engine

    def test_200_with_shap_data(self):
        """Devuelve 200 con datos SHAP disponibles."""
        db_rows = [
            ("vol_21d", 0.08, 5),
            ("momentum_5d", 0.06, 5),
            ("rsi_14", 0.04, 4),
        ]
        client = self._make_client()
        with patch("api.routers.models._engine", self._mock_engine(db_rows)):
            resp = client.get("/api/v1/models/random_forest/feature-importance")

        assert resp.status_code == 200
        data = resp.json()
        assert data["model_name"] == "random_forest"
        assert len(data["features"]) == 3

    def test_404_when_no_data(self):
        """Devuelve 404 si no hay registros SHAP para el modelo."""
        client = self._make_client()
        with patch("api.routers.models._engine", self._mock_engine([])):
            resp = client.get("/api/v1/models/nonexistent_model/feature-importance")

        assert resp.status_code == 404

    def test_features_sorted_by_rank(self):
        """Features ordenadas por rank ascendente (1, 2, 3, ...)."""
        db_rows = [
            ("f0", 0.10, 5),
            ("f1", 0.07, 5),
            ("f2", 0.03, 3),
        ]
        client = self._make_client()
        with patch("api.routers.models._engine", self._mock_engine(db_rows)):
            resp = client.get("/api/v1/models/xgboost/feature-importance")

        data = resp.json()
        ranks = [f["rank"] for f in data["features"]]
        assert ranks == [1, 2, 3]

    def test_ticker_filter_in_response(self):
        """Con ?ticker=SPY el campo ticker en la respuesta es 'SPY'."""
        db_rows = [("vol_5d", 0.05, 3)]
        client = self._make_client()
        with patch("api.routers.models._engine", self._mock_engine(db_rows)):
            resp = client.get(
                "/api/v1/models/random_forest/feature-importance?ticker=SPY"
            )

        assert resp.status_code == 200
        assert resp.json()["ticker"] == "SPY"

    def test_response_schema_fields(self):
        """Response incluye model_name, ticker, n_folds_total, features."""
        db_rows = [("rsi_14", 0.06, 4)]
        client = self._make_client()
        with patch("api.routers.models._engine", self._mock_engine(db_rows)):
            resp = client.get("/api/v1/models/xgboost_clf/feature-importance")

        data = resp.json()
        for key in ("model_name", "ticker", "n_folds_total", "features"):
            assert key in data

    def test_feature_fields_present(self):
        """Cada feature tiene feature_name, mean_abs_shap, rank, n_folds."""
        db_rows = [("bb_position", 0.04, 2)]
        client = self._make_client()
        with patch("api.routers.models._engine", self._mock_engine(db_rows)):
            resp = client.get("/api/v1/models/random_forest_clf/feature-importance")

        feat = resp.json()["features"][0]
        for key in ("feature_name", "mean_abs_shap", "rank", "n_folds"):
            assert key in feat

    def test_mean_abs_shap_is_float(self):
        """mean_abs_shap es float."""
        db_rows = [("vol_63d", 0.033, 5)]
        client = self._make_client()
        with patch("api.routers.models._engine", self._mock_engine(db_rows)):
            resp = client.get("/api/v1/models/xgboost/feature-importance")

        feat = resp.json()["features"][0]
        assert isinstance(feat["mean_abs_shap"], float)

    def test_no_ticker_returns_ticker_null(self):
        """Sin parámetro ticker, el campo ticker en la respuesta es null."""
        db_rows = [("rsi_14", 0.02, 3)]
        client = self._make_client()
        with patch("api.routers.models._engine", self._mock_engine(db_rows)):
            resp = client.get("/api/v1/models/xgboost/feature-importance")

        assert resp.json()["ticker"] is None


# =========================================================================== #
# TestLatestRunSelection
# =========================================================================== #


class TestLatestRunSelection:
    """
    Verifica el fix del CTE `latest_runs` en `_feature_importance_db`
    (bug real: xgboost/SPY devolvía 404 porque el run más reciente, id=448,
    es privado y sin filas SHAP, mientras el run público con SHAP era el 431).

    A diferencia de `TestFeatureImportanceEndpoint` (que mockea `_engine` con
    filas ya canned, sin ejecutar SQL real), aquí se necesita ejecutar la
    query real para probar la lógica del CTE (DISTINCT ON + EXISTS +
    owner_user_id IS NULL). Se usa una conexión real a Postgres dentro de
    una transacción que SIEMPRE se revierte (rollback) en el teardown de la
    fixture — no se hace commit en ningún test, así que no queda ningún
    residuo en la BD. El ticker fixture usa un prefijo exclusivo de test
    para no colisionar con datos reales.
    """

    TICKER = "QATEST1"
    MODEL_NAME = "xgboost"
    METHOD = "shap"

    @pytest.fixture
    def db_txn(self):
        from sqlalchemy import create_engine

        db_url = os.environ.get("DATABASE_URL", "postgresql:///market_data")
        try:
            engine = create_engine(db_url, pool_pre_ping=True)
            conn = engine.connect()
            txn = conn.begin()
        except Exception as exc:
            pytest.skip(f"No se puede conectar a la BD de test: {exc}")

        yield conn

        txn.rollback()
        conn.close()
        engine.dispose()

    @staticmethod
    def _fake_engine(conn):
        """
        Engine-like wrapper cuyo .connect() reutiliza la MISMA conexión
        transaccional del test (para que las queries del endpoint vean las
        filas insertadas por el fixture, todavía no commiteadas) y cuyo
        __exit__ no la cierra (el cierre real lo hace el fixture db_txn).
        """
        fake = MagicMock()
        ctx = MagicMock()
        ctx.__enter__ = MagicMock(return_value=conn)
        ctx.__exit__ = MagicMock(return_value=False)
        fake.connect.return_value = ctx
        return fake

    def _insert_run(self, conn, run_id, created_at, owner_user_id=None, valid_user_id=None):
        from sqlalchemy import text as sql_text

        if owner_user_id is not None and valid_user_id is None:
            raise ValueError("owner_user_id requiere valid_user_id existente (FK)")

        conn.execute(
            sql_text("""
                INSERT INTO model_runs (
                    id, ticker, model_name, granularity, horizon, task_type,
                    trained_at, status, created_at, owner_user_id
                ) VALUES (
                    :id, :ticker, :model_name, 'daily', 21, 'regression',
                    :created_at, 'ok', :created_at, :owner_user_id
                )
            """),
            {
                "id": run_id,
                "ticker": self.TICKER,
                "model_name": self.MODEL_NAME,
                "created_at": created_at,
                "owner_user_id": owner_user_id,
            },
        )

    def _insert_shap_row(self, conn, run_id, feature_name="vol_21d"):
        from sqlalchemy import text as sql_text

        conn.execute(
            sql_text("""
                INSERT INTO model_shap_importance (
                    model_run_id, ticker, model_name, task_type, fold_index,
                    feature_name, mean_abs_shap, rank_in_fold, method
                ) VALUES (
                    :model_run_id, :ticker, :model_name, 'regression', 0,
                    :feature_name, 0.05, 1, :method
                )
            """),
            {
                "model_run_id": run_id,
                "ticker": self.TICKER,
                "model_name": self.MODEL_NAME,
                "feature_name": feature_name,
                "method": self.METHOD,
            },
        )

    def _existing_user_id(self, conn):
        from sqlalchemy import text as sql_text

        row = conn.execute(sql_text("SELECT id FROM users LIMIT 1")).fetchone()
        if row is None:
            pytest.skip("No hay usuarios en la BD de test para probar owner_user_id.")
        return row[0]

    def test_ignores_newest_run_without_shap(self, db_txn):
        """
        Run más reciente (público) sin filas SHAP: el CTE debe ignorarlo y
        elegir el run anterior que sí tiene SHAP, en vez de devolver 404.
        Reproduce el bug real (448 sin SHAP, más reciente que 431 con SHAP).
        """
        from api.routers.models import _feature_importance_db

        older_with_shap = 900001
        newest_without_shap = 900002

        self._insert_run(db_txn, older_with_shap, "2026-06-09 21:55:09+02")
        self._insert_shap_row(db_txn, older_with_shap, feature_name="vol_21d")

        self._insert_run(db_txn, newest_without_shap, "2026-07-05 21:10:11+02")
        # newest_without_shap no tiene filas en model_shap_importance.

        with patch("api.routers.models._engine", self._fake_engine(db_txn)):
            result = _feature_importance_db(self.MODEL_NAME, self.TICKER, self.METHOD)

        assert result.features[0].feature_name == "vol_21d"
        assert result.n_folds_total == 1

    def test_ignores_private_run_even_if_newest_with_shap(self, db_txn):
        """
        Run más reciente con SHAP pero PRIVADO (owner_user_id no nulo): no
        debe usarse para la vista pública. Debe elegir el run público más
        antiguo que también tenga SHAP.
        """
        from api.routers.models import _feature_importance_db

        user_id = self._existing_user_id(db_txn)

        public_older_with_shap = 900011
        private_newest_with_shap = 900012

        self._insert_run(db_txn, public_older_with_shap, "2026-06-09 21:55:09+02")
        self._insert_shap_row(db_txn, public_older_with_shap, feature_name="public_feat")

        self._insert_run(
            db_txn,
            private_newest_with_shap,
            "2026-07-05 21:10:11+02",
            owner_user_id=user_id,
            valid_user_id=user_id,
        )
        self._insert_shap_row(db_txn, private_newest_with_shap, feature_name="private_feat")

        with patch("api.routers.models._engine", self._fake_engine(db_txn)):
            result = _feature_importance_db(self.MODEL_NAME, self.TICKER, self.METHOD)

        assert result.features[0].feature_name == "public_feat"

    def test_404_when_no_public_run_has_shap(self, db_txn):
        """
        Ningún run público tiene SHAP del method pedido (solo hay un run
        privado con SHAP, o un run público sin SHAP): debe seguir siendo 404,
        el caso legítimo de "sin datos".
        """
        from fastapi import HTTPException

        from api.routers.models import _feature_importance_db

        user_id = self._existing_user_id(db_txn)

        public_without_shap = 900021
        private_with_shap = 900022

        self._insert_run(db_txn, public_without_shap, "2026-06-09 21:55:09+02")
        # sin filas SHAP.

        self._insert_run(
            db_txn,
            private_with_shap,
            "2026-07-05 21:10:11+02",
            owner_user_id=user_id,
            valid_user_id=user_id,
        )
        self._insert_shap_row(db_txn, private_with_shap, feature_name="private_feat")

        with patch("api.routers.models._engine", self._fake_engine(db_txn)):
            with pytest.raises(HTTPException) as exc_info:
                _feature_importance_db(self.MODEL_NAME, self.TICKER, self.METHOD)

        assert exc_info.value.status_code == 404
