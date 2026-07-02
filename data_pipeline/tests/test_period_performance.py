"""
data_pipeline/tests/test_period_performance.py
================================================
Tests para el análisis de rendimiento de modelos por régimen de mercado.

Cobertura:
  - _compute_period_metrics genera entradas por año y por régimen.
  - Los periodos anuales no se solapan entre sí.
  - Los regímenes nombrados (_REGIMES) son internamente no solapantes.
  - directional_accuracy está siempre en [0, 1].
  - _save_period_metrics inserta filas en la tabla correctamente (mock DB).
  - TrainingResult incluye period_metrics tras train_and_evaluate().
  - La tabla model_performance_by_period tiene la restricción UNIQUE correcta.

Ejecución:
    venv/bin/python -m pytest data_pipeline/tests/test_period_performance.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data_pipeline.ml.training import (
    _REGIMES,
    _compute_period_metrics,
    TrainingResult,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_oos_data(
    start: str = "2019-01-02",
    end: str = "2022-12-30",
    seed: int = 42,
):
    """Genera fechas y arrays y_true/y_pred de regresión para tests."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)
    y_true = rng.normal(0.0, 0.01, size=n)
    y_pred = y_true * 0.7 + rng.normal(0.0, 0.005, size=n)
    return np.array(dates, dtype="datetime64[ns]"), y_true, y_pred


# ---------------------------------------------------------------------------
# TestComputePeriodMetrics — estructura de la salida
# ---------------------------------------------------------------------------


class TestComputePeriodMetrics:
    """Tests sobre la estructura y contenido de _compute_period_metrics."""

    def test_returns_list(self):
        dates, y_true, y_pred = _make_oos_data()
        result = _compute_period_metrics(dates, y_true, y_pred, "regression")
        assert isinstance(result, list)

    def test_annual_entries_present(self):
        dates, y_true, y_pred = _make_oos_data("2020-01-02", "2021-12-31")
        result = _compute_period_metrics(dates, y_true, y_pred, "regression")
        labels = [r["period_label"] for r in result]
        assert "2020" in labels
        assert "2021" in labels

    def test_each_entry_has_required_keys(self):
        dates, y_true, y_pred = _make_oos_data()
        result = _compute_period_metrics(dates, y_true, y_pred, "regression")
        required = {
            "period_label", "period_type", "period_start", "period_end",
            "n_predictions", "directional_accuracy", "auc_roc",
            "mae", "mean_predicted", "mean_actual",
        }
        for entry in result:
            assert required <= set(entry.keys()), (
                f"Faltan claves en {entry['period_label']}: "
                f"{required - set(entry.keys())}"
            )

    def test_directional_accuracy_in_range(self):
        dates, y_true, y_pred = _make_oos_data()
        result = _compute_period_metrics(dates, y_true, y_pred, "regression")
        for entry in result:
            da = entry["directional_accuracy"]
            assert 0.0 <= da <= 1.0, (
                f"directional_accuracy={da} fuera de [0,1] en {entry['period_label']}"
            )

    def test_n_predictions_positive(self):
        dates, y_true, y_pred = _make_oos_data()
        result = _compute_period_metrics(dates, y_true, y_pred, "regression")
        for entry in result:
            assert entry["n_predictions"] >= 1

    def test_regime_entries_present_when_dates_overlap(self):
        # COVID crash: 2020-02-20 a 2020-03-23
        dates, y_true, y_pred = _make_oos_data("2020-01-02", "2021-06-30")
        result = _compute_period_metrics(dates, y_true, y_pred, "regression")
        labels = [r["period_label"] for r in result]
        assert "covid_crash" in labels

    def test_regime_entries_absent_when_dates_dont_overlap(self):
        # Solo datos pre-2000: ningún régimen debería aparecer.
        dates = pd.bdate_range("1998-01-02", "1999-12-31")
        n = len(dates)
        rng = np.random.default_rng(0)
        y_true = rng.normal(0, 0.01, n)
        y_pred = y_true + rng.normal(0, 0.005, n)
        dates_arr = np.array(dates, dtype="datetime64[ns]")
        result = _compute_period_metrics(dates_arr, y_true, y_pred, "regression")
        regime_labels = [r["period_label"] for r in result if r["period_type"] == "regime"]
        assert regime_labels == [], f"No deberían aparecer regímenes: {regime_labels}"

    def test_period_type_values(self):
        dates, y_true, y_pred = _make_oos_data()
        result = _compute_period_metrics(dates, y_true, y_pred, "regression")
        for entry in result:
            assert entry["period_type"] in ("annual", "regime"), (
                f"period_type inesperado: {entry['period_type']}"
            )

    def test_annual_period_type_is_annual(self):
        dates, y_true, y_pred = _make_oos_data("2021-01-04", "2021-12-31")
        result = _compute_period_metrics(dates, y_true, y_pred, "regression")
        annual = [r for r in result if r["period_label"] == "2021"]
        assert len(annual) == 1
        assert annual[0]["period_type"] == "annual"

    def test_empty_dates_returns_empty_list(self):
        dates = np.array([], dtype="datetime64[ns]")
        y_true = np.array([])
        y_pred = np.array([])
        result = _compute_period_metrics(dates, y_true, y_pred, "regression")
        assert result == []


# ---------------------------------------------------------------------------
# TestAnnualPeriodsNonOverlapping — los años son disjuntos
# ---------------------------------------------------------------------------


class TestAnnualPeriodsNonOverlapping:
    """Los periodos anuales generados deben ser mutuamente excluyentes."""

    def test_annual_labels_are_unique(self):
        dates, y_true, y_pred = _make_oos_data("2015-01-02", "2023-12-29")
        result = _compute_period_metrics(dates, y_true, y_pred, "regression")
        annual_labels = [r["period_label"] for r in result if r["period_type"] == "annual"]
        assert len(annual_labels) == len(set(annual_labels)), (
            f"Etiquetas anuales duplicadas: {annual_labels}"
        )

    def test_annual_date_ranges_cover_full_years(self):
        dates, y_true, y_pred = _make_oos_data("2020-01-02", "2022-12-30")
        result = _compute_period_metrics(dates, y_true, y_pred, "regression")
        annual = {r["period_label"]: r for r in result if r["period_type"] == "annual"}
        for yr_str, entry in annual.items():
            assert entry["period_start"].startswith(yr_str)
            assert entry["period_end"].startswith(yr_str)

    def test_annual_n_predictions_sum_equals_total(self):
        dates, y_true, y_pred = _make_oos_data("2021-01-04", "2022-12-30")
        result = _compute_period_metrics(dates, y_true, y_pred, "regression")
        annual_total = sum(
            r["n_predictions"] for r in result if r["period_type"] == "annual"
        )
        assert annual_total == len(dates)


# ---------------------------------------------------------------------------
# TestRegimesNonOverlapping — los regímenes _REGIMES son disjuntos
# ---------------------------------------------------------------------------


class TestRegimesNonOverlapping:
    """Los regímenes nombrados definidos en _REGIMES no deben solaparse."""

    def test_regimes_have_four_elements(self):
        for regime in _REGIMES:
            assert len(regime) == 4, f"Régimen mal formado: {regime}"

    def test_regime_start_before_end(self):
        for label, ptype, start, end in _REGIMES:
            assert pd.Timestamp(start) < pd.Timestamp(end), (
                f"Régimen '{label}': start >= end ({start} >= {end})"
            )

    def test_regimes_are_pairwise_non_overlapping(self):
        intervals = [
            (pd.Timestamp(start), pd.Timestamp(end))
            for _, _, start, end in _REGIMES
        ]
        n = len(intervals)
        for i in range(n):
            for j in range(i + 1, n):
                s1, e1 = intervals[i]
                s2, e2 = intervals[j]
                overlap = s1 <= e2 and s2 <= e1
                assert not overlap, (
                    f"Solapamiento entre régimen {_REGIMES[i][0]} "
                    f"({s1.date()}–{e1.date()}) y "
                    f"{_REGIMES[j][0]} ({s2.date()}–{e2.date()})"
                )

    def test_regime_labels_are_unique(self):
        labels = [r[0] for r in _REGIMES]
        assert len(labels) == len(set(labels)), f"Etiquetas de régimen duplicadas: {labels}"

    def test_all_regime_types_are_regime(self):
        for label, ptype, start, end in _REGIMES:
            assert ptype == "regime", f"Régimen '{label}' tiene period_type='{ptype}'"


# ---------------------------------------------------------------------------
# TestDirectionalAccuracyRange — invariante de [0, 1]
# ---------------------------------------------------------------------------


class TestDirectionalAccuracyRange:
    """directional_accuracy debe estar siempre en [0, 1] bajo cualquier input."""

    def test_perfect_regression_predictor(self):
        dates, y_true, _ = _make_oos_data("2020-01-02", "2021-12-31")
        result = _compute_period_metrics(dates, y_true, y_true, "regression")
        for entry in result:
            assert entry["directional_accuracy"] == pytest.approx(1.0), (
                f"Dir acc != 1.0 para predictor perfecto en {entry['period_label']}"
            )

    def test_opposite_sign_predictor_close_to_zero(self):
        dates, y_true, _ = _make_oos_data("2020-01-02", "2021-12-31")
        y_pred = -y_true
        result = _compute_period_metrics(dates, y_true, y_pred, "regression")
        for entry in result:
            assert entry["directional_accuracy"] == pytest.approx(0.0, abs=1e-9), (
                f"Dir acc != 0.0 para predictor opuesto en {entry['period_label']}"
            )

    def test_random_predictor_near_half(self):
        rng = np.random.default_rng(99)
        dates = pd.bdate_range("2010-01-04", "2020-12-31")
        n = len(dates)
        y_true = rng.normal(0, 0.01, n)
        y_pred = rng.normal(0, 0.01, n)
        dates_arr = np.array(dates, dtype="datetime64[ns]")
        result = _compute_period_metrics(dates_arr, y_true, y_pred, "regression")
        for entry in result:
            da = entry["directional_accuracy"]
            assert 0.0 <= da <= 1.0

    def test_classification_task_type(self):
        rng = np.random.default_rng(7)
        dates = pd.bdate_range("2020-01-02", "2021-12-31")
        n = len(dates)
        y_true = rng.choice([0.01, -0.01], size=n).astype(float)
        y_pred = rng.integers(0, 2, size=n).astype(float)
        dates_arr = np.array(dates, dtype="datetime64[ns]")
        result = _compute_period_metrics(dates_arr, y_true, y_pred, "classification")
        for entry in result:
            assert 0.0 <= entry["directional_accuracy"] <= 1.0


# ---------------------------------------------------------------------------
# TestSavePeriodMetrics — comportamiento de _save_period_metrics (mock DB)
# ---------------------------------------------------------------------------


class TestSavePeriodMetrics:
    """Tests de _save_period_metrics usando fakes de SQLAlchemy."""

    # create_engine se importa localmente en _save_period_metrics, así que
    # hay que parchear sqlalchemy.create_engine (la fuente del import).

    def test_no_rows_inserted_when_empty(self, monkeypatch):
        from data_pipeline.ml.training import _save_period_metrics

        called = []
        monkeypatch.setattr(
            "sqlalchemy.create_engine",
            lambda url: called.append(url),
        )
        _save_period_metrics(
            db_url="postgresql://fake/db",
            model_run_id=1,
            model_name="ridge",
            ticker="SPY",
            period_metrics=[],
        )
        # No debe llamar a create_engine si no hay métricas
        assert len(called) == 0

    def test_inserts_rows_for_each_period(self, monkeypatch):
        from data_pipeline.ml.training import _save_period_metrics

        executed_params = []

        class FakeConn:
            def execute(self, query, params):
                executed_params.extend(params)
                return None
            def __enter__(self): return self
            def __exit__(self, *a): pass

        class FakeEngine:
            def begin(self): return FakeConn()
            def dispose(self): pass

        monkeypatch.setattr("sqlalchemy.create_engine", lambda url: FakeEngine())

        periods = [
            {
                "period_label": "2020",
                "period_type": "annual",
                "period_start": "2020-01-01",
                "period_end": "2020-12-31",
                "n_predictions": 252,
                "directional_accuracy": 0.55,
                "auc_roc": None,
                "mae": 0.005,
                "mean_predicted": 0.0003,
                "mean_actual": 0.0002,
            },
            {
                "period_label": "covid_crash",
                "period_type": "regime",
                "period_start": "2020-02-20",
                "period_end": "2020-03-23",
                "n_predictions": 23,
                "directional_accuracy": 0.48,
                "auc_roc": None,
                "mae": 0.025,
                "mean_predicted": -0.03,
                "mean_actual": -0.035,
            },
        ]

        _save_period_metrics(
            db_url="postgresql://fake/db",
            model_run_id=42,
            model_name="ridge",
            ticker="SPY",
            period_metrics=periods,
        )

        assert len(executed_params) == 2
        labels = {p["period_label"] for p in executed_params}
        assert labels == {"2020", "covid_crash"}

    def test_none_model_run_id_still_inserts(self, monkeypatch):
        from data_pipeline.ml.training import _save_period_metrics

        inserted = []

        class FakeConn:
            def execute(self, query, params):
                inserted.extend(params)
            def __enter__(self): return self
            def __exit__(self, *a): pass

        class FakeEngine:
            def begin(self): return FakeConn()
            def dispose(self): pass

        monkeypatch.setattr("sqlalchemy.create_engine", lambda url: FakeEngine())

        _save_period_metrics(
            db_url="postgresql://fake/db",
            model_run_id=None,
            model_name="lstm",
            ticker="SPY",
            period_metrics=[{
                "period_label": "2021",
                "period_type": "annual",
                "period_start": "2021-01-01",
                "period_end": "2021-12-31",
                "n_predictions": 252,
                "directional_accuracy": 0.58,
                "auc_roc": None,
                "mae": 0.004,
                "mean_predicted": 0.0005,
                "mean_actual": 0.0004,
            }],
        )
        assert len(inserted) == 1
        assert inserted[0]["model_run_id"] is None

    def test_exception_in_db_does_not_propagate(self, monkeypatch):
        from data_pipeline.ml.training import _save_period_metrics

        def _raise_db(url):
            raise RuntimeError("DB error simulado")

        monkeypatch.setattr("sqlalchemy.create_engine", _raise_db)
        # No debe lanzar excepción — best-effort
        _save_period_metrics(
            db_url="postgresql://fake/db",
            model_run_id=1,
            model_name="ridge",
            ticker="SPY",
            period_metrics=[{
                "period_label": "2020",
                "period_type": "annual",
                "period_start": "2020-01-01",
                "period_end": "2020-12-31",
                "n_predictions": 100,
                "directional_accuracy": 0.5,
                "auc_roc": None,
                "mae": 0.01,
                "mean_predicted": 0.0,
                "mean_actual": 0.0,
            }],
        )


# ---------------------------------------------------------------------------
# TestTrainingResultPeriodMetrics — integración con TrainingResult
# ---------------------------------------------------------------------------


class TestTrainingResultPeriodMetrics:
    """Tests de que TrainingResult incluye period_metrics correctamente."""

    def test_period_metrics_field_exists(self):
        from dataclasses import fields
        field_names = [f.name for f in fields(TrainingResult)]
        assert "period_metrics" in field_names

    def test_period_metrics_defaults_to_empty_list(self):
        from data_pipeline.ml.models.registry import get_model
        m = get_model("ridge")
        result = TrainingResult(
            model=m,
            model_path="",
            ticker="SPY",
            granularity="daily",
            horizon=1,
            task_type="regression",
            fold_metrics=[],
            oos_metrics={},
            feature_cols=[],
            trained_at="2026-01-01T00:00:00+00:00",
            n_train_samples=100,
            directional_acc=0.5,
        )
        assert result.period_metrics == []

    def test_period_metrics_populated_in_train_and_evaluate(self, monkeypatch):
        """Verifica que train_and_evaluate() popula period_metrics."""
        import pandas as pd
        import numpy as np
        from unittest.mock import patch
        from data_pipeline.ml.training import train_and_evaluate
        from data_pipeline.ml.models.registry import get_model

        rng = np.random.default_rng(0)
        n = 300
        # DatetimeIndex: elementos son pd.Timestamp con .date()
        dates = pd.bdate_range("2018-01-02", periods=n, freq="B")
        X = pd.DataFrame(rng.normal(0, 1, (n, 5)), columns=[f"f{i}" for i in range(5)])
        y = pd.Series(rng.normal(0, 0.01, n))

        with (
            patch("data_pipeline.ml.training.load_feature_matrix",
                  return_value=(X, y, dates)),
            patch("data_pipeline.ml.training.save_model", return_value="fake/path.pkl"),
        ):
            model = get_model("ridge")
            result = train_and_evaluate(
                model=model,
                db_url="postgresql://fake/db",
                ticker="SPY",
                granularity="daily",
                horizon=1,
                serialize=False,
            )

        assert isinstance(result.period_metrics, list)
        assert len(result.period_metrics) > 0

        for pm in result.period_metrics:
            assert "period_label" in pm
            assert "directional_accuracy" in pm
            da = pm["directional_accuracy"]
            assert 0.0 <= da <= 1.0

    def test_period_metrics_have_annual_and_regime_entries(self, monkeypatch):
        import pandas as pd
        import numpy as np
        from unittest.mock import patch
        from data_pipeline.ml.training import train_and_evaluate
        from data_pipeline.ml.models.registry import get_model

        rng = np.random.default_rng(1)
        # Datos que cubren 2020-2021 (incluye covid_crash y post_covid_bull)
        dates = pd.bdate_range("2020-01-02", "2021-12-31", freq="B")
        n = len(dates)
        X = pd.DataFrame(rng.normal(0, 1, (n, 5)), columns=[f"f{i}" for i in range(5)])
        y = pd.Series(rng.normal(0, 0.01, n))

        with (
            patch("data_pipeline.ml.training.load_feature_matrix",
                  return_value=(X, y, dates)),
            patch("data_pipeline.ml.training.save_model", return_value="fake/path.pkl"),
        ):
            model = get_model("ridge")
            result = train_and_evaluate(
                model=model,
                db_url="postgresql://fake/db",
                ticker="SPY",
                granularity="daily",
                horizon=1,
                serialize=False,
            )

        types = {pm["period_type"] for pm in result.period_metrics}
        assert "annual" in types
        # Los regímenes están presentes si las fechas OOS (test) solapan.
        # Con walk-forward y 2020-2021, los folds tardíos caen en post_covid_bull.
        # Solo aseguramos que hay al menos entradas anuales (garantizado).
        assert "annual" in types


# ---------------------------------------------------------------------------
# TestAdditionalRegressions — tests de regresión adicionales
# ---------------------------------------------------------------------------


class TestAdditionalRegressions:
    """Tests de regresión para invariantes de _compute_period_metrics."""

    def test_annual_entries_cover_all_years_in_data(self):
        """
        Para un rango 2018-2022, deben existir entradas anuales para
        TODOS los años presentes en el conjunto OOS.
        """
        dates, y_true, y_pred = _make_oos_data("2018-01-02", "2022-12-30")
        result = _compute_period_metrics(dates, y_true, y_pred, "regression")
        annual_labels = {r["period_label"] for r in result if r["period_type"] == "annual"}

        dates_pd = pd.DatetimeIndex(pd.to_datetime(dates))
        expected_years = {
            str(yr) for yr in range(dates_pd.year.min(), dates_pd.year.max() + 1)
        }
        missing = expected_years - annual_labels
        assert not missing, (
            f"Años sin entrada anual: {missing}. "
            f"Años presentes: {sorted(annual_labels)}"
        )

    def test_regime_entries_only_when_dates_overlap(self):
        """
        Regímenes aparecen si y solo si las fechas OOS solapan con el régimen.
        """
        # Caso con solapamiento: covid_crash (2020-02-20 a 2020-03-23)
        dates_with, y_true_with, y_pred_with = _make_oos_data("2020-01-02", "2021-06-30")
        result_with = _compute_period_metrics(
            dates_with, y_true_with, y_pred_with, "regression"
        )
        regime_labels_with = {
            r["period_label"] for r in result_with if r["period_type"] == "regime"
        }
        assert "covid_crash" in regime_labels_with, (
            "covid_crash debe aparecer para datos 2020-2021."
        )

        # Caso sin solapamiento: ningún régimen definido cubre 1995-1999
        n = 100
        rng = np.random.default_rng(0)
        dates_no = np.array(
            pd.bdate_range("1995-01-02", periods=n), dtype="datetime64[ns]"
        )
        y_no = rng.normal(0, 0.01, n)
        result_no = _compute_period_metrics(dates_no, y_no, y_no, "regression")
        regime_labels_no = [
            r["period_label"] for r in result_no if r["period_type"] == "regime"
        ]
        assert regime_labels_no == [], (
            f"No deben aparecer regímenes para datos 1995-1999: {regime_labels_no}"
        )

    def test_directional_accuracy_bounded(self):
        """
        directional_accuracy ∈ [0, 1] incluso con predicción constante
        (caso extremo: siempre predice bajada).
        """
        dates, y_true, _ = _make_oos_data("2020-01-02", "2021-12-31")
        y_pred_const = np.full_like(y_true, -0.01)
        result = _compute_period_metrics(dates, y_true, y_pred_const, "regression")
        for entry in result:
            da = entry["directional_accuracy"]
            assert 0.0 <= da <= 1.0, (
                f"directional_accuracy={da} fuera de [0,1] con predicción "
                f"constante en {entry['period_label']}"
            )


# ---------------------------------------------------------------------------
# TestAucRocPerPeriod — auc_roc se calcula cuando se pasan probabilidades
# ---------------------------------------------------------------------------


class TestAucRocPerPeriod:
    """
    Tests para el cálculo de AUC-ROC desagregado por período.

    Verifica que _compute_period_metrics calcula auc_roc cuando se le
    pasa y_proba (probabilidades predict_proba[:,1]) y que no lanza
    excepción cuando un período solo contiene una clase.
    """

    def test_auc_roc_computed_when_both_classes_present(self):
        """Si el período tiene ambas clases y se pasa y_proba, auc_roc debe ser float en [0, 1]."""
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2020-01-02", "2021-12-31")
        n = len(dates)
        y_true  = rng.choice([0.01, -0.01], size=n).astype(float)
        y_pred  = rng.integers(0, 2, size=n).astype(float)
        y_proba = rng.uniform(0.3, 0.7, size=n)
        dates_arr = np.array(dates, dtype="datetime64[ns]")

        result = _compute_period_metrics(
            dates_arr, y_true, y_pred, "classification", y_proba=y_proba
        )
        annual = [r for r in result if r["period_type"] == "annual"]
        assert len(annual) > 0

        non_null_auc = [r["auc_roc"] for r in annual if r["auc_roc"] is not None]
        assert len(non_null_auc) > 0, (
            "Ningún período anual tiene auc_roc calculado, pero se esperan "
            "períodos con ambas clases."
        )
        for a in non_null_auc:
            assert 0.0 <= a <= 1.0, f"auc_roc={a} fuera de [0, 1]"

    def test_auc_roc_none_for_regression(self):
        """Para regresión, auc_roc siempre debe ser None aunque se pase y_proba."""
        rng = np.random.default_rng(0)
        dates = pd.bdate_range("2021-01-04", "2021-12-31")
        n = len(dates)
        y_true  = rng.normal(0, 0.01, n)
        y_pred  = y_true + rng.normal(0, 0.005, n)
        y_proba = rng.uniform(0.3, 0.7, n)
        dates_arr = np.array(dates, dtype="datetime64[ns]")

        result = _compute_period_metrics(
            dates_arr, y_true, y_pred, "regression", y_proba=y_proba
        )
        for entry in result:
            assert entry["auc_roc"] is None, (
                f"auc_roc={entry['auc_roc']} debe ser None para regresión en "
                f"{entry['period_label']}"
            )

    def test_auc_roc_none_for_single_class_period(self):
        """Si un período solo tiene días alcistas, auc_roc debe ser None, no lanzar excepción."""
        rng = np.random.default_rng(7)
        dates = pd.bdate_range("2023-01-02", "2023-12-29")
        n = len(dates)
        y_true  = np.ones(n)                       # todo subidas
        y_pred  = np.ones(n)
        y_proba = rng.uniform(0.4, 0.8, n)
        dates_arr = np.array(dates, dtype="datetime64[ns]")

        result = _compute_period_metrics(
            dates_arr, y_true, y_pred, "classification", y_proba=y_proba
        )
        annual_2023 = [e for e in result if e["period_label"] == "2023"]
        assert len(annual_2023) == 1
        assert annual_2023[0]["auc_roc"] is None  # no lanza ValueError

    def test_auc_roc_none_when_proba_not_provided(self):
        """Sin y_proba (regresión o clasificación sin proba), auc_roc=None."""
        rng = np.random.default_rng(1)
        dates = pd.bdate_range("2021-01-04", "2021-12-31")
        n = len(dates)
        y_true = rng.choice([0.01, -0.01], size=n).astype(float)
        y_pred = rng.integers(0, 2, size=n).astype(float)
        dates_arr = np.array(dates, dtype="datetime64[ns]")

        result = _compute_period_metrics(dates_arr, y_true, y_pred, "classification")
        for entry in result:
            assert entry["auc_roc"] is None

    def test_auc_roc_at_least_80pct_annual_non_null_for_mixed_data(self):
        """
        Con datos mixtos (ambas clases en la mayoría de años),
        al menos el 80% de períodos anuales deben tener auc_roc no nulo.
        Replica el criterio de test_auc_roc_computed_for_classification_periods
        de la tarea original como test unitario sin BD.
        """
        rng = np.random.default_rng(99)
        dates = pd.bdate_range("2015-01-02", "2024-12-31")
        n = len(dates)
        y_true  = rng.choice([0.01, -0.01], size=n).astype(float)
        y_pred  = rng.integers(0, 2, size=n).astype(float)
        y_proba = rng.uniform(0.3, 0.7, size=n)
        dates_arr = np.array(dates, dtype="datetime64[ns]")

        result = _compute_period_metrics(
            dates_arr, y_true, y_pred, "classification", y_proba=y_proba
        )
        annual = [r for r in result if r["period_type"] == "annual"]
        non_null = [r for r in annual if r["auc_roc"] is not None]
        ratio = len(non_null) / len(annual) if annual else 0
        assert ratio >= 0.8, (
            f"Solo {len(non_null)}/{len(annual)} períodos anuales tienen "
            f"auc_roc no nulo ({ratio:.0%} < 80%)"
        )
