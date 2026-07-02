"""
Tests unitarios para data_pipeline/ml/ml_contract.py

Todos los tests usan datos sintéticos — no requieren conexión a DB.
El fixture principal genera un DataFrame coherente con el esquema
de market_features (~500 filas) que puede inyectarse directamente
en las funciones del contrato sin pasar por load_feature_matrix.
"""

from __future__ import annotations

import os
import tempfile
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from data_pipeline.ml.exceptions import (
    DataInsufficientError,
    FeatureColumnNotFoundError,
    HorizonTooLargeError,
    UnsupportedGranularityError,
    UnsupportedModelError,
)
from data_pipeline.ml.ml_contract import (
    DEFAULT_FEATURE_COLS,
    HORIZON_HARD_LIMIT,
    _build_target,
    _resample_dataframe,
    evaluate_model,
    load_model,
    predict,
    save_model,
    train_model,
    walk_forward_split,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

N_ROWS = 500
TRADING_DAYS_PER_YEAR = 252


@pytest.fixture(scope="module")
def synthetic_market_df() -> pd.DataFrame:
    """
    Genera un DataFrame sintético coherente con el esquema de market_features.

    - adj_close como random walk (seed fija para reproducibilidad).
    - log_return como diferencias de log(adj_close).
    - Volatilidades como rolling std anualizada.
    - vol_252d = NaN para las primeras 252 filas.
    - data_quality = 'ok' en todas las filas.
    """
    rng = np.random.default_rng(seed=42)

    start_date = pd.Timestamp("2020-01-02")
    dates = pd.bdate_range(start=start_date, periods=N_ROWS)

    # Precio como random walk log-normal
    log_prices = np.cumsum(rng.normal(0.0003, 0.01, N_ROWS))
    adj_close = 300 * np.exp(log_prices)
    close = adj_close * rng.uniform(0.999, 1.001, N_ROWS)

    log_return = np.concatenate([[np.nan], np.diff(np.log(adj_close))])
    daily_return = np.concatenate([[np.nan], np.diff(adj_close) / adj_close[:-1]])
    volume = rng.integers(50_000_000, 200_000_000, N_ROWS).astype(np.int64)

    df = pd.DataFrame(
        {
            "ticker": "SPY",
            "open": adj_close * rng.uniform(0.998, 1.002, N_ROWS),
            "high": adj_close * rng.uniform(1.001, 1.015, N_ROWS),
            "low": adj_close * rng.uniform(0.985, 0.999, N_ROWS),
            "close": close,
            "adj_close": adj_close,
            "volume": volume,
            "yield_spread_10y3m": rng.normal(0.5, 0.3, N_ROWS),
            "log_return": log_return,
            "daily_return": daily_return,
            "data_quality": "ok",
        },
        index=dates,
    )
    df.index.name = "date"

    # Volatilidades anualizadas como rolling std de log_return
    for window in (5, 10, 21, 63, 126, 252):
        df[f"vol_{window}d"] = (
            df["log_return"].rolling(window).std() * np.sqrt(252)
        )

    # Momentos como retorno acumulado
    for window in (5, 10, 21, 63, 126, 252):
        df[f"momentum_{window}d"] = (
            df["log_return"].rolling(window).sum()
        )

    return df


@pytest.fixture(scope="module")
def clean_feature_matrix(synthetic_market_df):
    """
    Devuelve (X, y, dates) sin NaN, con shift(1) aplicado, como lo haría
    load_feature_matrix. Permite testear las funciones downstream sin DB.
    """
    df = synthetic_market_df.copy()
    # Filtrar has_full_history (vol_252d no nulo)
    df = df[df["vol_252d"].notna()]

    feature_cols = [c for c in DEFAULT_FEATURE_COLS if c in df.columns]
    X = df[feature_cols].shift(1)
    y = df["log_return"].shift(-1)
    y.name = "target"

    valid_mask = X.notna().all(axis=1) & y.notna()
    X = X.loc[valid_mask]
    y = y.loc[valid_mask]
    dates = pd.DatetimeIndex(X.index)

    return X, y, dates


# ---------------------------------------------------------------------------
# Tests de construcción de features y target
# ---------------------------------------------------------------------------


class TestShiftIsApplied:
    """Verifica que X[t] contiene features de t-1, no de t."""

    def test_shift_is_applied(self, synthetic_market_df):
        """
        El valor de X en la fila i debe coincidir con el valor de la
        columna de features en la fila i-1 del DataFrame original.
        """
        df = synthetic_market_df.dropna(subset=["vol_252d"])
        feature_col = "vol_21d"

        X = df[[feature_col]].shift(1)
        valid_mask = X.notna().all(axis=1)
        X = X.loc[valid_mask]

        # Para cada fila i en X, su valor debe ser el de la fila anterior en df
        df_filtered = df.loc[X.index]
        for i in range(1, min(10, len(X))):
            current_date = X.index[i]
            prev_date = df_filtered.index[df_filtered.index.get_loc(current_date) - 1]
            assert X.loc[current_date, feature_col] == pytest.approx(
                df.loc[prev_date, feature_col]
            ), (
                f"Leakage detectado: X[{current_date}][{feature_col}] "
                f"debe ser el valor de {prev_date}, no de {current_date}."
            )

    def test_no_data_leakage(self, synthetic_market_df):
        """
        Entrena un modelo sobre datos donde y es perfectamente predecible
        SIN shift (leakage), y verifica que CON shift el R² < 0.1.

        La señal perfecta sin shift: X[t] = log_return[t], y[t] = log_return[t].
        Con shift(1): X[t] = log_return[t-1], que no predice log_return[t].
        """
        df = synthetic_market_df.dropna().copy()

        # X sin shift (leakage perfecto: predice su propio valor)
        X_leaky = df[["log_return"]].rename(columns={"log_return": "feature"})
        y = df["log_return"]
        valid = X_leaky.notna().all(axis=1) & y.notna()
        X_leaky = X_leaky.loc[valid]
        y_valid = y.loc[valid]

        # X con shift (correcto: usa el retorno del día anterior)
        X_shifted = df[["log_return"]].shift(1).rename(columns={"log_return": "feature"})
        X_shifted = X_shifted.loc[valid]
        valid_shifted = X_shifted.notna().all(axis=1)
        X_shifted_clean = X_shifted.loc[valid_shifted]
        y_shifted_clean = y_valid.loc[valid_shifted]

        from sklearn.linear_model import Ridge

        # Modelo con leakage: debería tener R² ≈ 1.0
        model_leaky = Ridge(alpha=0.001)
        model_leaky.fit(X_leaky, y_valid)
        r2_leaky = model_leaky.score(X_leaky, y_valid)
        assert r2_leaky > 0.99, f"El modelo con leakage debería tener R²≈1, obtuvo {r2_leaky:.4f}"

        # Modelo con shift correcto: R² debe ser bajo (ruido de mercado)
        model_shifted = Ridge(alpha=1.0)
        model_shifted.fit(X_shifted_clean, y_shifted_clean)
        r2_shifted = model_shifted.score(X_shifted_clean, y_shifted_clean)
        assert r2_shifted < 0.1, (
            f"Con shift correcto el R² debe ser < 0.1, obtuvo {r2_shifted:.4f}. "
            "Posible data leakage en la construcción de X."
        )


class TestTargetConstruction:
    """Verifica la construcción correcta del vector target."""

    def test_target_construction_daily_horizon1(self, synthetic_market_df):
        """y[t] == log_return[t+1] para granularity='daily', horizon=1."""
        df = synthetic_market_df.dropna(subset=["log_return"]).copy()
        y = _build_target(df, horizon=1)

        # Para el penúltimo índice, y debe ser el log_return del siguiente día
        for i in range(10, 20):
            current_date = df.index[i]
            next_date = df.index[i + 1]
            if pd.notna(y.loc[current_date]) and pd.notna(df.loc[next_date, "log_return"]):
                assert y.loc[current_date] == pytest.approx(
                    df.loc[next_date, "log_return"], rel=1e-6
                ), (
                    f"Target incorrecto en {current_date}: "
                    f"esperado {df.loc[next_date, 'log_return']:.6f}, "
                    f"obtenido {y.loc[current_date]:.6f}"
                )

    def test_target_construction_horizon5(self, synthetic_market_df):
        """
        Para horizon=5: y[t] == sum(log_return[t+1:t+6]).
        Verificado manualmente en un subconjunto de filas.
        """
        df = synthetic_market_df.dropna(subset=["log_return"]).copy()
        y = _build_target(df, horizon=5)

        # Verificar en filas centrales donde no haya NaN
        for i in range(50, 60):
            current_date = df.index[i]
            # Suma de los 5 retornos futuros
            future_returns = [
                df["log_return"].iloc[i + j] for j in range(1, 6)
                if i + j < len(df)
            ]
            if len(future_returns) == 5 and pd.notna(y.loc[current_date]):
                expected = sum(future_returns)
                assert y.loc[current_date] == pytest.approx(expected, rel=1e-4), (
                    f"Target horizon=5 incorrecto en {current_date}: "
                    f"esperado {expected:.6f}, obtenido {y.loc[current_date]:.6f}"
                )

    def test_target_horizon_gt1_is_forward_not_backward(self, synthetic_market_df):
        """
        Test de regresión: verifica que _build_target para horizon > 1
        produce la suma de retornos FUTUROS, no pasados.

        Nota: el análisis del auditor identificó correctamente que la
        formulación `rolling(horizon).sum().shift(-horizon)` podría
        parecer una suma pasada, pero algebraicamente es equivalente a
        `shift(-1).rolling(horizon).sum().shift(-(horizon-1))`.
        Ambas producen sum(log_return[t+1], ..., log_return[t+horizon]).

        Este test valida la semántica directamente desde los valores
        individuales, sin depender de cuál formulación se use internamente.
        """
        df = synthetic_market_df.dropna(subset=["log_return"]).copy()
        y_actual = _build_target(df, horizon=5)

        # Verificar punto a punto que y[t] == sum de los 5 retornos futuros
        errors = 0
        for i in range(50, 70):
            current_date = df.index[i]
            if i + 5 >= len(df):
                continue
            future_sum = sum(df["log_return"].iloc[i + j] for j in range(1, 6))
            if pd.notna(y_actual.loc[current_date]):
                diff = abs(y_actual.loc[current_date] - future_sum)
                if diff > 1e-10:
                    errors += 1

        assert errors == 0, (
            f"_build_target con horizon=5 produjo {errors} filas donde "
            "y[t] != sum(lr[t+1]..lr[t+5]). "
            "El target está calculando retornos pasados en lugar de futuros."
        )

    def test_target_construction_weekly(self, synthetic_market_df):
        """
        Para granularity='weekly': y[t] == retorno de la semana siguiente.
        Verifica la propiedad aditiva de log-retornos tras resampleo.
        """
        df = synthetic_market_df.dropna(subset=["log_return"]).copy()
        resampled = _resample_dataframe(df, "weekly")
        y = _build_target(resampled, horizon=1)

        # Verificar al menos 5 semanas no nulas
        valid_y = y.dropna()
        assert len(valid_y) > 5, "Deben existir al menos 5 semanas con target válido."

        # Verificar que el target semanal es el log_return resampleado del período siguiente
        for i in range(5, min(15, len(valid_y))):
            current_date = valid_y.index[i]
            if i + 1 < len(resampled):
                next_date = resampled.index[i + 1]
                assert valid_y.iloc[i] == pytest.approx(
                    resampled.loc[next_date, "log_return"], rel=1e-6
                )


class TestHasFullHistoryFilter:
    """Verifica que filas con vol_252d == NaN se excluyen."""

    def test_has_full_history_filter(self, synthetic_market_df):
        """
        Ninguna fila de X o y debe corresponder a fechas donde
        vol_252d es NaN en el DataFrame original.
        """
        df = synthetic_market_df.copy()
        null_vol_dates = df[df["vol_252d"].isna()].index

        # Simular el filtrado que hace load_feature_matrix
        df_filtered = df[df["vol_252d"].notna()]
        feature_cols = [c for c in DEFAULT_FEATURE_COLS if c in df_filtered.columns]
        X = df_filtered[feature_cols].shift(1)
        y = df_filtered["log_return"].shift(-1)
        valid_mask = X.notna().all(axis=1) & y.notna()
        X = X.loc[valid_mask]

        # Ningún índice de X debe estar en las fechas con vol_252d nulo
        overlap = X.index.intersection(null_vol_dates)
        assert len(overlap) == 0, (
            f"Se encontraron {len(overlap)} filas con vol_252d=NULL en X: {overlap[:5]}"
        )

    def test_has_full_history_reduces_row_count(self, synthetic_market_df):
        """El filtro debe eliminar exactamente las filas con vol_252d nulo."""
        df = synthetic_market_df.copy()
        n_null = df["vol_252d"].isna().sum()
        n_total = len(df)
        n_after = len(df[df["vol_252d"].notna()])
        assert n_after == n_total - n_null
        assert n_null > 0, "El fixture debe tener al menos 1 fila con vol_252d nulo."


# ---------------------------------------------------------------------------
# Tests de walk_forward_split
# ---------------------------------------------------------------------------


class TestWalkForwardSplit:
    """Garantías de causalidad temporal en los splits."""

    def test_walk_forward_no_future_data(self, clean_feature_matrix):
        """Para cada split, max(train_dates) < min(test_dates)."""
        X, y, dates = clean_feature_matrix

        for train_idx, test_idx in walk_forward_split(X, y, dates, n_splits=5):
            train_dates = dates[train_idx]
            test_dates = dates[test_idx]
            assert train_dates.max() < test_dates.min(), (
                f"Violación de causalidad: train_max={train_dates.max().date()}, "
                f"test_min={test_dates.min().date()}"
            )

    def test_walk_forward_yields_multiple_splits(self, clean_feature_matrix):
        """Debe generar al menos 1 split válido."""
        X, y, dates = clean_feature_matrix
        splits = list(walk_forward_split(X, y, dates, n_splits=5))
        assert len(splits) >= 1, "walk_forward_split debe generar al menos 1 split."

    def test_walk_forward_no_overlap(self, clean_feature_matrix):
        """No debe haber filas compartidas entre train y test."""
        X, y, dates = clean_feature_matrix
        for train_idx, test_idx in walk_forward_split(X, y, dates, n_splits=3):
            overlap = set(train_idx) & set(test_idx)
            assert len(overlap) == 0, f"Overlap encontrado: {len(overlap)} índices compartidos."

    def test_walk_forward_train_size_grows(self, clean_feature_matrix):
        """En walk-forward, el conjunto de train crece en cada fold."""
        X, y, dates = clean_feature_matrix
        train_sizes = [len(ti) for ti, _ in walk_forward_split(X, y, dates, n_splits=4)]
        for i in range(1, len(train_sizes)):
            assert train_sizes[i] >= train_sizes[i - 1], (
                f"El train no creció en fold {i}: {train_sizes[i-1]} → {train_sizes[i]}"
            )


# ---------------------------------------------------------------------------
# Tests de train_model y evaluate_model
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestTrainModel:
    """Tests del entrenamiento de modelos."""

    @pytest.mark.parametrize("model_type", ["linear", "random_forest", "gradient_boosting", "lasso"])
    def test_train_regression_models(self, clean_feature_matrix, model_type):
        """Todos los modelos de regresión deben entrenar y producir predicciones."""
        X, y, dates = clean_feature_matrix
        model = train_model(X, y, model_type=model_type, task_type="regression")
        preds = model.predict(X)
        assert len(preds) == len(X)
        assert not np.any(np.isnan(preds)), f"Predicciones NaN en {model_type}"

    @pytest.mark.parametrize("model_type", ["linear", "random_forest", "gradient_boosting"])
    def test_train_classification_models(self, clean_feature_matrix, model_type):
        """Los modelos de clasificación deben binarizar el target internamente."""
        X, y, dates = clean_feature_matrix
        model = train_model(X, y, model_type=model_type, task_type="classification")
        preds = model.predict(X)
        assert set(np.unique(preds)).issubset({0, 1}), (
            f"Predicciones de clasificación deben ser 0 o 1, obtuvo: {np.unique(preds)}"
        )

    def test_unsupported_model_raises(self, clean_feature_matrix):
        """Modelo no soportado debe lanzar UnsupportedModelError."""
        X, y, _ = clean_feature_matrix
        with pytest.raises(UnsupportedModelError):
            train_model(X, y, model_type="neural_network")

    def test_invalid_task_type_raises(self, clean_feature_matrix):
        """task_type inválido debe lanzar ValueError."""
        X, y, _ = clean_feature_matrix
        with pytest.raises(ValueError, match="task_type"):
            train_model(X, y, model_type="linear", task_type="clustering")


@pytest.mark.slow
class TestEvaluateModel:
    """Tests de las métricas de evaluación."""

    def test_regression_metrics_returned(self, clean_feature_matrix):
        """evaluate_model debe retornar mae, rmse, r2, directional_accuracy."""
        X, y, dates = clean_feature_matrix
        n = len(X)
        split = int(n * 0.8)
        model = train_model(X.iloc[:split], y.iloc[:split], "linear", task_type="regression")
        metrics = evaluate_model(model, X.iloc[split:], y.iloc[split:], task_type="regression")

        assert set(metrics.keys()) == {"mae", "rmse", "r2", "directional_accuracy"}
        assert metrics["mae"] >= 0
        assert metrics["rmse"] >= 0
        assert 0.0 <= metrics["directional_accuracy"] <= 1.0

    def test_classification_metrics_returned(self, clean_feature_matrix):
        """evaluate_model debe retornar accuracy, precision, recall, f1, roc_auc."""
        X, y, dates = clean_feature_matrix
        n = len(X)
        split = int(n * 0.8)
        model = train_model(X.iloc[:split], y.iloc[:split], "linear", task_type="classification")
        metrics = evaluate_model(model, X.iloc[split:], y.iloc[split:], task_type="classification")

        assert set(metrics.keys()) == {
            "accuracy", "precision", "recall", "f1",
            "roc_auc", "brier_score", "mcc", "recall_bearish",
        }
        for k, v in metrics.items():
            if k == "mcc":
                assert -1.0 <= v <= 1.0, f"Métrica {k}={v} fuera de rango [-1, 1]."
            else:
                assert 0.0 <= v <= 1.0, f"Métrica {k}={v} fuera de rango [0, 1]."

    def test_directional_accuracy_is_between_0_and_1(self, clean_feature_matrix):
        """directional_accuracy siempre debe estar en [0, 1]."""
        X, y, dates = clean_feature_matrix
        n = len(X)
        split = int(n * 0.8)
        model = train_model(X.iloc[:split], y.iloc[:split], "linear")
        metrics = evaluate_model(model, X.iloc[split:], y.iloc[split:])
        assert 0.0 <= metrics["directional_accuracy"] <= 1.0


# ---------------------------------------------------------------------------
# Tests de save_model / load_model (roundtrip)
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestSaveLoadRoundtrip:
    """Verifica que la serialización es transparente para las predicciones."""

    def test_save_load_roundtrip(self, clean_feature_matrix):
        """
        Las predicciones del modelo cargado desde disco deben ser
        idénticas a las del modelo original.
        """
        X, y, dates = clean_feature_matrix
        n = len(X)
        split = int(n * 0.8)

        model = train_model(X.iloc[:split], y.iloc[:split], "linear")

        metadata = {
            "ticker": "SPY",
            "granularity": "daily",
            "model_type": "linear",
            "horizon": 1,
            "task_type": "regression",
            "feature_cols": list(X.columns),
            "train_date_range": (
                dates[0].isoformat(),
                dates[split - 1].isoformat(),
            ),
            "eval_metrics": {"r2": 0.01},
            "n_train_samples": split,
            "model_params": {"alpha": 1.0},
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = save_model(model, metadata, model_dir=tmpdir)
            assert os.path.exists(model_path), "El fichero de modelo no fue creado."

            loaded_model, loaded_meta = load_model(model_path)

        X_test = X.iloc[split:]
        preds_original = model.predict(X_test)
        preds_loaded = loaded_model.predict(X_test)

        np.testing.assert_array_almost_equal(
            preds_original,
            preds_loaded,
            decimal=10,
            err_msg="Las predicciones del modelo cargado difieren del original.",
        )

        assert loaded_meta["ticker"] == "SPY"
        assert loaded_meta["model_type"] == "linear"

    def test_save_model_filename_format(self, clean_feature_matrix):
        """El nombre del fichero debe seguir el patrón especificado."""
        X, y, dates = clean_feature_matrix
        model = train_model(X, y, "random_forest")
        metadata = {
            "ticker": "SPY",
            "granularity": "weekly",
            "model_type": "random_forest",
            "horizon": 5,
            "task_type": "regression",
            "feature_cols": list(X.columns),
            "train_date_range": ("2020-01-01", "2021-12-31"),
            "eval_metrics": {},
            "n_train_samples": len(X),
            "model_params": {},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = save_model(model, metadata, model_dir=tmpdir)
            filename = os.path.basename(path)
            assert filename.startswith("SPY_weekly_random_forest_5d_")
            assert filename.endswith(".pkl")

    def test_load_model_file_not_found(self):
        """load_model debe lanzar FileNotFoundError para ruta inexistente."""
        with pytest.raises(FileNotFoundError):
            load_model("/ruta/inexistente/modelo.pkl")

    def test_save_model_missing_metadata_raises(self, clean_feature_matrix):
        """save_model debe lanzar ValueError si faltan campos obligatorios."""
        X, y, _ = clean_feature_matrix
        model = train_model(X, y, "linear")
        incomplete_metadata = {"ticker": "SPY"}  # faltan muchos campos
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(ValueError, match="Campos obligatorios faltantes"):
                save_model(model, incomplete_metadata, model_dir=tmpdir)


# ---------------------------------------------------------------------------
# Tests de barreras de horizonte (predict)
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestHorizonBarrier:
    """Tests de los límites hard-coded sobre el horizonte de predicción."""

    def _make_mock_model_and_metadata(self, feature_cols):
        """Helper que crea un modelo y metadata mínimos para testear predict()."""
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([0.001])

        metadata = {
            "ticker": "SPY",
            "granularity": "daily",
            "model_type": "linear",
            "horizon": 1,
            "task_type": "regression",
            "feature_cols": feature_cols,
            "quality_filter": ["ok", "warning"],
        }
        return mock_model, metadata

    def test_horizon_barrier_raises_for_large_horizon(self, clean_feature_matrix):
        """
        predict() debe lanzar HorizonTooLargeError cuando el horizonte
        total supera HORIZON_HARD_LIMIT (252 días de trading).
        """
        X, y, dates = clean_feature_matrix
        mock_model, metadata = self._make_mock_model_and_metadata(list(X.columns))
        # horizon=1 daily × n_steps=300 → 300 días > 252
        metadata["horizon"] = 1

        with patch(
            "data_pipeline.ml.ml_contract.load_feature_matrix",
            return_value=(X, y, dates),
        ):
            with pytest.raises(HorizonTooLargeError):
                predict(
                    mock_model,
                    metadata,
                    db_url="postgresql://fake",
                    n_steps=300,
                )

    def test_horizon_barrier_not_raised_for_small_horizon(self, clean_feature_matrix):
        """
        predict() NO debe lanzar HorizonTooLargeError para n_steps=1
        con horizon=1 diario.
        """
        X, y, dates = clean_feature_matrix
        mock_model, metadata = self._make_mock_model_and_metadata(list(X.columns))

        with patch(
            "data_pipeline.ml.ml_contract.load_feature_matrix",
            return_value=(X, y, dates),
        ):
            result = predict(
                mock_model,
                metadata,
                db_url="postgresql://fake",
                n_steps=1,
                as_of_date=dates[-2].date(),
            )
        assert len(result) == 1
        assert "predicted_return" in result.columns

    def test_predict_output_schema(self, clean_feature_matrix):
        """
        El DataFrame retornado por predict() debe tener las columnas
        especificadas en la documentación.
        """
        X, y, dates = clean_feature_matrix
        mock_model, metadata = self._make_mock_model_and_metadata(list(X.columns))

        with patch(
            "data_pipeline.ml.ml_contract.load_feature_matrix",
            return_value=(X, y, dates),
        ):
            result = predict(
                mock_model,
                metadata,
                db_url="postgresql://fake",
                n_steps=1,
                as_of_date=dates[-2].date(),
            )

        expected_cols = {
            "prediction_date",
            "target_date",
            "predicted_return",
            "model_type",
            "granularity",
            "horizon_step",
        }
        assert set(result.columns) == expected_cols


# ---------------------------------------------------------------------------
# Tests de resampleo temporal
# ---------------------------------------------------------------------------


class TestResampleo:
    """Tests del resampleo weekly / monthly."""

    def test_weekly_resample_reduces_rows(self, synthetic_market_df):
        """El resampleo semanal debe reducir el número de filas."""
        df = synthetic_market_df.dropna(subset=["log_return"]).copy()
        resampled = _resample_dataframe(df, "weekly")
        assert len(resampled) < len(df), "El resampleo semanal debe reducir filas."

    def test_monthly_resample_reduces_rows_more_than_weekly(self, synthetic_market_df):
        """El resampleo mensual debe producir menos filas que el semanal."""
        df = synthetic_market_df.dropna(subset=["log_return"]).copy()
        weekly = _resample_dataframe(df, "weekly")
        monthly = _resample_dataframe(df, "monthly")
        assert len(monthly) < len(weekly)

    def test_weekly_log_return_is_sum(self, synthetic_market_df):
        """
        log_return semanal debe ser la suma de los daily log_returns
        de la semana (propiedad aditiva).
        """
        df = synthetic_market_df.dropna(subset=["log_return"]).copy()
        resampled = _resample_dataframe(df, "weekly")

        # Tomar una semana concreta y verificar
        for week_end in resampled.index[5:10]:
            week_start = week_end - pd.Timedelta(days=6)
            daily_sum = df.loc[week_start:week_end, "log_return"].sum()
            if not np.isnan(resampled.loc[week_end, "log_return"]):
                assert resampled.loc[week_end, "log_return"] == pytest.approx(
                    daily_sum, rel=1e-6
                )


# ---------------------------------------------------------------------------
# Tests de excepciones de load_feature_matrix (sin DB, con mock)
# ---------------------------------------------------------------------------


class TestLoadFeatureMatrixExceptions:
    """Tests de validaciones en load_feature_matrix usando mocks."""

    def test_unsupported_granularity_raises(self):
        """Granularidad no soportada debe lanzar UnsupportedGranularityError."""
        from data_pipeline.ml.ml_contract import load_feature_matrix  # noqa: PLC0415

        with pytest.raises(UnsupportedGranularityError):
            load_feature_matrix(
                db_url="postgresql://fake",
                ticker="SPY",
                granularity="hourly",  # no soportada
            )

    def test_feature_column_not_found_raises(self, synthetic_market_df):
        """
        Solicitar una columna inexistente debe lanzar FeatureColumnNotFoundError.
        Mockea pd.read_sql para devolver datos sintéticos.
        """
        from data_pipeline.ml.ml_contract import load_feature_matrix  # noqa: PLC0415

        df_reset = synthetic_market_df.reset_index()
        df_reset["data_quality"] = "ok"
        # Añadir columnas mínimas requeridas
        for col in ["validated_at", "updated_at"]:
            df_reset[col] = pd.NaT

        with patch("sqlalchemy.create_engine") as mock_engine:
            mock_conn = MagicMock()
            mock_engine.return_value = mock_conn
            with patch("pandas.read_sql", return_value=df_reset):
                with pytest.raises(FeatureColumnNotFoundError):
                    load_feature_matrix(
                        db_url="postgresql://fake",
                        ticker="SPY",
                        feature_cols=["columna_que_no_existe"],
                    )
