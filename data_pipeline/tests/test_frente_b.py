"""
data_pipeline/tests/test_frente_b.py
======================================
Tests de Frente B — Fase 1:
  - Fix EPU PIT lag de 1 mes
  - nan_passthrough_cols preserva ventana 2001+
  - Imputación fold-aware (sin estadísticos globales)
  - news_lm_* excluido de lineales/redes
  - Matriz de feature counts por modelo correcta
  - Smoke test de plomería: XGBoost (passthrough) + Ridge (imputación)

Ejecución:
    venv/bin/python -m pytest data_pipeline/tests/test_frente_b.py -v
"""

from __future__ import annotations

import math
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

N_ROWS = 600


def _make_full_synthetic_df(n: int = N_ROWS) -> pd.DataFrame:
    """
    DataFrame sintético con TODAS las columnas del núcleo + extras.
    - Núcleo: siempre presente (2001-01-02+)
    - TLT: NaN para los primeros ~289 días (simula cobertura desde 2002)
    - GLD: NaN para los primeros ~580 días (simula cobertura desde 2005)
    - news_sentiment: NaN para ~80% (simula cobertura desde 2015)
    - news_lm_*: NaN para ~90% (simula cobertura desde 2019)
    """
    from data_pipeline.ml.ml_contract import (
        CORE_FEATURE_COLS,
        EXTRAS_NATIVE_COLS,
        EXTRAS_IMPUTED_COLS,
    )

    rng = np.random.default_rng(42)
    start = pd.Timestamp("2001-01-02")
    dates = pd.bdate_range(start=start, periods=n)

    # Precio base para log_return
    log_prices = np.cumsum(rng.normal(0.0003, 0.01, n))
    log_return = np.concatenate([[np.nan], np.diff(log_prices)])

    df = pd.DataFrame({"log_return": log_return, "data_quality": "ok"}, index=dates)
    df.index.name = "date"

    # Núcleo: columnas siempre presentes (random valores razonables)
    for col in CORE_FEATURE_COLS:
        df[col] = rng.normal(0.0, 1.0, n)
    # vol_252d necesita al menos una fila no-NaN para el filtro has_full_history
    df["vol_252d"] = rng.uniform(0.1, 0.3, n)

    # TLT: NaN primeros 289 días (~14 meses), luego cobertura
    tlt_nan_rows = min(289, n)
    df["tlt_return_21d"] = rng.normal(0.001, 0.02, n)
    df.iloc[:tlt_nan_rows, df.columns.get_loc("tlt_return_21d")] = np.nan

    # GLD: NaN primeros 400 días (~20 meses)
    gld_nan_rows = min(400, n)
    df["gld_close_norm"] = rng.normal(0.0, 1.0, n)
    df.iloc[:gld_nan_rows, df.columns.get_loc("gld_close_norm")] = np.nan

    # news_sentiment: NaN primeros 480 días (~80%)
    ns_nan_rows = min(480, n)
    df["news_sentiment_score"] = rng.normal(0.0, 0.5, n)
    df.iloc[:ns_nan_rows, df.columns.get_loc("news_sentiment_score")] = np.nan

    # news_lm_*: NaN primeros 540 días (~90%)
    lm_nan_rows = min(540, n)
    for col in ["news_lm_pos_ratio", "news_lm_neg_ratio", "news_lm_polarity"]:
        df[col] = rng.uniform(0.0, 0.5, n)
        df.iloc[:lm_nan_rows, df.columns.get_loc(col)] = np.nan

    return df


@pytest.fixture(scope="module")
def full_synthetic_df():
    return _make_full_synthetic_df()


# ---------------------------------------------------------------------------
# Test 1 — EPU PIT lag de 1 mes
# ---------------------------------------------------------------------------


class TestEpuPitLag:
    """Verifica que el fix PIT-02 asigna EPU_{M-1} a días del mes M."""

    def _mock_epu(self, monkeypatch, n_months: int = 12, start_year: int = 2020):
        from data_pipeline.tasks import advanced_sentiment as mod

        rows = []
        yr, mo = start_year, 1
        for i in range(n_months):
            rows.append({"Year": yr, "Month": mo, "epu_raw": float(100 + i * 10)})
            mo += 1
            if mo > 12:
                mo = 1
                yr += 1
        monkeypatch.setattr(mod, "_download_epu_excel", lambda: pd.DataFrame(rows))

    def test_first_valid_date_is_after_first_month(self, monkeypatch):
        """Con shift +1 mes, el primer valor no-NaN aparece después del mes 1."""
        self._mock_epu(monkeypatch, n_months=6)
        from data_pipeline.tasks.advanced_sentiment import fetch_epu_data

        result = fetch_epu_data.fn()
        non_null = result["epu_normalized"].dropna()
        assert len(non_null) > 0, "Debe haber al menos un valor no-nulo"

        first_valid = non_null.index.min()
        # El shift +1 mes desplaza el primer valor disponible al menos a Feb 2020
        assert first_valid >= pd.Timestamp("2020-02-01"), (
            f"Con PIT lag, primer EPU válido debe ser >= 2020-02-01. "
            f"Got: {first_valid.date()}"
        )

    def test_march_value_equals_z_score_of_february_epu(self, monkeypatch):
        """
        Regresión PIT-02: días de marzo 2020 deben tener z-score(EPU_Feb), no z-score(EPU_Mar).

        EPU Feb = 110 (2nd month, vals=[100,110,120,...]).
        Con shift: el valor z-score de Feb queda en 2020-03-01.
        Sin shift (bug viejo): z-score de Mar quedaría en 2020-03-01.
        """
        self._mock_epu(monkeypatch, n_months=12)
        from data_pipeline.tasks.advanced_sentiment import fetch_epu_data

        result = fetch_epu_data.fn()

        mar_1 = pd.Timestamp("2020-03-01")
        if mar_1 not in result.index or pd.isna(result.at[mar_1, "epu_normalized"]):
            pytest.skip("2020-03-01 sin datos válidos con estos mocks")

        mar_val = result.at[mar_1, "epu_normalized"]

        # z-score(EPU_Feb=110) usando expanding sobre [EPU_Jan=100, EPU_Feb=110]
        epu_jan, epu_feb = 100.0, 110.0
        exp_mean_2 = (epu_jan + epu_feb) / 2.0  # 105.0
        exp_std_2 = math.sqrt(((epu_jan - exp_mean_2) ** 2 + (epu_feb - exp_mean_2) ** 2) / 1.0)
        z_feb = (epu_feb - exp_mean_2) / exp_std_2  # ≈ 0.7071

        assert abs(mar_val - z_feb) < 1e-8, (
            f"Días de marzo deben tener z-score(EPU_Feb). "
            f"Esperado: {z_feb:.8f}  Obtenido: {mar_val:.8f}. "
            "Esto verifica el lag de 1 mes del fix PIT-02."
        )

    def test_intra_month_ffill_still_works(self, monkeypatch):
        """El ffill dentro del mes no se rompe con el shift."""
        self._mock_epu(monkeypatch, n_months=6)
        from data_pipeline.tasks.advanced_sentiment import fetch_epu_data

        result = fetch_epu_data.fn()

        # Buscar un mes con datos suficientes
        for month in range(3, 8):
            ts_1 = pd.Timestamp(f"2020-{month:02d}-01")
            ts_15 = pd.Timestamp(f"2020-{month:02d}-15")
            if ts_1 in result.index and ts_15 in result.index:
                v1 = result.at[ts_1, "epu_normalized"]
                v15 = result.at[ts_15, "epu_normalized"]
                if pd.notna(v1) and pd.notna(v15):
                    assert abs(v1 - v15) < 1e-10, (
                        f"ffill: día 1 y día 15 del mismo mes deben ser iguales. "
                        f"Mes {month}: d1={v1:.6f}, d15={v15:.6f}"
                    )
                    return  # test OK
        pytest.skip("No hay par (día 1, día 15) no-nulo en los mocks")


# ---------------------------------------------------------------------------
# Test 2 — nan_passthrough_cols preserva ventana 2001+
# ---------------------------------------------------------------------------


class TestNanPassthroughWindow:
    """Verifica que los extras no recortan la ventana de entrenamiento."""

    def _build_X_y(self, feature_cols, nan_passthrough_cols, df):
        """Simula lo que hace load_feature_matrix (sin DB)."""
        from data_pipeline.ml.ml_contract import CORE_FEATURE_COLS

        df_filtered = df[df["vol_252d"].notna()]
        X = df_filtered[feature_cols].shift(1)
        y = df_filtered["log_return"].shift(-1)
        y.name = "target"

        core_mask_cols = [c for c in feature_cols if c not in nan_passthrough_cols]
        valid_mask = X[core_mask_cols].notna().all(axis=1) & y.notna()
        X = X.loc[valid_mask]
        y = y.loc[valid_mask]
        return X, y, pd.DatetimeIndex(X.index)

    def test_with_passthrough_window_starts_at_core_first_row(self, full_synthetic_df):
        """
        Con nan_passthrough_cols=EXTRAS_NATIVE, la primera fila de X debe ser
        la misma que con solo el núcleo (2001-01-02 aprox.).
        """
        from data_pipeline.ml.ml_contract import (
            CORE_FEATURE_COLS,
            EXTRAS_NATIVE_COLS,
        )

        feature_cols = CORE_FEATURE_COLS + EXTRAS_NATIVE_COLS
        X_pass, y_pass, dates_pass = self._build_X_y(
            feature_cols, nan_passthrough_cols=EXTRAS_NATIVE_COLS, df=full_synthetic_df
        )
        X_core, y_core, dates_core = self._build_X_y(
            CORE_FEATURE_COLS, nan_passthrough_cols=[], df=full_synthetic_df
        )

        assert dates_pass[0] == dates_core[0], (
            f"Con passthrough, ventana debe arrancar igual que con solo núcleo. "
            f"Núcleo: {dates_core[0].date()}, Passthrough: {dates_pass[0].date()}"
        )

    def test_without_passthrough_window_shrinks(self, full_synthetic_df):
        """
        Sin passthrough, añadir extras de cobertura limitada recorta la ventana.
        """
        from data_pipeline.ml.ml_contract import CORE_FEATURE_COLS, EXTRAS_NATIVE_COLS

        feature_cols = CORE_FEATURE_COLS + EXTRAS_NATIVE_COLS
        X_no_pass, _, dates_no_pass = self._build_X_y(
            feature_cols, nan_passthrough_cols=[], df=full_synthetic_df
        )
        _, _, dates_core = self._build_X_y(
            CORE_FEATURE_COLS, nan_passthrough_cols=[], df=full_synthetic_df
        )

        assert dates_no_pass[0] > dates_core[0], (
            "Sin passthrough, la primera fila debe ser posterior a la del núcleo "
            "(las extras con NaN eliminan filas del principio)."
        )

    def test_passthrough_cols_preserve_nan_in_X(self, full_synthetic_df):
        """Las columnas passthrough deben tener NaN en X para los períodos sin datos."""
        from data_pipeline.ml.ml_contract import CORE_FEATURE_COLS, EXTRAS_NATIVE_COLS

        feature_cols = CORE_FEATURE_COLS + EXTRAS_NATIVE_COLS
        X_pass, _, _ = self._build_X_y(
            feature_cols, nan_passthrough_cols=EXTRAS_NATIVE_COLS, df=full_synthetic_df
        )

        for col in EXTRAS_NATIVE_COLS:
            if col in X_pass.columns:
                assert X_pass[col].isna().any(), (
                    f"Columna passthrough '{col}' debería tener NaN en X "
                    "(cobertura limitada → NaN al inicio de la serie)."
                )


# ---------------------------------------------------------------------------
# Test 3 — Imputación fold-aware (sin estadísticos globales)
# ---------------------------------------------------------------------------


class TestFoldAwareImputation:
    """Verifica que _apply_fold_imputation es estrictamente fold-aware."""

    def _make_X_with_nan(self, n_train=100, n_test=20, nan_frac=0.7):
        """X con NaN en columna 'extras': NaN en los primeros nan_frac%."""
        rng = np.random.default_rng(99)
        n_total = n_train + n_test
        vals = rng.normal(10.0, 2.0, n_total)
        nan_rows = int(n_total * nan_frac)
        vals[:nan_rows] = np.nan

        X = pd.DataFrame({
            "feature_core": rng.normal(0.0, 1.0, n_total),
            "extras_col":   vals,
        })
        X_train = X.iloc[:n_train].copy()
        X_test  = X.iloc[n_train:].copy()
        return X_train, X_test

    def test_imputation_uses_train_median_not_global(self):
        """
        La constante de imputación debe ser la mediana del TRAIN del fold,
        no la mediana global de todo el dataset.
        """
        from data_pipeline.ml.training import _apply_fold_imputation

        X_train, X_test = self._make_X_with_nan(n_train=200, n_test=50, nan_frac=0.6)

        X_tr_imp, X_te_imp, constants = _apply_fold_imputation(X_train, X_test)

        # Mediana solo sobre valores no-NaN del train
        train_valid = X_train["extras_col"].dropna()
        global_valid = pd.concat([X_train["extras_col"], X_test["extras_col"]]).dropna()

        train_median = float(train_valid.median())
        global_median = float(global_valid.median())

        # La constante almacenada debe ser la mediana del train
        assert abs(constants["extras_col"] - train_median) < 1e-10, (
            f"Constante almacenada debe ser mediana del train ({train_median:.4f}), "
            f"no la global ({global_median:.4f}). "
            f"Obtenida: {constants['extras_col']:.4f}"
        )

        # Verificar que train y global son distintos (garantía del test)
        assert abs(train_median - global_median) > 0.01, (
            "El test necesita que mediana de train ≠ mediana global para ser válido."
        )

    def test_imputation_fills_nan_in_train(self):
        """Tras _apply_fold_imputation, X_train no debe tener NaN en extras_col."""
        from data_pipeline.ml.training import _apply_fold_imputation

        X_train, X_test = self._make_X_with_nan(nan_frac=0.5)
        X_tr_imp, X_te_imp, constants = _apply_fold_imputation(X_train, X_test)

        assert X_tr_imp["extras_col"].isna().sum() == 0, (
            "X_train imputado no debe tener NaN en extras_col"
        )

    def test_availability_flags_created(self):
        """Se deben añadir columnas _available con 0.0 donde había NaN."""
        from data_pipeline.ml.training import _apply_fold_imputation

        X_train, X_test = self._make_X_with_nan(n_train=100, n_test=20, nan_frac=0.7)
        X_tr_imp, X_te_imp, constants = _apply_fold_imputation(X_train, X_test)

        assert "extras_col_available" in X_tr_imp.columns, (
            "Debe existir columna 'extras_col_available' en X_train imputado"
        )
        assert "extras_col_available" in X_te_imp.columns, (
            "Debe existir columna 'extras_col_available' en X_test imputado"
        )

        # Donde había NaN: flag = 0.0
        nan_mask_train = X_train["extras_col"].isna()
        assert (X_tr_imp.loc[nan_mask_train, "extras_col_available"] == 0.0).all(), (
            "Las posiciones originalmente NaN deben tener flag=0.0 (imputado)"
        )

        # Donde no había NaN: flag = 1.0
        not_nan_mask = ~X_train["extras_col"].isna()
        if not_nan_mask.any():
            assert (X_tr_imp.loc[not_nan_mask, "extras_col_available"] == 1.0).all(), (
                "Las posiciones con valor real deben tener flag=1.0 (disponible)"
            )

    def test_test_set_uses_train_constant_not_test_median(self):
        """El test set se imputa con la constante del TRAIN, no con la mediana del test."""
        from data_pipeline.ml.training import _apply_fold_imputation

        # Construir X_train con extras_col alta (media ~20) y X_test con extras_col baja (media ~5)
        rng = np.random.default_rng(7)
        n_train, n_test = 100, 30

        X_train = pd.DataFrame({
            "feature_core": rng.normal(0, 1, n_train),
            "extras_col": np.concatenate([
                np.full(60, np.nan),          # 60 NaN
                rng.normal(20.0, 1.0, n_train - 60),  # valores altos
            ]),
        })
        X_test = pd.DataFrame({
            "feature_core": rng.normal(0, 1, n_test),
            "extras_col": np.concatenate([
                np.full(10, np.nan),           # 10 NaN
                rng.normal(5.0, 1.0, n_test - 10),    # valores bajos
            ]),
        })

        X_tr_imp, X_te_imp, constants = _apply_fold_imputation(X_train, X_test)

        train_median = constants["extras_col"]
        test_fill_value = X_te_imp.loc[X_test["extras_col"].isna(), "extras_col"].iloc[0]

        assert abs(test_fill_value - train_median) < 1e-10, (
            f"X_test debe imputarse con la mediana del TRAIN ({train_median:.2f}), "
            f"no con la mediana del test (~5.0). "
            f"Obtenido: {test_fill_value:.2f}"
        )

    def test_no_imputation_when_no_nan(self):
        """Si no hay NaN, _apply_fold_imputation no modifica nada."""
        from data_pipeline.ml.training import _apply_fold_imputation

        X_train = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        X_test  = pd.DataFrame({"a": [7.0], "b": [8.0]})

        X_tr_out, X_te_out, constants = _apply_fold_imputation(X_train, X_test)

        assert constants == {}, "No debe haber constantes si no había NaN"
        assert list(X_tr_out.columns) == list(X_train.columns), (
            "No se deben añadir columnas _available si no había NaN"
        )


# ---------------------------------------------------------------------------
# Test 4 — news_lm excluido de lineales/redes
# ---------------------------------------------------------------------------


class TestNewsLmExcluded:
    """Verifica que news_lm_* no está en los feature-sets de lineales/redes."""

    _NEWS_LM_COLS = {"news_lm_pos_ratio", "news_lm_neg_ratio", "news_lm_polarity"}

    @pytest.mark.parametrize("model_name", ["ridge", "lasso", "lstm", "gru"])
    def test_news_lm_not_in_linear_networks(self, model_name):
        from data_pipeline.ml.ml_contract import FEATURE_COLS_BY_MODEL

        fc = set(FEATURE_COLS_BY_MODEL[model_name])
        overlap = fc & self._NEWS_LM_COLS
        assert len(overlap) == 0, (
            f"news_lm_* no debe estar en feature-set de '{model_name}'. "
            f"Columnas encontradas: {overlap}"
        )

    @pytest.mark.parametrize("model_name", ["xgboost", "xgboost_clf",
                                             "random_forest", "random_forest_clf",
                                             "stacking_clf"])
    def test_news_lm_present_in_native_nan_models(self, model_name):
        from data_pipeline.ml.ml_contract import FEATURE_COLS_BY_MODEL

        fc = set(FEATURE_COLS_BY_MODEL[model_name])
        assert self._NEWS_LM_COLS.issubset(fc), (
            f"news_lm_* debe estar en feature-set de '{model_name}' (NaN-nativo). "
            f"Faltantes: {self._NEWS_LM_COLS - fc}"
        )


# ---------------------------------------------------------------------------
# Test 5 — Matriz de feature counts
# ---------------------------------------------------------------------------


class TestFeatureCountMatrix:
    """Verifica el número de features por familia según la matriz de Frente B."""

    def test_core_has_44_features(self):
        from data_pipeline.ml.ml_contract import CORE_FEATURE_COLS
        assert len(CORE_FEATURE_COLS) == 44, (
            f"CORE_FEATURE_COLS debe tener 44 features. Tiene: {len(CORE_FEATURE_COLS)}"
        )

    def test_extras_native_has_6_features(self):
        from data_pipeline.ml.ml_contract import EXTRAS_NATIVE_COLS
        assert len(EXTRAS_NATIVE_COLS) == 6

    def test_extras_imputed_has_3_features(self):
        from data_pipeline.ml.ml_contract import EXTRAS_IMPUTED_COLS
        assert len(EXTRAS_IMPUTED_COLS) == 3

    @pytest.mark.parametrize("model_name,expected", [
        ("xgboost",           44 + 6),   # núcleo + 6 extras NaN-nativos
        ("xgboost_clf",       44 + 6),
        ("random_forest",     44 + 6),
        ("random_forest_clf", 44 + 6),
        ("stacking_clf",      44 + 6),
        ("ridge",             44 + 3),   # núcleo + 3 extras imputables (sin news_lm)
        ("lasso",             44 + 3),
        ("lstm",              44 + 3),
        ("gru",               44 + 3),
        ("baseline_mean",     44),        # solo núcleo
    ])
    def test_feature_count_by_model(self, model_name, expected):
        from data_pipeline.ml.ml_contract import FEATURE_COLS_BY_MODEL
        actual = len(FEATURE_COLS_BY_MODEL[model_name])
        assert actual == expected, (
            f"'{model_name}' debe tener {expected} features. Tiene: {actual}"
        )


# ---------------------------------------------------------------------------
# Test 6 — Smoke test de plomería (sin DB, datos sintéticos)
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestSmokePlumbing:
    """
    Smoke test: verifica que la plomería completa funciona para un modelo
    por mecanismo. Usa datos 100% sintéticos (sin DB, sin pkl).

    Criterios (Fase 3):
      - XGBoost (passthrough): entrena sin error de NaN, ventana 2001-01-02,
        ve núcleo + extras con NaN passthrough, nº features correcto.
      - Ridge (imputación): entrena sin error, flags presentes, imputación
        fold-aware verificada por test unitario, news_lm fuera.
    """

    def _synthetic_X_y(self, feature_cols, nan_passthrough_cols, n=N_ROWS):
        """Crea (X, y, dates) sintéticos con NaN en passthrough/imputed cols."""
        df = _make_full_synthetic_df(n)
        df_filtered = df[df["vol_252d"].notna()]
        X = df_filtered[feature_cols].shift(1)
        y = df_filtered["log_return"].shift(-1)
        y.name = "target"

        # valid_mask solo sobre columnas del núcleo
        core_mask_cols = [c for c in feature_cols if c not in nan_passthrough_cols]
        valid_mask = X[core_mask_cols].notna().all(axis=1) & y.notna()
        X = X.loc[valid_mask]
        y = y.loc[valid_mask]
        return X, y, pd.DatetimeIndex(X.index)

    def test_xgboost_passthrough_no_nan_error(self, full_synthetic_df):
        """XGBoost con extras NaN passthrough entrena sin excepción."""
        from data_pipeline.ml.ml_contract import (
            FEATURE_COLS_BY_MODEL,
            NAN_PASSTHROUGH_COLS_BY_MODEL,
        )
        from data_pipeline.ml.models.xgboost_model import XGBoostForecast

        feature_cols = FEATURE_COLS_BY_MODEL["xgboost"]
        nan_pass = NAN_PASSTHROUGH_COLS_BY_MODEL.get("xgboost", [])
        X, y, dates = self._synthetic_X_y(feature_cols, nan_pass)

        # Ventana arranca desde el inicio (2001-01-02 aprox.)
        assert dates[0].year <= 2001, (
            f"Ventana XGBoost debe arrancar en 2001. Arranca en: {dates[0].date()}"
        )

        # Las extras deben tener NaN (passthrough)
        from data_pipeline.ml.ml_contract import EXTRAS_NATIVE_COLS
        for col in EXTRAS_NATIVE_COLS:
            if col in X.columns:
                assert X[col].isna().any(), (
                    f"Columna '{col}' debe tener NaN en X (passthrough activo)"
                )

        # Entrenar sin excepción
        model = XGBoostForecast(n_estimators=10, max_depth=2)
        model.fit(X, y > 0)  # clasificación simple
        preds = model.predict(X)
        assert len(preds) == len(X)
        assert not np.any(np.isnan(preds.astype(float))), (
            "Predicciones no deben ser NaN con XGBoost NaN-nativo"
        )

    def test_xgboost_feature_count(self, full_synthetic_df):
        """XGBoost debe ver núcleo(44) + extras_native(6) = 50 features."""
        from data_pipeline.ml.ml_contract import FEATURE_COLS_BY_MODEL

        assert len(FEATURE_COLS_BY_MODEL["xgboost"]) == 50

    def test_ridge_imputation_no_error(self, full_synthetic_df):
        """Ridge con imputación fold-aware entrena sin excepción."""
        from data_pipeline.ml.ml_contract import (
            FEATURE_COLS_BY_MODEL,
            NAN_PASSTHROUGH_COLS_BY_MODEL,
        )
        from data_pipeline.ml.training import _apply_fold_imputation
        from data_pipeline.ml.models.linear import RidgeForecast

        feature_cols = FEATURE_COLS_BY_MODEL["ridge"]
        nan_pass = NAN_PASSTHROUGH_COLS_BY_MODEL.get("ridge", [])
        X, y, dates = self._synthetic_X_y(feature_cols, nan_pass)

        # Simular un fold del walk-forward
        split = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        X_train_imp, X_test_imp, constants = _apply_fold_imputation(X_train, X_test)

        # Después de imputación: no debe haber NaN en X_train
        assert X_train_imp.isna().sum().sum() == 0, (
            "X_train imputado no debe tener NaN (Ridge no tolera NaN)"
        )

        # Ridge entrena sin excepción
        model = RidgeForecast(alpha=1.0)
        model.fit(X_train_imp, y_train)
        preds = model.predict(X_test_imp)
        assert len(preds) == len(X_test_imp)
        assert not np.any(np.isnan(preds.astype(float))), (
            "Predicciones de Ridge no deben ser NaN tras imputación"
        )

    def test_ridge_feature_count_without_news_lm(self):
        """Ridge debe ver núcleo(44) + extras_imputed(3) = 47 features (sin news_lm)."""
        from data_pipeline.ml.ml_contract import FEATURE_COLS_BY_MODEL

        fc = FEATURE_COLS_BY_MODEL["ridge"]
        assert len(fc) == 47, f"Ridge: esperado 47 features, tiene {len(fc)}"

        # Confirmar que news_lm no está
        for col in ["news_lm_pos_ratio", "news_lm_neg_ratio", "news_lm_polarity"]:
            assert col not in fc, f"news_lm '{col}' no debe estar en feature-set de Ridge"

    def test_stacking_meta_never_sees_nan(self, full_synthetic_df):
        """
        El meta-modelo del stacking solo recibe OOF predictions + context cols.
        Las context cols (_CONTEXT_COLS) están en el núcleo → no tienen NaN.
        """
        from data_pipeline.ml.stacking import _CONTEXT_COLS
        from data_pipeline.ml.ml_contract import CORE_FEATURE_COLS

        # Verificar que _CONTEXT_COLS están todas en el núcleo
        for col in _CONTEXT_COLS:
            assert col in CORE_FEATURE_COLS, (
                f"Context col '{col}' debe estar en CORE_FEATURE_COLS para que "
                "el meta-modelo del stacking no reciba NaN."
            )


# ---------------------------------------------------------------------------
# Test 7 — Hardening: imputación robusta a fold con feature toda-NaN
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestAllNanFoldHardening:
    """
    Verifica que _apply_fold_imputation maneja correctamente el caso en que
    una columna extra está enteramente NaN en el train del fold (folds tempranos
    del walk-forward: news_sentiment <2015, GLD <2005, TLT <2002).

    Criterios de aceptación:
      (a) No excepción al entrenar Ridge en walk-forward con extra toda-NaN temprano.
      (b) flag = 0.0 en TODAS las filas del fold sin datos (train y test).
      (c) flag = 1.0 en folds posteriores donde el dato es real.
      (d) valor imputado = 0.0 (no NaN) en el fold sin datos.
    """

    def test_all_nan_train_no_warning(self):
        """No RuntimeWarning cuando la columna de train es enteramente NaN."""
        import warnings
        from data_pipeline.ml.training import _apply_fold_imputation

        X_train = pd.DataFrame({
            "core": [1.0, 2.0, 3.0],
            "extra": [np.nan, np.nan, np.nan],
        })
        X_test = pd.DataFrame({
            "core": [4.0, 5.0],
            "extra": [np.nan, np.nan],
        })
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            _apply_fold_imputation(X_train, X_test)  # must not raise

    def test_all_nan_train_flag_forced_zero_in_train_and_test(self):
        """(b) Con train todo-NaN, flag=0.0 en TODAS las filas de train y test."""
        from data_pipeline.ml.training import _apply_fold_imputation

        X_train = pd.DataFrame({
            "core": [1.0, 2.0, 3.0],
            "extra": [np.nan, np.nan, np.nan],
        })
        # Test tiene un valor real (1.5) — flag debe seguir siendo 0.0
        X_test = pd.DataFrame({
            "core": [4.0, 5.0],
            "extra": [1.5, np.nan],
        })
        X_tr, X_te, consts = _apply_fold_imputation(X_train, X_test)

        assert (X_tr["extra_available"] == 0.0).all(), (
            "Con train todo-NaN, extra_available debe ser 0.0 en todo el train"
        )
        assert (X_te["extra_available"] == 0.0).all(), (
            "Con train todo-NaN, extra_available debe ser 0.0 en todo el test "
            "(aunque el test tenga valores reales)"
        )

    def test_all_nan_train_value_is_zero_not_nan(self):
        """(d) Con train todo-NaN, valor imputado = 0.0 (no NaN) en train y test."""
        from data_pipeline.ml.training import _apply_fold_imputation

        X_train = pd.DataFrame({
            "core": [1.0, 2.0, 3.0],
            "extra": [np.nan, np.nan, np.nan],
        })
        X_test = pd.DataFrame({
            "core": [4.0, 5.0],
            "extra": [np.nan, np.nan],
        })
        X_tr, X_te, consts = _apply_fold_imputation(X_train, X_test)

        assert X_tr["extra"].isna().sum() == 0, "X_train no debe tener NaN en extra tras imputar"
        assert X_te["extra"].isna().sum() == 0, "X_test no debe tener NaN en extra tras imputar"
        assert (X_tr["extra"] == 0.0).all(), "Valor imputado en train debe ser 0.0"
        assert (X_te["extra"] == 0.0).all(), "Valor imputado en test debe ser 0.0"
        assert consts["extra"] == 0.0, "Constante guardada debe ser 0.0 cuando train es todo-NaN"

    def test_later_fold_flag_is_one_where_real(self):
        """(c) En fold posterior con datos reales, flag=1.0 donde el dato existe."""
        from data_pipeline.ml.training import _apply_fold_imputation

        rng = np.random.default_rng(42)
        n_train = 50
        extra_vals = np.concatenate([
            np.full(20, np.nan),
            rng.normal(0.5, 0.1, n_train - 20),
        ])
        X_train = pd.DataFrame({
            "core": rng.normal(0, 1, n_train),
            "extra": extra_vals,
        })
        X_test = pd.DataFrame({
            "core": rng.normal(0, 1, 10),
            "extra": rng.normal(0.5, 0.1, 10),
        })

        X_tr, X_te, consts = _apply_fold_imputation(X_train, X_test)

        real_mask = X_train["extra"].notna()
        assert (X_tr.loc[real_mask, "extra_available"] == 1.0).all(), (
            "En fold con datos reales, flag=1.0 donde el dato existe en train"
        )
        assert (X_te["extra_available"] == 1.0).all(), (
            "Test set con todos datos reales debe tener flag=1.0"
        )

    def test_walk_forward_ridge_with_all_nan_early_folds(self):
        """
        End-to-end: Ridge en walk-forward con extra toda-NaN en folds tempranos
        y datos reales en folds tardíos. Verifica criterios (a)-(d).
        """
        from data_pipeline.ml.training import _apply_fold_imputation
        from data_pipeline.ml.models.linear import RidgeForecast
        from sklearn.model_selection import TimeSeriesSplit

        rng = np.random.default_rng(42)
        n = 300

        extra_vals = np.concatenate([
            np.full(200, np.nan),      # primeros 200: sin cobertura
            rng.normal(0.5, 0.1, 100), # últimos 100: datos reales
        ])
        X = pd.DataFrame({
            "core": rng.normal(0, 1, n),
            "extra": extra_vals,
        })
        y = pd.Series(rng.normal(0, 1, n))

        tscv = TimeSeriesSplit(n_splits=4)
        all_nan_folds_seen = False
        real_folds_seen = False

        for fold_i, (train_idx, test_idx) in enumerate(tscv.split(X)):
            X_train = X.iloc[train_idx].copy()
            X_test  = X.iloc[test_idx].copy()
            y_train = y.iloc[train_idx]

            X_tr, X_te, consts = _apply_fold_imputation(X_train, X_test)

            # (d) No NaN tras imputar en ningún fold
            assert X_tr["extra"].isna().sum() == 0, f"Fold {fold_i}: NaN en X_train tras imputar"
            assert X_te["extra"].isna().sum() == 0, f"Fold {fold_i}: NaN en X_test tras imputar"

            if not X_train["extra"].notna().any():
                # (b) Fold todo-NaN: flags forzados a 0.0 en train y test
                assert (X_tr["extra_available"] == 0.0).all(), (
                    f"Fold {fold_i} (todo-NaN): flag en train debe ser 0.0"
                )
                assert (X_te["extra_available"] == 0.0).all(), (
                    f"Fold {fold_i} (todo-NaN): flag en test debe ser 0.0"
                )
                assert consts.get("extra") == 0.0, (
                    f"Fold {fold_i} (todo-NaN): constante debe ser 0.0"
                )
                all_nan_folds_seen = True
            else:
                # (c) Fold con datos: flag=1.0 donde dato es real en train
                real_mask = X_train["extra"].notna()
                if real_mask.any():
                    assert (X_tr.loc[real_mask, "extra_available"] == 1.0).all(), (
                        f"Fold {fold_i}: posiciones reales en train deben tener flag=1.0"
                    )
                real_folds_seen = True

            # (a) Ridge entrena sin excepción en cada fold
            model = RidgeForecast(alpha=1.0)
            model.fit(X_tr, y_train)

        assert all_nan_folds_seen, "Debe haber al menos un fold todo-NaN en el walk-forward"
        assert real_folds_seen, "Debe haber al menos un fold con datos reales"
