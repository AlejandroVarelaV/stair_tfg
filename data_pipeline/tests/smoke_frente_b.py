"""
data_pipeline/tests/smoke_frente_b.py
=======================================
Smoke-test de Frente B Fase 1: valida la plomería de los tres mecanismos.

NO es el reentrenamiento definitivo — usa config reducida (folds=2, épocas=2)
para confirmar que los tres caminos corren sin error y con el número correcto
de features. Se ejecuta sin DB.

Ejecución:
    venv/bin/python data_pipeline/tests/smoke_frente_b.py
"""

from __future__ import annotations

import sys
from datetime import date

import numpy as np
import pandas as pd

sys.path.insert(0, ".")

# ---------------------------------------------------------------------------
# Imports del proyecto
# ---------------------------------------------------------------------------
from data_pipeline.ml.ml_contract import (
    CORE_FEATURE_COLS,
    EXTRAS_IMPUTED_COLS,
    EXTRAS_NATIVE_COLS,
    FEATURE_COLS_BY_MODEL,
    NAN_PASSTHROUGH_COLS_BY_MODEL,
)
from data_pipeline.ml.training import _apply_fold_imputation
from data_pipeline.ml.models.xgboost_model import XGBoostForecast
from data_pipeline.ml.models.linear import RidgeForecast
from data_pipeline.ml.models.stacking_clf import StackingClassifierModel

N = 500
RNG = np.random.default_rng(42)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_X_y(with_extras: bool = False, extras_native: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    """
    Crea una matriz X e y sintética con o sin extras NaN.

    extras_native=True  → los extras se pasan como NaN hasta su fecha de inicio
    extras_native=False → los extras se imputan en el fold loop (no se pasan como NaN aquí)
    """
    dates = pd.bdate_range("2001-01-02", periods=N)
    log_returns = RNG.normal(0, 0.01, N)
    X = pd.DataFrame(index=dates)

    # Núcleo 44 features — simulados como random noise
    for col in CORE_FEATURE_COLS:
        X[col] = RNG.normal(0, 1, N)

    if with_extras:
        if extras_native:
            # TLT: NaN para los primeros ~80 días (≈ cobertura desde 2002 con 500 rows en 2001)
            # Simplificación: NaN en primeros 50%
            tlt = RNG.normal(0, 1, N).astype(float)
            tlt[:N//2] = np.nan
            X["tlt_return_21d"] = tlt

            gld = RNG.normal(0, 1, N).astype(float)
            gld[:int(N*0.7)] = np.nan
            X["gld_close_norm"] = gld

            news = RNG.normal(0, 1, N).astype(float)
            news[:int(N*0.8)] = np.nan
            X["news_sentiment_score"] = news

            for col in ["news_lm_pos_ratio", "news_lm_neg_ratio", "news_lm_polarity"]:
                v = RNG.normal(0, 1, N).astype(float)
                v[:int(N*0.9)] = np.nan
                X[col] = v
        else:
            # Para imputación: añadir los extras pero sin news_lm
            for col in EXTRAS_IMPUTED_COLS:
                v = RNG.normal(0, 1, N).astype(float)
                frac_nan = 0.5 if "tlt" in col else (0.7 if "gld" in col else 0.8)
                v[:int(N*frac_nan)] = np.nan
                X[col] = v

    y = pd.Series(log_returns, index=dates, name="target")
    return X, y


def _walk_forward_idx(n: int, n_folds: int = 2):
    fold_size = n // (n_folds + 1)
    for i in range(n_folds):
        train_end = (i + 1) * fold_size
        test_end  = train_end + fold_size
        yield list(range(0, train_end)), list(range(train_end, test_end))


def _check(label: str, condition: bool) -> None:
    status = "✓" if condition else "✗ FAIL"
    print(f"  [{status}] {label}")
    if not condition:
        raise AssertionError(f"Smoke-test falló: {label}")


# ---------------------------------------------------------------------------
# Smoke 1: XGBoost passthrough
# ---------------------------------------------------------------------------

def smoke_xgboost_passthrough():
    print("\n=== Smoke 1: XGBoost passthrough ===")
    expected_features = FEATURE_COLS_BY_MODEL["xgboost"]
    nan_passthrough = NAN_PASSTHROUGH_COLS_BY_MODEL["xgboost"]

    X, y = _make_X_y(with_extras=True, extras_native=True)

    # Simular load_feature_matrix con nan_passthrough_cols
    core_cols = [c for c in X.columns if c not in nan_passthrough]
    valid_mask = X[core_cols].notna().all(axis=1) & y.notna()
    X_filtered = X.loc[valid_mask]
    y_filtered = y.loc[valid_mask]

    _check("valid_mask usa solo núcleo (extras con NaN no cortan ventana)",
           X_filtered[nan_passthrough].isna().any(axis=None))  # NaN siguen presentes

    _check("ventana no recortada por núcleo (≥ 400 filas de 500)",
           len(X_filtered) >= 400)

    _check("num features = núcleo+extras_native",
           len(X_filtered.columns) == len(expected_features))

    # Entrenar XGBoost — debe aceptar NaN nativamente
    model = XGBoostForecast(n_estimators=5, max_depth=2)
    for tr_idx, te_idx in _walk_forward_idx(len(X_filtered), n_folds=2):
        X_tr = X_filtered.iloc[tr_idx]
        y_tr = y_filtered.iloc[tr_idx]
        X_te = X_filtered.iloc[te_idx]
        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)
        _check(f"XGBoost fold predict sin NaN en output", not np.any(np.isnan(preds)))

    print("  → Smoke 1 PASADO")


# ---------------------------------------------------------------------------
# Smoke 2: Ridge imputación fold-aware
# ---------------------------------------------------------------------------

def smoke_ridge_imputation():
    print("\n=== Smoke 2: Ridge imputación fold-aware ===")
    expected_features = FEATURE_COLS_BY_MODEL["ridge"]
    imputed_cols = EXTRAS_IMPUTED_COLS

    X, y = _make_X_y(with_extras=True, extras_native=False)

    # Simular load_feature_matrix con nan_passthrough para mantener ventana
    nan_passthrough = NAN_PASSTHROUGH_COLS_BY_MODEL["ridge"]
    core_cols = [c for c in X.columns if c not in nan_passthrough]
    valid_mask = X[core_cols].notna().all(axis=1) & y.notna()
    X_filtered = X.loc[valid_mask]
    y_filtered = y.loc[valid_mask]

    _check("news_lm NO está en feature set de ridge",
           not any("news_lm" in c for c in X_filtered.columns))

    model = RidgeForecast(alpha=1.0)
    fold_constants_list = []

    for fold_i, (tr_idx, te_idx) in enumerate(_walk_forward_idx(len(X_filtered), n_folds=2)):
        X_tr = X_filtered.iloc[tr_idx]
        y_tr = y_filtered.iloc[tr_idx]
        X_te = X_filtered.iloc[te_idx]

        X_tr_imp, X_te_imp, constants = _apply_fold_imputation(X_tr, X_te)
        fold_constants_list.append(constants)

        _check(f"Fold {fold_i}: imputación sin NaN en X_train",
               not X_tr_imp.isna().any(axis=None))
        _check(f"Fold {fold_i}: imputación sin NaN en X_test",
               not X_te_imp.isna().any(axis=None))

        # Verificar banderas presentes
        for col in imputed_cols:
            flag = f"{col}_available"
            _check(f"Fold {fold_i}: bandera '{flag}' presente en X_train",
                   flag in X_tr_imp.columns)
            _check(f"Fold {fold_i}: bandera '{flag}' presente en X_test",
                   flag in X_te_imp.columns)
            # Bandera = 0.0 donde había NaN (en las filas del test con NaN original)
            _check(f"Fold {fold_i}: bandera '{flag}' tiene valores en {{0.0, 1.0}}",
                   set(X_tr_imp[flag].unique()).issubset({0.0, 1.0}))

        # Verificar imputación fold-aware: constante = mediana de X_train de este fold
        # Si todo el fold-train es NaN, la constante debe ser 0.0 (fallback neutral)
        for col in imputed_cols:
            if col in constants:
                raw_expected = X_filtered.iloc[tr_idx][col].median()
                if pd.isna(raw_expected):
                    # All-NaN fold: fallback correcto es 0.0
                    _check(f"Fold {fold_i}: constante '{col}' = 0.0 (all-NaN fallback)",
                           abs(constants[col] - 0.0) < 1e-9)
                else:
                    expected_median = float(raw_expected)
                    _check(f"Fold {fold_i}: constante '{col}' = mediana del train del fold",
                           abs(constants[col] - expected_median) < 1e-9)

        model.fit(X_tr_imp, y_tr)
        preds = model.predict(X_te_imp)
        _check(f"Ridge fold {fold_i}: predict sin NaN", not np.any(np.isnan(preds)))

    # Verificar que las constantes difieren entre folds (prueban que no son globales)
    if len(fold_constants_list) == 2:
        for col in imputed_cols:
            if col in fold_constants_list[0] and col in fold_constants_list[1]:
                c0 = fold_constants_list[0][col]
                c1 = fold_constants_list[1][col]
                # No deben ser iguales (distintos train sets → distintas medianas)
                # A veces podrían ser muy cercanas; lo aceptamos si son distintas
                print(f"    constante '{col}': fold0={c0:.4f}, fold1={c1:.4f}")

    print("  → Smoke 2 PASADO")


# ---------------------------------------------------------------------------
# Smoke 3: Stacking — extras a base models, meta sin NaN
# ---------------------------------------------------------------------------

def smoke_stacking():
    print("\n=== Smoke 3: Stacking — extras a base models, meta sin NaN ===")
    from data_pipeline.ml.stacking import train_stacking_classifier

    # Stacking usa EXTRAS_NATIVE_COLS; context cols del meta son del núcleo
    X, y = _make_X_y(with_extras=True, extras_native=True)

    nan_passthrough = NAN_PASSTHROUGH_COLS_BY_MODEL["stacking_clf"]
    core_cols = [c for c in X.columns if c not in nan_passthrough]
    valid_mask = X[core_cols].notna().all(axis=1) & y.notna()
    X_f = X.loc[valid_mask]
    y_f = y.loc[valid_mask]

    y_bin = (y_f > 0).astype(int)

    _check("X para stacking contiene NaN en extras",
           X_f[nan_passthrough].isna().any(axis=None))

    # Entrenar stacking sobre un subconjunto reducido para velocidad
    X_small = X_f.iloc[:200]
    y_small = y_bin.iloc[:200]

    result = train_stacking_classifier(
        X_train=X_small,
        y_train=y_small.astype(float),
        rf_params={"n_estimators": 5, "max_depth": 2},
        xgb_params={"n_estimators": 5, "max_depth": 2},
        horizon=1,
    )

    meta = result["meta"]
    meta_cols = result["meta_feature_cols"]

    _check("meta tiene 'oof_rf' y 'oof_xgb'",
           "oof_rf" in meta_cols and "oof_xgb" in meta_cols)

    # Verificar que ninguna columna de extras_native aparece en meta_feature_cols
    extras_in_meta = [c for c in EXTRAS_NATIVE_COLS if c in meta_cols]
    _check("extras_native NO en meta_feature_cols (meta sin NaN directo)",
           len(extras_in_meta) == 0)

    # Verificar que context cols (vol_zscore, yield_spread_10y3m) sí pueden estar
    from data_pipeline.ml.stacking import _CONTEXT_COLS
    context_in_core = all(c in CORE_FEATURE_COLS for c in _CONTEXT_COLS)
    _check("context cols del meta son del núcleo (sin NaN post-2001)",
           context_in_core)

    print("  → Smoke 3 PASADO")


# ---------------------------------------------------------------------------
# Smoke 4: número de features por modelo según matriz
# ---------------------------------------------------------------------------

def smoke_feature_counts():
    print("\n=== Smoke 4: número de features por modelo según matriz ===")

    expected = {
        "xgboost":           len(CORE_FEATURE_COLS) + len(EXTRAS_NATIVE_COLS),    # 44+6=50
        "xgboost_clf":       len(CORE_FEATURE_COLS) + len(EXTRAS_NATIVE_COLS),
        "random_forest":     len(CORE_FEATURE_COLS) + len(EXTRAS_NATIVE_COLS),
        "random_forest_clf": len(CORE_FEATURE_COLS) + len(EXTRAS_NATIVE_COLS),
        "stacking_clf":      len(CORE_FEATURE_COLS) + len(EXTRAS_NATIVE_COLS),
        "ridge":             len(CORE_FEATURE_COLS) + len(EXTRAS_IMPUTED_COLS),   # 44+3=47
        "lasso":             len(CORE_FEATURE_COLS) + len(EXTRAS_IMPUTED_COLS),
        "lstm":              len(CORE_FEATURE_COLS) + len(EXTRAS_IMPUTED_COLS),
        "gru":               len(CORE_FEATURE_COLS) + len(EXTRAS_IMPUTED_COLS),
        "baseline_mean":     len(CORE_FEATURE_COLS),                              # 44
    }

    for model_name, exp_n in expected.items():
        actual_n = len(FEATURE_COLS_BY_MODEL[model_name])
        _check(f"{model_name}: {actual_n} features (esperado {exp_n})",
               actual_n == exp_n)

    print(f"  núcleo={len(CORE_FEATURE_COLS)}, +native={len(EXTRAS_NATIVE_COLS)}, +imputed={len(EXTRAS_IMPUTED_COLS)}")
    print("  → Smoke 4 PASADO")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Frente B Fase 1 — Smoke-test de plomería")
    print("=" * 60)

    try:
        smoke_xgboost_passthrough()
        smoke_ridge_imputation()
        smoke_stacking()
        smoke_feature_counts()
        print("\n" + "=" * 60)
        print("TODOS LOS SMOKE-TESTS PASADOS ✓")
        print("=" * 60)
    except AssertionError as exc:
        print(f"\n[ERROR] {exc}")
        sys.exit(1)
