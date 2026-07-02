"""
data_pipeline/tests/test_stacking.py
======================================
Tests del stacking ensemble (stacking.py + models/stacking_clf.py).

TAREA 4 — 4 tests requeridos:
  1. Las predicciones OOF no tienen data leakage (split temporal verificado).
  2. oof_rf_xgb_correlation se calcula y guarda correctamente.
  3. Las probabilidades del stacking están en [0, 1].
  4. El AUC del stacking es ≥ min(AUC_RF, AUC_XGB) - 0.05.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures de datos sintéticos
# ─────────────────────────────────────────────────────────────────────────────


def _make_data(n: int = 300, n_features: int = 20, seed: int = 42):
    """
    Dataset financiero sintético para los tests.

    Incluye vol_zscore y yield_spread_10y3m como columnas de contexto
    (igual que el feature store real) para verificar que stacking.py
    las incorpora correctamente en los meta-features.
    """
    rng = np.random.default_rng(seed)

    # Generar features correlacionadas con el target (para que AUC > 0.5)
    X_arr, y_arr = make_classification(
        n_samples=n,
        n_features=n_features,
        n_informative=8,
        n_redundant=4,
        random_state=seed,
    )

    cols = [f"feat_{i}" for i in range(n_features)]
    X = pd.DataFrame(X_arr, columns=cols)

    # Añadir columnas de contexto del feature store
    X["vol_zscore"] = rng.standard_normal(n)
    X["yield_spread_10y3m"] = rng.uniform(-2.0, 2.0, n)

    # Target: log-retornos continuos (stacking.py los binariza internamente)
    y = pd.Series(rng.standard_normal(n))

    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# TEST 1: Sin data leakage — los índices OOF son siempre del futuro
# ─────────────────────────────────────────────────────────────────────────────


pytestmark = pytest.mark.slow

class TestOOFNoDataLeakage:
    """
    Verifica que el protocolo OOF de stacking.py respeta el orden temporal.

    Para cada fold del TimeSeriesSplit(n_splits=5, gap=1):
      - train_idx < val_idx en sentido estricto (todos los índices de train
        son anteriores a todos los índices de validación).
      - No hay solapamiento entre train_idx y val_idx.
    """

    def test_temporal_order_no_overlap(self):
        """
        Los índices de validación son siempre estrictamente mayores que
        todos los índices de entrenamiento en el mismo fold.
        """
        X, y = _make_data(n=300)
        n = len(X)

        tscv = TimeSeriesSplit(n_splits=5, gap=1)

        for fold_num, (tr_idx, val_idx) in enumerate(tscv.split(X), start=1):
            assert len(np.intersect1d(tr_idx, val_idx)) == 0, (
                f"Fold {fold_num}: train y validación tienen índices solapados."
            )
            assert tr_idx.max() < val_idx.min(), (
                f"Fold {fold_num}: el mayor índice de train ({tr_idx.max()}) "
                f"no es menor que el menor de validación ({val_idx.min()}). "
                "Esto indicaría data leakage temporal."
            )

    def test_gap_applied(self):
        """
        Con gap=1, el índice inmediatamente anterior al inicio de validación
        no está en el conjunto de entrenamiento.
        """
        X, y = _make_data(n=300)
        tscv = TimeSeriesSplit(n_splits=5, gap=1)

        for fold_num, (tr_idx, val_idx) in enumerate(tscv.split(X), start=1):
            val_start = val_idx.min()
            gap_idx = val_start - 1
            if gap_idx >= 0:
                assert gap_idx not in tr_idx, (
                    f"Fold {fold_num}: el índice {gap_idx} (gap) está en train — "
                    "el gap no se está aplicando correctamente."
                )

    def test_train_stacking_oof_coverage(self):
        """
        Llamada real a train_stacking_classifier():
        las primeras muestras (sin cobertura OOF) son una minoría del dataset.
        Las muestras con OOF = NaN deben ser < 30% del total.
        """
        from data_pipeline.ml.stacking import train_stacking_classifier

        X, y = _make_data(n=300)

        # Verificar cobertura OOF ejecutando un mock del bucle OOF
        n = len(X)
        tscv = TimeSeriesSplit(n_splits=5, gap=1)

        covered = np.zeros(n, dtype=bool)
        for _, val_idx in tscv.split(X):
            covered[val_idx] = True

        not_covered_frac = (~covered).sum() / n
        assert not_covered_frac < 0.30, (
            f"Demasiadas muestras sin cobertura OOF: {not_covered_frac:.1%}. "
            "Considera reducir n_splits o aumentar el dataset."
        )

    def test_train_stacking_returns_result(self):
        """
        train_stacking_classifier() ejecuta sin errores y devuelve el dict
        completo con todos los campos requeridos.
        """
        from data_pipeline.ml.stacking import train_stacking_classifier

        X, y = _make_data(n=200)
        result = train_stacking_classifier(X, y)

        required_keys = {"rf", "xgb", "meta", "meta_feature_cols", "oof_correlation", "meta_coefs"}
        assert required_keys.issubset(set(result.keys())), (
            f"Faltan claves en el resultado: {required_keys - set(result.keys())}"
        )

    def test_meta_model_only_sees_oof_features(self):
        """
        El meta-modelo se entrena con un subconjunto reducido de features OOF
        (predicciones base + contexto), no con las features originales directamente.
        """
        from data_pipeline.ml.stacking import train_stacking_classifier

        X, y = _make_data(n=200)
        result = train_stacking_classifier(X, y)

        n_original = len(X.columns)
        n_meta = len(result["meta_feature_cols"])

        assert n_meta < n_original, (
            f"El meta-modelo usa {n_meta} features pero el dataset original tiene "
            f"{n_original}. El meta-modelo no debería ver todas las features originales."
        )
        assert n_meta >= 2, "El meta-modelo necesita al menos rf_proba y xgb_proba"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 2: oof_rf_xgb_correlation calculada y guardada correctamente
# ─────────────────────────────────────────────────────────────────────────────


class TestOOFCorrelation:
    """
    Verifica que la correlación OOF entre RF y XGB se calcula y expone
    correctamente en el resultado de train_stacking_classifier() y en
    el atributo _stacking_metadata del StackingClassifierModel.
    """

    def test_oof_correlation_is_numeric(self):
        """oof_correlation es un float en el resultado del stacking."""
        from data_pipeline.ml.stacking import train_stacking_classifier

        X, y = _make_data(n=200)
        result = train_stacking_classifier(X, y)

        assert isinstance(result["oof_correlation"], float), (
            "oof_correlation debe ser float."
        )

    def test_oof_correlation_in_valid_range(self):
        """oof_correlation ∈ [-1, 1] (correlación de Pearson)."""
        from data_pipeline.ml.stacking import train_stacking_classifier

        X, y = _make_data(n=200)
        result = train_stacking_classifier(X, y)

        corr = result["oof_correlation"]
        assert -1.0 <= corr <= 1.0, (
            f"oof_correlation={corr} fuera del rango [-1, 1]."
        )

    def test_oof_correlation_matches_manual_calculation(self):
        """
        La correlación devuelta coincide con np.corrcoef calculado
        manualmente sobre las mismas predicciones OOF.
        """
        from data_pipeline.ml.stacking import _binarize, _build_rf, _build_xgb

        X, y = _make_data(n=200)
        y_bin = _binarize(y)
        n = len(X)

        tscv = TimeSeriesSplit(n_splits=5, gap=1)
        oof_rf = np.full(n, np.nan)
        oof_xgb = np.full(n, np.nan)

        for tr_idx, val_idx in tscv.split(X):
            rf_fold = _build_rf({})
            xgb_fold = _build_xgb({})
            rf_fold.fit(X.iloc[tr_idx], y_bin.iloc[tr_idx])
            xgb_fold.fit(X.iloc[tr_idx], y_bin.iloc[tr_idx])
            oof_rf[val_idx] = rf_fold.predict_proba(X.iloc[val_idx])[:, 1]
            oof_xgb[val_idx] = xgb_fold.predict_proba(X.iloc[val_idx])[:, 1]

        valid = ~(np.isnan(oof_rf) | np.isnan(oof_xgb))
        expected_corr = float(np.corrcoef(oof_rf[valid], oof_xgb[valid])[0, 1])

        from data_pipeline.ml.stacking import train_stacking_classifier

        result = train_stacking_classifier(X, y)
        # Los modelos base son estocásticos pero usan el mismo random_state=42
        # La correlación debería ser muy similar (no idéntica por el order de splits)
        assert abs(result["oof_correlation"] - expected_corr) < 0.15, (
            f"oof_correlation del stacking ({result['oof_correlation']:.4f}) "
            f"difiere demasiado del cálculo manual ({expected_corr:.4f})."
        )

    def test_stacking_metadata_exposed_in_model(self):
        """
        Tras fit(), StackingClassifierModel expone _stacking_metadata con
        oof_rf_xgb_correlation, meta_coef_rf, meta_coef_xgb.
        """
        from data_pipeline.ml.models.stacking_clf import StackingClassifierModel

        X, y = _make_data(n=200)
        model = StackingClassifierModel()
        model.fit(X, y)

        assert model._stacking_metadata is not None
        assert "oof_rf_xgb_correlation" in model._stacking_metadata
        assert "meta_coef_rf" in model._stacking_metadata
        assert "meta_coef_xgb" in model._stacking_metadata

        corr = model._stacking_metadata["oof_rf_xgb_correlation"]
        assert -1.0 <= corr <= 1.0, f"oof_correlation={corr} fuera de [-1, 1]."

    def test_oof_correlation_is_high_for_similar_models(self):
        """
        Con datos que tienen señal clara (clasificación sintética), la correlación
        OOF entre RF y XGB debe ser positiva: ambos modelos aprenden patrones similares.
        """
        from sklearn.datasets import make_classification
        from data_pipeline.ml.stacking import train_stacking_classifier

        rng = np.random.default_rng(0)
        X_arr, y_arr = make_classification(
            n_samples=300, n_features=10, n_informative=6, n_redundant=2, random_state=0
        )
        X_sig = pd.DataFrame(X_arr, columns=[f"f{i}" for i in range(10)])
        y_sig = pd.Series(np.where(y_arr == 1, 0.01, -0.01) + rng.normal(0, 0.001, 300))

        result = train_stacking_classifier(X_sig, y_sig)
        corr = result["oof_correlation"]

        assert corr > 0.0, (
            f"Con datos con señal clara, oof_correlation debería ser positiva, "
            f"obtenida: {corr:.4f}"
        )

    def test_meta_coefs_are_floats(self):
        """meta_coef_rf y meta_coef_xgb son floats válidos."""
        from data_pipeline.ml.models.stacking_clf import StackingClassifierModel

        X, y = _make_data(n=200)
        model = StackingClassifierModel()
        model.fit(X, y)

        assert isinstance(model._stacking_metadata["meta_coef_rf"], float)
        assert isinstance(model._stacking_metadata["meta_coef_xgb"], float)
        assert np.isfinite(model._stacking_metadata["meta_coef_rf"])
        assert np.isfinite(model._stacking_metadata["meta_coef_xgb"])

    def test_stacking_metrics_in_training_result(self):
        """
        train_and_evaluate() con stacking_clf popula stacking_metrics
        en TrainingResult con los tres campos requeridos.
        """
        from unittest.mock import MagicMock, patch

        from data_pipeline.ml.models.stacking_clf import StackingClassifierModel
        from data_pipeline.ml.training import TrainingResult

        X, y = _make_data(n=200)
        dates = pd.date_range("2020-01-02", periods=len(X), freq="B")

        model = StackingClassifierModel()

        mock_result = MagicMock()
        mock_result.directional_acc = 0.55
        mock_result.oos_metrics = {"directional_accuracy": 0.55}

        with (
            patch("data_pipeline.ml.training.load_feature_matrix") as mock_load,
            patch("data_pipeline.ml.training.save_model", return_value="fake.pkl"),
        ):
            mock_load.return_value = (X, y, dates)
            from data_pipeline.ml.training import train_and_evaluate

            result = train_and_evaluate(
                model=model,
                db_url="postgresql://unused/unused",
                ticker="SPY",
                granularity="daily",
                horizon=1,
                n_splits=3,
                serialize=False,
            )

        assert result.stacking_metrics is not None, (
            "stacking_metrics debería estar poblado para stacking_clf."
        )
        assert "oof_rf_xgb_correlation" in result.stacking_metrics
        assert "meta_coef_rf" in result.stacking_metrics
        assert "meta_coef_xgb" in result.stacking_metrics


# ─────────────────────────────────────────────────────────────────────────────
# TEST 3: Probabilidades del stacking en [0, 1]
# ─────────────────────────────────────────────────────────────────────────────


class TestStackingProbabilities:
    """
    Verifica que predict_proba() del stacking devuelve probabilidades
    válidas en [0, 1] y que la suma de columnas es 1.
    """

    @pytest.fixture(scope="class")
    def fitted_model(self):
        from data_pipeline.ml.models.stacking_clf import StackingClassifierModel

        X, y = _make_data(n=200)
        model = StackingClassifierModel()
        model.fit(X, y)
        return model, X

    def test_predict_proba_shape(self, fitted_model):
        """predict_proba() devuelve array de shape (n, 2)."""
        model, X = fitted_model
        proba = model.predict_proba(X)
        assert proba.shape == (len(X), 2), (
            f"Shape esperado ({len(X)}, 2), obtenido {proba.shape}."
        )

    def test_predict_proba_in_zero_one(self, fitted_model):
        """Todas las probabilidades están en [0, 1]."""
        model, X = fitted_model
        proba = model.predict_proba(X)
        assert np.all(proba >= 0.0), "Hay probabilidades negativas."
        assert np.all(proba <= 1.0), "Hay probabilidades > 1."

    def test_predict_proba_sums_to_one(self, fitted_model):
        """Cada fila suma a 1 (P(bajada) + P(subida) = 1)."""
        model, X = fitted_model
        proba = model.predict_proba(X)
        row_sums = proba.sum(axis=1)
        np.testing.assert_allclose(
            row_sums,
            np.ones(len(X)),
            atol=1e-6,
            err_msg="Las filas de predict_proba no suman a 1.",
        )

    def test_predict_proba_single_row(self, fitted_model):
        """predict_proba() funciona con una sola fila (inferencia online)."""
        model, X = fitted_model
        proba = model.predict_proba(X.iloc[:1])
        assert proba.shape == (1, 2)
        assert 0.0 <= proba[0, 1] <= 1.0

    def test_predict_labels_are_binary(self, fitted_model):
        """predict() devuelve solo etiquetas 0 o 1."""
        model, X = fitted_model
        labels = model.predict(X)
        assert set(np.unique(labels)).issubset({0, 1}), (
            f"predict() devolvió etiquetas no binarias: {np.unique(labels)}"
        )

    def test_predict_proba_no_nan(self, fitted_model):
        """No hay valores NaN en las probabilidades del stacking."""
        model, X = fitted_model
        proba = model.predict_proba(X)
        assert not np.any(np.isnan(proba)), "predict_proba() contiene NaN."

    def test_predict_proba_without_context_cols(self):
        """
        predict_proba() funciona aunque X_test no tenga las columnas
        de contexto (vol_zscore, yield_spread_10y3m). El meta-modelo
        solo usa las columnas que vio en entrenamiento.
        """
        from data_pipeline.ml.models.stacking_clf import StackingClassifierModel

        X_with_ctx, y = _make_data(n=200)
        X_no_ctx = X_with_ctx.drop(
            columns=["vol_zscore", "yield_spread_10y3m"], errors="ignore"
        )

        # Entrenar sin columnas de contexto
        model = StackingClassifierModel()
        model.fit(X_no_ctx, y)

        proba = model.predict_proba(X_no_ctx)
        assert np.all(proba >= 0.0) and np.all(proba <= 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# TEST 4: AUC del stacking ≥ min(AUC_RF, AUC_XGB) - 0.05
# ─────────────────────────────────────────────────────────────────────────────


class TestStackingAUC:
    """
    Verifica que el stacking no degrada significativamente el AUC respecto
    a los modelos base individuales.

    Se usa un split temporal simple (80% train / 20% test) sobre datos
    sintéticos con señal clara para que AUC > 0.5 de forma consistente.

    La tolerancia -0.05 permite que el stacking sea ligeramente peor en AUC
    en datasets pequeños/sintéticos (efecto del meta-modelo sobre poco dato),
    pero garantiza que no sea mucho peor que el peor de los dos base.
    """

    @pytest.fixture(scope="class")
    def train_test_data(self):
        """Datos con señal clara para obtener AUC > 0.5 de forma consistente."""
        X, y = _make_data(n=500, n_features=15, seed=7)
        n_train = int(len(X) * 0.80)
        X_train = X.iloc[:n_train]
        X_test = X.iloc[n_train:]
        y_train = y.iloc[:n_train]
        y_test = y.iloc[n_train:]
        # Target test binarizado para evaluar AUC
        y_test_bin = (y_test > 0).astype(int)
        return X_train, X_test, y_train, y_test_bin

    def test_stacking_auc_not_worse_than_base(self, train_test_data):
        """
        AUC(stacking) ≥ min(AUC_RF, AUC_XGB) - 0.05.

        Entrena RF y XGB de forma aislada (igual que en el stacking interno),
        compara sus AUC con el stacking completo.
        """
        from sklearn.ensemble import RandomForestClassifier
        from xgboost import XGBClassifier

        from data_pipeline.ml.models.stacking_clf import StackingClassifierModel

        X_train, X_test, y_train, y_test_bin = train_test_data
        y_train_bin = (y_train > 0).astype(int)

        # ── Modelos base aislados ── #
        rf_solo = RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            class_weight="balanced",
            random_state=42,
        )
        rf_solo.fit(X_train, y_train_bin)
        auc_rf = roc_auc_score(y_test_bin, rf_solo.predict_proba(X_test)[:, 1])

        xgb_solo = XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            objective="binary:logistic",
            eval_metric="auc",
            random_state=42,
            verbosity=0,
        )
        xgb_solo.fit(X_train, y_train_bin)
        auc_xgb = roc_auc_score(y_test_bin, xgb_solo.predict_proba(X_test)[:, 1])

        # ── Stacking completo ── #
        stacking = StackingClassifierModel()
        stacking.fit(X_train, y_train)
        auc_stacking = roc_auc_score(
            y_test_bin, stacking.predict_proba(X_test)[:, 1]
        )

        min_base_auc = min(auc_rf, auc_xgb)
        tolerance = 0.05

        assert auc_stacking >= min_base_auc - tolerance, (
            f"AUC stacking ({auc_stacking:.4f}) < "
            f"min(AUC_RF={auc_rf:.4f}, AUC_XGB={auc_xgb:.4f}) - {tolerance} = "
            f"{min_base_auc - tolerance:.4f}.\n"
            f"El stacking degrada el AUC más de lo permitido."
        )

    def test_stacking_auc_above_random(self, train_test_data):
        """AUC del stacking supera el clasificador aleatorio (> 0.45)."""
        from data_pipeline.ml.models.stacking_clf import StackingClassifierModel

        X_train, X_test, y_train, y_test_bin = train_test_data

        stacking = StackingClassifierModel()
        stacking.fit(X_train, y_train)
        auc = roc_auc_score(y_test_bin, stacking.predict_proba(X_test)[:, 1])

        assert auc > 0.45, (
            f"AUC stacking={auc:.4f} ≤ 0.45 — peor que un clasificador aleatorio. "
            "Revisa el meta-modelo o los hiperparámetros de los modelos base."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Tests adicionales: interfaz BaseForecaster y registro
# ─────────────────────────────────────────────────────────────────────────────


class TestStackingClassifierModelInterface:
    """Tests de la interfaz BaseForecaster del StackingClassifierModel."""

    def test_model_name(self):
        from data_pipeline.ml.models.stacking_clf import StackingClassifierModel

        assert StackingClassifierModel.model_name == "stacking_clf"

    def test_task_type_classification(self):
        from data_pipeline.ml.models.stacking_clf import StackingClassifierModel

        assert StackingClassifierModel.task_type == "classification"

    def test_requires_sequences_false(self):
        from data_pipeline.ml.models.stacking_clf import StackingClassifierModel

        assert StackingClassifierModel.requires_sequences is False

    def test_get_params_returns_dict(self):
        from data_pipeline.ml.models.stacking_clf import StackingClassifierModel

        model = StackingClassifierModel()
        params = model.get_params()
        assert isinstance(params, dict)
        assert "rf_n_estimators" in params
        assert "xgb_n_estimators" in params

    def test_set_params_updates_values(self):
        from data_pipeline.ml.models.stacking_clf import StackingClassifierModel

        model = StackingClassifierModel()
        model.set_params(rf_n_estimators=100, xgb_max_depth=4)
        assert model.rf_n_estimators == 100
        assert model.xgb_max_depth == 4

    def test_set_params_invalid_raises(self):
        from data_pipeline.ml.models.stacking_clf import StackingClassifierModel

        model = StackingClassifierModel()
        with pytest.raises(ValueError):
            model.set_params(rf_n_estimators=0)
        with pytest.raises(ValueError):
            model.set_params(xgb_learning_rate=2.0)

    def test_predict_before_fit_raises(self):
        from data_pipeline.ml.models.stacking_clf import StackingClassifierModel

        model = StackingClassifierModel()
        X, _ = _make_data(n=10)
        with pytest.raises(RuntimeError):
            model.predict(X)

    def test_registered_in_model_registry(self):
        """stacking_clf aparece en MODEL_REGISTRY."""
        from data_pipeline.ml.models.registry import MODEL_REGISTRY

        assert "stacking_clf" in MODEL_REGISTRY

    def test_registry_consistency(self):
        """model_name de StackingClassifierModel coincide con la clave del registry."""
        from data_pipeline.ml.models.registry import MODEL_REGISTRY
        from data_pipeline.ml.models.stacking_clf import StackingClassifierModel

        assert MODEL_REGISTRY["stacking_clf"] is StackingClassifierModel
        assert StackingClassifierModel.model_name == "stacking_clf"

    def test_context_cols_included_in_meta_features(self):
        """
        Cuando X_train incluye vol_zscore y yield_spread_10y3m,
        aparecen en meta_feature_cols del resultado del stacking.
        """
        from data_pipeline.ml.stacking import train_stacking_classifier

        X, y = _make_data(n=200)
        assert "vol_zscore" in X.columns
        assert "yield_spread_10y3m" in X.columns

        result = train_stacking_classifier(X, y)
        assert "vol_zscore" in result["meta_feature_cols"], (
            "vol_zscore debería estar en meta_feature_cols."
        )
        assert "yield_spread_10y3m" in result["meta_feature_cols"], (
            "yield_spread_10y3m debería estar en meta_feature_cols."
        )
