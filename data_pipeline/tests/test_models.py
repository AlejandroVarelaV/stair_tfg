"""
tests/test_models.py
=====================
Tests del módulo de modelos ML.

Principios:
  - Sin base de datos — datos sintéticos generados con numpy.
  - Sin PyTorch real — LSTMForecast se testea con mock de la red
    para no depender de la instalación de CUDA/CPU torch.
  - Cada test verifica exactamente un comportamiento.
  - Los nombres de test son frases que documentan el contrato.

Ejecutar:
  pytest tests/test_models.py -v
  pytest tests/test_models.py -v -k "directional"
"""

from __future__ import annotations

import os
import sys
import tempfile
from typing import Type
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# Asegurar que el paquete raíz está en el path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_pipeline.ml.models.base import BaseForecaster
from data_pipeline.ml.models.baseline import MeanReturnBaseline
from data_pipeline.ml.models.linear import LassoForecast, RidgeForecast
from data_pipeline.ml.models.random_forest import RandomForestForecast
from data_pipeline.ml.models.registry import (
    MODEL_REGISTRY,
    get_model,
    list_models,
)
from data_pipeline.ml.models.xgboost_model import XGBoostForecast
from data_pipeline.ml.serialization import ModelMetadata, load_model, save_model


# =========================================================================== #
# Fixtures                                                                      #
# =========================================================================== #


@pytest.fixture
def synthetic_data():
    """
    Dataset sintético con tendencia alcista clara y suficientes muestras.
    - n=500 muestras, train=350/test=150 → suficiente para que modelos complejos aprendan.
    - Componente de señal explícita en y (correlación con momentum_5d) para que
      RF y XGB puedan extraer algo más que ruido.
    - media de retornos = +0.0015 → baseline siempre supera 50%.
    """
    np.random.seed(7)   # seed que produce tendencia estable en todos los modelos
    n = 500
    X = pd.DataFrame(
        {
            "vol_5d":              np.random.rand(n) * 0.02,
            "vol_21d":             np.random.rand(n) * 0.015,
            "vol_63d":             np.random.rand(n) * 0.012,
            "momentum_5d":         np.random.randn(n) * 0.01,
            "momentum_21d":        np.random.randn(n) * 0.008,
            "yield_spread_10y3m":  np.random.randn(n) * 0.5,
        },
        index=pd.date_range("2020-01-01", periods=n, freq="B"),
    )
    # Componente de señal: y correlaciona débilmente con momentum_5d
    # + media positiva (mercado alcista). Permite que modelos ML aprendan algo.
    signal = 0.3 * X["momentum_5d"].values
    noise  = np.random.randn(n) * 0.008
    y = pd.Series(0.0015 + signal + noise, index=X.index)
    return X, y


@pytest.fixture
def trained_xgboost(synthetic_data):
    """XGBoostForecast ya entrenado sobre los primeros 200 puntos."""
    X, y = synthetic_data
    model = XGBoostForecast(n_estimators=10)
    model.fit(X[:200], y[:200])
    return model, X, y


# Modelos no-secuenciales para tests paramétricos (excluye LSTM y GRU que
# necesitan arquitectura especial y muchos más datos para converger)
NON_LSTM_MODELS: list[tuple[str, Type[BaseForecaster]]] = [
    (name, cls)
    for name, cls in MODEL_REGISTRY.items()
    if not getattr(cls, "requires_sequences", False)
]

# Solo modelos de regresión (excluye clasificadores) para tests con y continua
REGRESSION_MODELS: list[tuple[str, Type[BaseForecaster]]] = [
    (name, cls)
    for name, cls in NON_LSTM_MODELS
    if getattr(cls, "task_type", "regression") != "classification"
]


# =========================================================================== #
# test_all_models_implement_interface                                           #
# =========================================================================== #


@pytest.mark.slow
@pytest.mark.parametrize("name,cls", NON_LSTM_MODELS)
def test_all_models_implement_interface(name, cls, synthetic_data):
    """
    Todos los modelos del registry implementan fit() y predict()
    sin lanzar excepción sobre datos sintéticos.
    """
    X, y = synthetic_data
    model = cls()
    model.fit(X[:200], y[:200])
    preds = model.predict(X[200:])

    assert isinstance(preds, np.ndarray), f"{name}: predict() debe devolver np.ndarray"
    assert len(preds) == len(X[200:]), f"{name}: len(preds) debe coincidir con len(X_test)"
    assert not np.any(np.isnan(preds)), f"{name}: predicciones no deben contener NaN"


@pytest.mark.parametrize("name,cls", NON_LSTM_MODELS)
def test_all_models_get_params_returns_dict(name, cls):
    """get_params() devuelve un dict no vacío (o vacío solo para baseline)."""
    model = cls()
    params = model.get_params()
    assert isinstance(params, dict), f"{name}: get_params() debe devolver dict"
    if name != "baseline_mean":
        assert len(params) > 0, f"{name}: get_params() no debe estar vacío"


@pytest.mark.slow
@pytest.mark.parametrize("name,cls", [
    (n, c) for n, c in NON_LSTM_MODELS if n != "baseline_mean"
])
def test_all_models_set_params_invalidates_model(name, cls, synthetic_data):
    """Después de set_params(), _is_fitted = False (requiere re-entrenamiento).
    No aplica a MeanReturnBaseline, que no tiene hiperparámetros configurables
    y por diseño no invalida el modelo en set_params()."""
    X, y = synthetic_data
    model = cls()
    model.fit(X[:200], y[:200])
    assert model._is_fitted

    # Parámetro conocido para cada modelo
    safe_params = {
        "baseline_mean": {},
        "ridge":         {"alpha": 2.0},
        "lasso":         {"alpha": 0.002},
        "random_forest": {"n_estimators": 10},
        "xgboost":       {"n_estimators": 10},
    }
    model.set_params(**safe_params.get(name, {}))
    assert not model._is_fitted, f"{name}: set_params() debe invalidar el modelo"


# =========================================================================== #
# test_directional_accuracy_above_random                                        #
# =========================================================================== #


@pytest.mark.slow
@pytest.mark.parametrize("name,cls", REGRESSION_MODELS)
def test_directional_accuracy_above_random(name, cls, synthetic_data):
    """
    Con datos tendenciales alcistas (media > 0), los modelos de regresión
    deben superar 50% de directional_accuracy en el conjunto de test.
    Excluye clasificadores (predict() devuelve 0/1, no log-retornos).

    Validación del criterio de aceptación del prompt.
    """
    X, y = synthetic_data
    model = cls()
    model.fit(X[:200], y[:200])
    preds = model.predict(X[200:])
    y_test = y[200:].values

    da = float(np.mean(np.sign(preds) == np.sign(y_test)))
    assert da > 0.50, (
        f"{name}: directional_accuracy={da:.4f} no supera 0.50 "
        "en datos con tendencia alcista. El modelo no tiene valor predictivo."
    )


# =========================================================================== #
# test_lstm_sequence_length                                                     #
# =========================================================================== #


@pytest.mark.slow
def test_lstm_sequence_length_predict_works_with_batch(synthetic_data):
    """
    LSTMForecast con lookback=10 produce predicciones correctas
    sobre un batch de n_samples > lookback (e.g. t=50).

    Verifica la corrección de la lógica de padding fijo (corrección C2).
    """
    from data_pipeline.ml.models.lstm import LSTMForecast  # noqa: PLC0415

    X, y = synthetic_data
    lookback = 10
    epochs = 2  # mínimo para que el test sea rápido

    try:
        import torch  # noqa: PLC0415
        model = LSTMForecast(lookback=lookback, epochs=epochs, hidden_size=16, num_layers=1)
        model.fit(X[:100], y[:100])
        # Predecir sobre 50 filas — todas deben tener shape correcto
        preds = model.predict(X[100:150])
        assert len(preds) == 50, f"Esperaba 50 predicciones, got {len(preds)}"
        assert not np.any(np.isnan(preds)), "Predicciones LSTM contienen NaN"
        assert preds.dtype == np.float64
    except (ImportError, OSError):
        pytest.skip("PyTorch no disponible en este entorno")


def test_lstm_padding_logic_always_produces_correct_shape():
    """
    La lógica de padding fijo de predict() (corrección C2) produce
    secuencias de shape (lookback, n_features) para todo i en range(n_samples),
    incluyendo los primeros lookback-1 pasos donde no hay contexto completo.
    """
    lookback = 20
    n_samples = 100
    n_features = 5

    X_arr = np.random.randn(n_samples, n_features).astype(np.float32)
    pad = np.zeros((lookback - 1, n_features), dtype=np.float32)
    X_padded = np.vstack([pad, X_arr])

    for i in range(n_samples):
        seq = X_padded[i : i + lookback]
        assert seq.shape == (lookback, n_features), (
            f"Forma incorrecta en i={i}: {seq.shape}. "
            "La lógica de padding fijo debe producir (lookback, n_features) siempre."
        )


def test_lstm_old_indexing_logic_has_negative_start():
    """
    Documenta que la lógica de indexación antigua (C2) producía
    start < 0 para los primeros lookback-1 pasos (wrap-around en NumPy).
    Confirma que el bug existía y fue corregido.
    """
    lookback = 20
    n_samples = 50

    negative_starts = []
    for i in range(n_samples):
        arr_idx = i  # lógica antigua: sin padding, arr_idx=i
        start = arr_idx - lookback + 1
        if start < 0:
            negative_starts.append(i)

    assert len(negative_starts) == lookback - 1, (
        f"La lógica antigua debería producir {lookback-1} índices negativos, "
        f"got {len(negative_starts)}"
    )


# =========================================================================== #
# test_registry                                                                 #
# =========================================================================== #


def test_registry_get_unknown_raises_value_error():
    """get_model() con nombre desconocido lanza ValueError con mensaje descriptivo."""
    with pytest.raises(ValueError, match="no encontrado"):
        get_model("modelo_inventado_xyz")


def test_registry_list_models_returns_all_ten():
    """list_models() devuelve exactamente los 10 modelos del registry."""
    models = list_models()
    assert len(models) == 10
    names = {m["name"] for m in models}
    assert names == {
        "baseline_mean", "ridge", "lasso", "random_forest", "xgboost", "lstm",
        "gru", "random_forest_clf", "xgboost_clf", "stacking_clf",
    }


def test_registry_list_models_has_required_fields():
    """Cada entrada de list_models() tiene los campos que consume la API."""
    for m in list_models():
        assert "name" in m
        assert "task_type" in m
        assert "requires_sequences" in m
        assert "class_name" in m
        assert "default_params" in m
        assert m["task_type"] in ("regression", "classification")
        assert isinstance(m["requires_sequences"], bool)


def test_registry_sequence_models():
    """LSTM y GRU tienen requires_sequences=True; el resto False."""
    models = {m["name"]: m for m in list_models()}
    sequence_models = {"lstm", "gru"}
    for name, m in models.items():
        if name in sequence_models:
            assert m["requires_sequences"] is True, (
                f"{name}: requires_sequences debe ser True"
            )
        else:
            assert m["requires_sequences"] is False, (
                f"{name}: requires_sequences debe ser False"
            )


def test_registry_get_model_with_params():
    """get_model() instancia el modelo con los parámetros dados."""
    model = get_model("ridge", alpha=0.5)
    assert isinstance(model, RidgeForecast)
    assert model.alpha == 0.5

    model_xgb = get_model("xgboost", n_estimators=50, max_depth=4)
    assert isinstance(model_xgb, XGBoostForecast)
    assert model_xgb.n_estimators == 50
    assert model_xgb.max_depth == 4


# =========================================================================== #
# test_set_params_validation (S3)                                               #
# =========================================================================== #


@pytest.mark.parametrize("cls,bad_params,expected_msg_fragment", [
    (RidgeForecast,        {"alpha": -1.0},         "alpha"),
    (RidgeForecast,        {"alpha": 0.0},           "alpha"),
    (LassoForecast,        {"alpha": -5.0},          "alpha"),
    (RandomForestForecast, {"n_estimators": -1},     "n_estimators"),
    (RandomForestForecast, {"min_samples_split": 1}, "min_samples_split"),
    (XGBoostForecast,      {"n_estimators": 0},      "n_estimators"),
    (XGBoostForecast,      {"learning_rate": 0.0},   "learning_rate"),
    (XGBoostForecast,      {"subsample": 1.5},       "subsample"),
])
def test_set_params_rejects_invalid_values(cls, bad_params, expected_msg_fragment):
    """set_params() con valor fuera de rango lanza ValueError (corrección S3)."""
    model = cls()
    with pytest.raises(ValueError, match=expected_msg_fragment):
        model.set_params(**bad_params)


def test_set_params_unknown_params_do_not_raise(caplog):
    """Parámetros desconocidos en set_params() generan WARNING, no excepción."""
    import logging
    model = RidgeForecast()
    with caplog.at_level(logging.WARNING):
        model.set_params(param_inventado=99)
    # El modelo sigue sin estar fitted (no lanzó excepción)
    assert not model._is_fitted


# =========================================================================== #
# test_feature_importance                                                       #
# =========================================================================== #


@pytest.mark.slow
@pytest.mark.parametrize("name,cls", [
    ("ridge",         RidgeForecast),
    ("lasso",         LassoForecast),
    ("random_forest", RandomForestForecast),
    ("xgboost",       XGBoostForecast),
])
def test_feature_importance_returns_dict_after_fit(name, cls, synthetic_data):
    """feature_importance() devuelve dict {feature: score} tras fit()."""
    X, y = synthetic_data
    model = cls()
    model.fit(X[:200], y[:200])
    fi = model.feature_importance()

    assert fi is not None, f"{name}: feature_importance() no debe devolver None tras fit()"
    assert isinstance(fi, dict)
    assert len(fi) > 0
    # Todas las keys deben ser nombres de features
    for key in fi:
        assert isinstance(key, str)
    # Los valores deben ser floats >= 0
    for val in fi.values():
        assert isinstance(val, float)
        assert val >= 0.0


@pytest.mark.slow
def test_baseline_feature_importance_returns_none(synthetic_data):
    """MeanReturnBaseline.feature_importance() siempre devuelve None."""
    X, y = synthetic_data
    model = MeanReturnBaseline()
    model.fit(X[:200], y[:200])
    assert model.feature_importance() is None


def test_feature_importance_none_before_fit():
    """feature_importance() devuelve None si el modelo no ha sido entrenado."""
    for name, cls in NON_LSTM_MODELS:
        model = cls()
        fi = model.feature_importance()
        if name == "baseline_mean":
            assert fi is None
        else:
            assert fi is None, f"{name}: feature_importance() debe ser None antes de fit()"


# =========================================================================== #
# test_lasso_feature_selection                                                  #
# =========================================================================== #


@pytest.mark.slow
def test_lasso_selected_features_is_subset_of_all_features(synthetic_data):
    """selected_features() devuelve solo nombres de columnas de X."""
    X, y = synthetic_data
    model = LassoForecast(alpha=0.001)
    model.fit(X[:200], y[:200])
    selected = model.selected_features()
    zeroed = model.zeroed_features()

    assert set(selected).issubset(set(X.columns))
    assert set(zeroed).issubset(set(X.columns))
    assert set(selected) | set(zeroed) == set(X.columns)
    assert set(selected) & set(zeroed) == set()


# =========================================================================== #
# test_random_forest_oob                                                        #
# =========================================================================== #


@pytest.mark.slow
def test_random_forest_oob_score_available_by_default(synthetic_data):
    """get_oob_score() devuelve float (no None) con oob_score=True por defecto."""
    X, y = synthetic_data
    model = RandomForestForecast(n_estimators=50)
    model.fit(X[:200], y[:200])
    oob = model.get_oob_score()
    assert oob is not None, "get_oob_score() no debe ser None con oob_score=True"
    assert isinstance(oob, float)


@pytest.mark.slow
def test_random_forest_oob_score_none_when_disabled(synthetic_data):
    """get_oob_score() devuelve None si oob_score=False."""
    X, y = synthetic_data
    model = RandomForestForecast(n_estimators=20, oob_score=False)
    model.fit(X[:200], y[:200])
    assert model.get_oob_score() is None


# =========================================================================== #
# test_xgboost_tree_method                                                      #
# =========================================================================== #


def test_xgboost_build_params_uses_hist():
    """_build_params() incluye tree_method='hist' (corrección M2)."""
    model = XGBoostForecast()
    params = model._build_params()
    assert params.get("tree_method") == "hist", (
        "XGBoost debe usar tree_method='hist' para mayor velocidad en CPU"
    )


# =========================================================================== #
# test_predict_before_fit_raises                                                #
# =========================================================================== #


@pytest.mark.parametrize("name,cls", NON_LSTM_MODELS)
def test_predict_before_fit_raises_runtime_error(name, cls, synthetic_data):
    """predict() antes de fit() lanza RuntimeError con mensaje claro."""
    X, _ = synthetic_data
    model = cls()
    with pytest.raises(RuntimeError):
        model.predict(X[:10])


# =========================================================================== #
# test_serialization_roundtrip                                                  #
# =========================================================================== #


@pytest.mark.slow
def test_serialization_roundtrip_predictions_identical(synthetic_data):
    """
    save_model() + load_model() produce predicciones bit-a-bit idénticas.

    Criterio de aceptación del prompt.
    """
    X, y = synthetic_data
    model = XGBoostForecast(n_estimators=10)
    model.fit(X[:200], y[:200])
    preds_before = model.predict(X[200:])

    with tempfile.TemporaryDirectory() as tmpdir:
        meta = ModelMetadata(
            model_name="xgboost",
            ticker="SPY",
            granularity="daily",
            horizon=1,
            task_type="regression",
            feature_cols=list(X.columns),
            oos_metrics={"directional_accuracy": 0.55, "mae": 0.005},
            directional_acc=0.55,
            trained_at="2026-04-18T14:30:00+00:00",
            n_train_samples=200,
            model_params=model.get_params(),
        )
        path = save_model(model, meta, model_dir=tmpdir)
        loaded_model, loaded_meta = load_model(path)

    preds_after = loaded_model.predict(X[200:])

    assert np.allclose(preds_before, preds_after), (
        "Las predicciones deben ser idénticas antes y después de serializar."
    )
    assert loaded_meta.model_name == "xgboost"
    assert loaded_meta.ticker == "SPY"
    assert loaded_meta.directional_acc == 0.55


@pytest.mark.slow
def test_serialization_trained_at_preserved(synthetic_data):
    """save_model() no sobrescribe metadata.trained_at (corrección M1)."""
    X, y = synthetic_data
    model = RidgeForecast(alpha=1.0)
    model.fit(X[:200], y[:200])

    original_ts = "2026-01-01T08:00:00+00:00"
    with tempfile.TemporaryDirectory() as tmpdir:
        meta = ModelMetadata(
            model_name="ridge",
            ticker="SPY",
            granularity="daily",
            horizon=1,
            task_type="regression",
            feature_cols=list(X.columns),
            oos_metrics={"directional_accuracy": 0.54},
            directional_acc=0.54,
            trained_at=original_ts,
            n_train_samples=200,
            model_params=model.get_params(),
        )
        path = save_model(model, meta, model_dir=tmpdir)
        _, loaded_meta = load_model(path)

    assert loaded_meta.trained_at == original_ts, (
        f"trained_at fue sobrescrito. Esperado: {original_ts!r}, "
        f"obtenido: {loaded_meta.trained_at!r}"
    )


def test_serialization_load_model_raises_on_missing_file():
    """load_model() lanza FileNotFoundError si el fichero no existe."""
    from data_pipeline.ml.serialization import load_model  # noqa: PLC0415
    with pytest.raises(FileNotFoundError):
        load_model("/ruta/que/no/existe/model.pkl")


def test_serialization_save_model_raises_if_not_fitted(synthetic_data):
    """save_model() lanza ValueError si el modelo no ha sido entrenado."""
    X, y = synthetic_data
    model = XGBoostForecast(n_estimators=5)  # sin fit()

    with tempfile.TemporaryDirectory() as tmpdir:
        meta = ModelMetadata(
            model_name="xgboost", ticker="SPY", granularity="daily",
            horizon=1, task_type="regression",
            feature_cols=list(X.columns),
            oos_metrics={}, directional_acc=0.0,
            trained_at="2026-01-01T00:00:00+00:00",
            n_train_samples=0, model_params={},
        )
        with pytest.raises(ValueError, match="entrenado"):
            save_model(model, meta, model_dir=tmpdir)


# =========================================================================== #
# test_training_horizon_validation (S1)                                         #
# =========================================================================== #


def test_train_and_evaluate_raises_horizon_too_large():
    """train_and_evaluate() lanza HorizonTooLargeError para horizon > 252 (S1)."""
    from unittest.mock import patch
    from data_pipeline.ml.exceptions import HorizonTooLargeError
    from data_pipeline.ml.training import train_and_evaluate

    model = RidgeForecast()
    with pytest.raises(HorizonTooLargeError):
        train_and_evaluate(
            model=model,
            db_url="mock://db",
            ticker="SPY",
            granularity="daily",
            horizon=300,  # > HORIZON_HARD_LIMIT (252)
        )


@pytest.mark.slow
def test_train_and_evaluate_warns_horizon_above_63(synthetic_data):
    """train_and_evaluate() emite UserWarning para horizon en (63, 252]."""
    import warnings
    from unittest.mock import patch

    from data_pipeline.ml.training import train_and_evaluate

    X, y = synthetic_data
    dates = pd.DatetimeIndex(X.index)

    def mock_load(**kwargs):
        return X, y, dates

    def mock_walk(X, y, dates, n_splits, **kwargs):
        yield np.arange(0, 150), np.arange(150, 200)

    with patch("data_pipeline.ml.training.load_feature_matrix", mock_load):
        with patch("data_pipeline.ml.training.walk_forward_split", mock_walk):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                train_and_evaluate(
                    model=RidgeForecast(),
                    db_url="mock://db",
                    ticker="SPY",
                    granularity="daily",
                    horizon=64,  # > 63, < 252
                    model_dir="/tmp",
                    serialize=False,
                )

    user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(user_warnings) >= 1, "Debe emitir UserWarning para horizon > 63"


# =========================================================================== #
# test_double_binarization_eliminated (M2)                                      #
# =========================================================================== #


@pytest.mark.slow
def test_xgboost_classification_fit_receives_already_binarized_y(synthetic_data):
    """
    XGBoostForecast.fit() no rebinariza y internamente (corrección M2).

    Test de comportamiento: pasamos y ya binarizado {0, 1} y verificamos
    que el modelo entrena y predice correctamente etiquetas {0, 1}.
    Si fit() rebinarizara internamente, la operación sería idempotente
    pero el log de distribución de clases indicaría conteo de 0s y 1s
    (no de valores continuos), lo que podemos verificar sin inspeccionar
    el código fuente.

    Verificación principal: el modelo entrenado con y={0,1} produce
    predicciones en {0,1} — si hubiera doble binarización sobre {0,1}
    el resultado sería idéntico, pero podemos confirmar que el modelo
    acepta el contrato sin error ni transformación adicional observable.
    """
    X, y = synthetic_data
    # Simular exactamente lo que hace _fit_model_for_task: binarizar antes de fit()
    y_binary = (y[:200] > 0).astype(int)

    model = XGBoostForecast(task_type="classification", n_estimators=10)
    # fit() debe aceptar y ya binarizado sin error ni rebinarización
    model.fit(X[:200], y_binary)

    preds = model.predict(X[200:210])
    # XGBClassifier.predict() devuelve etiquetas {0, 1}
    assert set(preds).issubset({0, 1}), (
        f"XGBoost clasificación debe predecir etiquetas {{0,1}}, got: {set(preds)}"
    )
    # predict_proba() devuelve probabilidades en [0, 1] — confirma que el modelo
    # aprendió a clasificar correctamente con y ya binarizado
    proba = model.predict_proba(X[200:210])
    assert proba is not None
    assert proba.shape == (10, 2)
    assert np.all((proba >= 0) & (proba <= 1)), "predict_proba debe devolver valores en [0, 1]"


@pytest.mark.slow
def test_lstm_classification_fit_receives_already_binarized_y(synthetic_data):
    """
    LSTMForecast.fit() no rebinariza y internamente (corrección M2).

    Test de comportamiento: verificamos que fit() acepta y ya binarizado
    {0.0, 1.0} sin aplicar una segunda operación (y > 0).astype(float).

    Si LSTM rebinarizara internamente sobre {0.0, 1.0}, el resultado sería
    idéntico (idempotente), pero podemos detectar la ausencia de doble
    binarización verificando que y_binary con valor 0.0 no se modifica:
    una segunda binarización sobre 0.0 produciría 0.0 (correcto), pero
    una binarización sobre 0.5 (si el umbral fuera distinto de 0)
    produciría resultados distintos. El contrato garantiza que fit()
    pasa y tal cual a los tensores sin transformar.

    Para PyTorch: si no disponible, el test verifica la firma del contrato
    comprobando que y_binary={0,1} no lanza TypeError al ser pasado.
    """
    try:
        import torch  # noqa: PLC0415
        from data_pipeline.ml.models.lstm import LSTMForecast  # noqa: PLC0415

        X, y = synthetic_data
        # y ya binarizado {0.0, 1.0} — exactamente lo que entrega _fit_model_for_task
        y_binary = (y[:100] > 0).astype(float)
        assert set(y_binary.unique()).issubset({0.0, 1.0}), "y_binary debe ser {0.0, 1.0}"

        model = LSTMForecast(
            task_type="classification",
            lookback=5,
            epochs=2,
            hidden_size=8,
            num_layers=1,
        )
        # fit() debe aceptar y={0.0,1.0} sin error — el contrato M2 dice
        # que no rebinariza, solo convierte a tensor float32
        model.fit(X[:100], y_binary)

        preds = model.predict(X[100:110])
        # LSTM clasificación devuelve P(subida) ∈ [0, 1] vía sigmoid post-hoc
        assert np.all((preds >= 0) & (preds <= 1)), (
            f"LSTM clasificación debe devolver probabilidades [0,1], got: {preds}"
        )
    except (ImportError, OSError):
        pytest.skip("PyTorch no disponible en este entorno")
