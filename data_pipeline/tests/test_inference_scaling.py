"""
data_pipeline/tests/test_inference_scaling.py

Escalado en inferencia de ridge/lasso (metadata.scaler_state).

Ridge/Lasso se entrenan sobre X escalada, pero el objeto serializado no lleva
el scaler: toda ruta de servicio que llame a model.predict() debe aplicar
apply_scaler_state() exactamente una vez. Estos tests cubren las tres rutas
que antes predecían con X sin escalar (backtest, /history, /{ticker}) y la
regresión de que los modelos sin scaler_state reciben X intacta.
"""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch

from data_pipeline.ml.ml_contract import apply_scaler_state
from data_pipeline.ml.serialization import ModelMetadata

N = 40
VALUE_COLS = ["f1", "f2"]
FEATURE_COLS = VALUE_COLS + ["f2_available"]
DATES = pd.DatetimeIndex(pd.bdate_range("2024-01-02", periods=N))
MEAN = [10.0, -3.0]
SCALE = [2.0, 0.5]
SCALER_STATE = {"mean_": MEAN, "scale_": SCALE, "feature_names": VALUE_COLS}


def _raw_X() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "f1": rng.normal(10.0, 2.0, N),
            "f2": rng.normal(-3.0, 0.5, N),
            "f2_available": np.tile([1.0, 0.0], N // 2),
        },
        index=range(N),
    )


def _raw_y() -> pd.Series:
    return pd.Series(np.random.default_rng(8).normal(0.0, 0.01, N), index=range(N))


def _expected_scaled(X: pd.DataFrame) -> pd.DataFrame:
    out = X.copy()
    out[VALUE_COLS] = (X[VALUE_COLS] - MEAN) / SCALE
    return out


def _metadata(model_name: str, task_type: str, scaler_state) -> ModelMetadata:
    return ModelMetadata(
        model_name=model_name,
        ticker="SPY",
        granularity="daily",
        horizon=1,
        task_type=task_type,
        feature_cols=FEATURE_COLS,
        oos_metrics={"roc_auc": 0.5},
        directional_acc=0.5,
        trained_at="2024-01-01T00:00:00",
        n_train_samples=N,
        model_params={},
        scaler_state=scaler_state,
    )


class _RecordingModel:
    """Guarda cada X que recibe predict/predict_proba."""

    def __init__(self):
        self.seen = []

    def predict(self, X):
        self.seen.append(X.copy())
        return np.zeros(len(X))

    def predict_proba(self, X):
        self.seen.append(X.copy())
        return np.tile([0.4, 0.6], (len(X), 1))


def _fake_reconstruct(**kwargs):
    return _raw_X(), _raw_y(), DATES


# Casos: (model_name, scaler_state, X esperado por predict)
SCALED_CASE = ("ridge", SCALER_STATE, _expected_scaled(_raw_X()))
UNSCALED_CASES = [
    ("xgboost", None, _raw_X()),
    ("random_forest", None, _raw_X()),
]
ALL_CASES = [SCALED_CASE] + UNSCALED_CASES
CASE_IDS = [c[0] for c in ALL_CASES]


@pytest.fixture(scope="module")
def client():
    from api.main import app
    return TestClient(app)


# --------------------------------------------------------------------------- #
# apply_scaler_state                                                           #
# --------------------------------------------------------------------------- #


def test_apply_scaler_state_scales_values_and_keeps_flags():
    X = _raw_X()
    out = apply_scaler_state(X, SCALER_STATE)
    pd.testing.assert_frame_equal(out, _expected_scaled(X))
    # No muta la entrada.
    pd.testing.assert_frame_equal(X, _raw_X())


def test_apply_scaler_state_none_returns_same_object():
    X = _raw_X()
    assert apply_scaler_state(X, None) is X


# --------------------------------------------------------------------------- #
# Backtest: _load_model_predictions                                            #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("model_name,scaler_state,expected", ALL_CASES, ids=CASE_IDS)
def test_backtest_regression_predict_receives_expected_X(model_name, scaler_state, expected):
    from api.routers.backtest import _load_model_predictions

    model = _RecordingModel()
    md = _metadata(model_name, "regression", scaler_state)
    with patch(
        "data_pipeline.ml.serialization.get_best_model", return_value=(model, md)
    ), patch(
        "data_pipeline.ml.ml_contract._reconstruct_inference_X",
        side_effect=_fake_reconstruct,
    ):
        _load_model_predictions(
            db_url="unused", ticker="SPY", model_name=model_name, horizon=1,
            granularity="daily", start=DATES[10].date(), end=DATES[-1].date(),
        )

    assert len(model.seen) == 1
    # B6: predice sobre X COMPLETO (N filas), no sobre el rango recortado.
    pd.testing.assert_frame_equal(model.seen[0], expected)


@pytest.mark.parametrize(
    "model_name,scaler_state,expected",
    [("ridge_clf_ficticio", SCALER_STATE, _expected_scaled(_raw_X())),
     ("xgboost_clf", None, _raw_X())],
    ids=["con_scaler", "sin_scaler"],
)
def test_backtest_classification_predict_proba_receives_expected_X(
    model_name, scaler_state, expected
):
    from api.routers.backtest import _load_model_predictions

    model = _RecordingModel()
    md = _metadata(model_name, "classification", scaler_state)
    with patch(
        "data_pipeline.ml.serialization.get_best_model", return_value=(model, md)
    ), patch(
        "data_pipeline.ml.ml_contract._reconstruct_inference_X",
        side_effect=_fake_reconstruct,
    ):
        _load_model_predictions(
            db_url="unused", ticker="SPY", model_name=model_name, horizon=1,
            granularity="daily", start=DATES[10].date(), end=DATES[-1].date(),
        )

    assert len(model.seen) == 1
    pd.testing.assert_frame_equal(model.seen[0], expected)


# --------------------------------------------------------------------------- #
# GET /predictions/history                                                     #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("model_name,scaler_state,expected", ALL_CASES, ids=CASE_IDS)
def test_history_predict_receives_expected_X(client, model_name, scaler_state, expected):
    model = _RecordingModel()
    md = _metadata(model_name, "regression", scaler_state)
    with patch(
        "data_pipeline.ml.serialization.get_best_model", return_value=(model, md)
    ), patch(
        "data_pipeline.ml.ml_contract._reconstruct_inference_X",
        side_effect=_fake_reconstruct,
    ):
        r = client.get(
            "/api/v1/predictions/history",
            params={
                "ticker": "SPY", "model_name": model_name, "horizon": 1,
                "start": str(DATES[10].date()), "end": str(DATES[-1].date()),
            },
        )

    assert r.status_code == 200, r.text
    assert len(model.seen) == 1
    mask = DATES >= DATES[10]
    pd.testing.assert_frame_equal(model.seen[0], expected.loc[mask])


# --------------------------------------------------------------------------- #
# GET /predictions/{ticker} (combinada regresión + clasificación)              #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("model_name,scaler_state,expected", ALL_CASES, ids=CASE_IDS)
def test_combined_predict_receives_expected_X(client, model_name, scaler_state, expected):
    reg_model = _RecordingModel()
    clf_model = _RecordingModel()
    reg_md = _metadata(model_name, "regression", scaler_state)
    clf_md = _metadata("xgboost_clf", "classification", None)

    def _fake_get_best_model(**kwargs):
        if kwargs.get("task_type") == "classification":
            return clf_model, clf_md
        return reg_model, reg_md

    with patch(
        "data_pipeline.ml.serialization.get_best_model",
        side_effect=_fake_get_best_model,
    ), patch(
        "data_pipeline.ml.ml_contract._reconstruct_inference_X",
        side_effect=_fake_reconstruct,
    ):
        r = client.get("/api/v1/predictions/SPY", params={"horizon": 1})

    assert r.status_code == 200, r.text
    assert len(reg_model.seen) == 1
    pd.testing.assert_frame_equal(reg_model.seen[0], expected.iloc[[-1]])
    # El clasificador (sin scaler_state) recibe siempre X intacta.
    assert len(clf_model.seen) == 1
    pd.testing.assert_frame_equal(clf_model.seen[0], _raw_X().iloc[[-1]])
