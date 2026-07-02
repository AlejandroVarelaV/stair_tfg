"""
data_pipeline/tests/test_forward_predictions.py

Tests de integración para GET /api/v1/predictions/forward.

DISEÑO DE TESTS:
  El endpoint necesita features de la BD (market_features) vía
  load_feature_matrix() en ml_contract.py. El TestClient usa la app
  con DATABASE_URL potencialmente no disponible (peer auth vs TCP).

  Solución: mockear data_pipeline.ml.ml_contract.load_feature_matrix
  con una función que recibe los feature_cols del modelo real (desde disco)
  y devuelve un DataFrame sintético con exactamente esas columnas.
  Así el modelo.predict() funciona sin modificar nada del código productivo.

  get_best_model() lee desde disco (pkl) — no se mockea.
"""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch


@pytest.fixture(scope="module")
def client():
    from api.main import app
    return TestClient(app)


def _fake_load_feature_matrix(
    db_url=None,
    ticker=None,
    granularity=None,
    feature_cols=None,
    horizon=1,
    quality_filter=None,
    **kwargs,
):
    """
    Sustituto de load_feature_matrix que no toca la BD.

    Crea un DataFrame con exactamente las columnas que el modelo espera
    (feature_cols viene de metadata.feature_cols, cargado desde el pkl),
    con valores sintéticos válidos.
    """
    cols = list(feature_cols) if feature_cols else []
    rng = np.random.default_rng(42)
    n = 60
    dates = pd.bdate_range("2024-09-01", periods=n, freq="B")
    X = pd.DataFrame(
        rng.normal(0.0, 0.5, (n, len(cols))),
        columns=cols,
        index=pd.DatetimeIndex(dates),
    )
    y = pd.Series(rng.normal(0.0, 0.01, n), index=pd.DatetimeIndex(dates))
    return X, y, pd.DatetimeIndex(dates)


@pytest.fixture(autouse=True)
def _patch_load_features():
    """
    Parchea load_feature_matrix en todos los tests del módulo.

    test_forward_101_steps_returns_422 recibe 422 por validación de parámetros
    (n_steps > 100 rechazado por FastAPI), antes de que se llame al mock.
    """
    with patch(
        "data_pipeline.ml.ml_contract.load_feature_matrix",
        side_effect=_fake_load_feature_matrix,
    ):
        yield


pytestmark = pytest.mark.slow

def test_forward_1_step_returns_valid(client):
    """Un paso forward devuelve exactamente 1 predicción."""
    resp = client.get(
        "/api/v1/predictions/forward",
        params={"ticker": "SPY", "n_steps": 1, "horizon": 21},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert len(data["steps"]) == 1
    assert data["warning"] is None
    step = data["steps"][0]
    assert "predicted_return" in step
    assert step["directional_signal"] in ("SUBE", "BAJA", "NEUTRO")
    assert step["cumulative_return"] == step["predicted_return"]


def test_forward_5_steps_cumulative_correct(client):
    """5 pasos: el retorno acumulado es producto de los 5 retornos."""
    resp = client.get(
        "/api/v1/predictions/forward",
        params={"ticker": "SPY", "n_steps": 5, "horizon": 1},
    )
    assert resp.status_code == 200, resp.text
    steps = resp.json()["steps"]
    assert len(steps) == 5
    expected_cum = 1.0
    for s in steps:
        expected_cum *= (1 + s["predicted_return"])
    expected_cum -= 1.0
    assert abs(steps[-1]["cumulative_return"] - expected_cum) < 1e-6


def test_forward_64_steps_has_warning(client):
    """n_steps=64 debe incluir warning en la respuesta."""
    resp = client.get(
        "/api/v1/predictions/forward",
        params={"ticker": "SPY", "n_steps": 64, "horizon": 1},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["warning"] is not None
    assert "63" in data["warning"]


def test_forward_63_steps_no_warning(client):
    """n_steps=63 NO debe incluir warning."""
    resp = client.get(
        "/api/v1/predictions/forward",
        params={"ticker": "SPY", "n_steps": 63, "horizon": 1},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["warning"] is None


def test_forward_101_steps_returns_422(client):
    """n_steps=101 debe devolver 422."""
    resp = client.get(
        "/api/v1/predictions/forward",
        params={"ticker": "SPY", "n_steps": 101, "horizon": 1},
    )
    assert resp.status_code == 422


def test_forward_target_dates_sequential(client):
    """Los target_date deben ser secuenciales (separados por horizon BDays)."""
    resp = client.get(
        "/api/v1/predictions/forward",
        params={"ticker": "SPY", "n_steps": 3, "horizon": 5},
    )
    assert resp.status_code == 200, resp.text
    steps = resp.json()["steps"]
    import pandas as pd  # noqa: PLC0415
    from pandas.tseries.offsets import BDay  # noqa: PLC0415
    for i in range(1, len(steps)):
        prev = pd.Timestamp(steps[i - 1]["target_date"])
        curr = pd.Timestamp(steps[i]["target_date"])
        expected = prev + BDay(5)
        assert curr == expected, f"Step {i}: {curr} != {expected}"


def test_forward_directional_signal_correct(client):
    """directional_signal debe ser consistente con predicted_return."""
    resp = client.get(
        "/api/v1/predictions/forward",
        params={"ticker": "SPY", "n_steps": 10, "horizon": 1},
    )
    assert resp.status_code == 200, resp.text
    for step in resp.json()["steps"]:
        r = step["predicted_return"]
        sig = step["directional_signal"]
        if r > 0.001:
            assert sig == "SUBE"
        elif r < -0.001:
            assert sig == "BAJA"
        else:
            assert sig == "NEUTRO"
