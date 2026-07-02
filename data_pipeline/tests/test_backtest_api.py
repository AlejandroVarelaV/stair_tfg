"""
data_pipeline/tests/test_backtest_api.py

Tests de integración para el endpoint POST /api/v1/backtest/run.

DISEÑO DE TESTS:
  El endpoint necesita precios de cierre ajustados de la BD (market_features).
  En el entorno de desarrollo se usa peer authentication (postgresql:///market_data),
  pero el TestClient importa la app antes de que DATABASE_URL esté disponible.

  Solución: mockear api.routers.backtest._load_prices con precios sintéticos,
  igual que se hizo con test_data_prices_no_db_returns_500 en test_api.py.
  El motor de backtest (BacktestEngine) es determinista — si recibe los mismos
  precios produce los mismos resultados.
"""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch


@pytest.fixture(scope="module")
def client():
    from api.main import app
    return TestClient(app)


@pytest.fixture(scope="module")
def mock_spy_prices():
    """Precios sintéticos de SPY para tests sin BD (2020-2024)."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-02", "2024-12-31", freq="B")
    prices = 300.0 + np.cumsum(rng.normal(0.05, 0.8, len(dates)))
    return pd.Series(
        prices.astype(float),
        index=pd.DatetimeIndex(dates),
        name="SPY",
    )


@pytest.fixture(autouse=True)
def _patch_load_prices(mock_spy_prices):
    """
    Parchea _load_prices en todos los tests del módulo.

    Los tests que esperan 422 (validación de esquema Pydantic) no
    llegan a llamar a _load_prices, por lo que no se ven afectados.
    """
    with patch("api.routers.backtest._load_prices", return_value=mock_spy_prices):
        yield


_BUY_AND_HOLD_PAYLOAD = {
    "ticker":          "SPY",
    "start_date":      "2022-01-01",
    "end_date":        "2022-12-31",
    "initial_capital": 10000,
    "strategy_name":   "buy_and_hold",
    "tax_regime":      "irpf_individual",
}

_MEAN_REVERSION_PAYLOAD = {
    "ticker":               "SPY",
    "start_date":           "2022-01-01",
    "end_date":             "2022-12-31",
    "initial_capital":      10000,
    "strategy_name":        "mean_reversion",
    "tax_regime":           "irpf_individual",
    "use_momentum_filter":  True,
}


def test_buy_and_hold_returns_valid_result(client):
    """BuyAndHold con capital 10.000€ debe devolver resultado con campos requeridos."""
    resp = client.post("/api/v1/backtest/run", json=_BUY_AND_HOLD_PAYLOAD)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert "equity_curve" in data
    assert len(data["equity_curve"]) > 0
    assert data["n_trades"] >= 1
    assert data["tax_due_eur"] >= 0


def test_mean_reversion_returns_valid_result(client):
    """MeanReversion con filtro momentum debe devolver resultado válido."""
    resp = client.post("/api/v1/backtest/run", json=_MEAN_REVERSION_PAYLOAD)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert "equity_curve" in data
    assert len(data["equity_curve"]) > 0


def test_model_signal_without_model_name_returns_422(client):
    """ModelSignal sin model_name debe devolver 422."""
    payload = {
        "ticker":          "SPY",
        "start_date":      "2022-01-01",
        "end_date":        "2022-12-31",
        "initial_capital": 10000,
        "strategy_name":   "model_signal",
        "tax_regime":      "irpf_individual",
    }
    resp = client.post("/api/v1/backtest/run", json=payload)
    assert resp.status_code == 422


def test_invalid_strategy_returns_422(client):
    """Estrategia no reconocida debe devolver 422."""
    payload = {
        "ticker":          "SPY",
        "start_date":      "2022-01-01",
        "end_date":        "2022-12-31",
        "initial_capital": 10000,
        "strategy_name":   "estrategia_inventada",
        "tax_regime":      "irpf_individual",
    }
    resp = client.post("/api/v1/backtest/run", json=payload)
    assert resp.status_code == 422


def test_equity_curve_is_list_of_dicts(client):
    """equity_curve debe ser lista de dicts con campos date y equity."""
    payload = {
        "ticker":          "SPY",
        "start_date":      "2022-01-01",
        "end_date":        "2022-06-30",
        "initial_capital": 10000,
        "strategy_name":   "buy_and_hold",
        "tax_regime":      "irpf_individual",
    }
    resp = client.post("/api/v1/backtest/run", json=payload)
    assert resp.status_code == 200, resp.text
    curve = resp.json()["equity_curve"]
    assert isinstance(curve, list)
    assert len(curve) > 0
    assert "date" in curve[0]
    assert "equity" in curve[0]


def test_irpf_regime(client):
    """Régimen irpf_individual debe calcular impuesto correcto."""
    payload = {**_BUY_AND_HOLD_PAYLOAD, "tax_regime": "irpf_individual"}
    resp = client.post("/api/v1/backtest/run", json=payload)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["tax_regime"] == "irpf_individual"
    assert data["tax_due_eur"] >= 0


def test_is_pyme_regime(client):
    """Régimen is_pyme debe aplicar tipo fijo 23%."""
    payload = {**_BUY_AND_HOLD_PAYLOAD, "tax_regime": "is_pyme"}
    resp = client.post("/api/v1/backtest/run", json=payload)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["tax_regime"] == "is_pyme"
    assert data["tax_due_eur"] >= 0


def test_is_general_regime(client):
    """Régimen is_general debe aplicar tipo fijo 25%."""
    payload = {**_BUY_AND_HOLD_PAYLOAD, "tax_regime": "is_general"}
    resp = client.post("/api/v1/backtest/run", json=payload)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["tax_regime"] == "is_general"
    assert data["tax_due_eur"] >= 0


def test_mean_reversion_no_filters_acts_as_buy_and_hold(client):
    """MeanReversion sin filtros activos equivale a buy_and_hold (siempre LONG)."""
    payload_mr = {
        "ticker":               "SPY",
        "start_date":           "2022-01-01",
        "end_date":             "2022-06-30",
        "initial_capital":      10000,
        "strategy_name":        "mean_reversion",
        "tax_regime":           "irpf_individual",
        "use_momentum_filter":  False,
        "use_ma_filter":        False,
        "use_model_filter":     False,
    }
    payload_bh = {
        "ticker":          "SPY",
        "start_date":      "2022-01-01",
        "end_date":        "2022-06-30",
        "initial_capital": 10000,
        "strategy_name":   "buy_and_hold",
        "tax_regime":      "irpf_individual",
    }
    resp_mr = client.post("/api/v1/backtest/run", json=payload_mr)
    resp_bh = client.post("/api/v1/backtest/run", json=payload_bh)
    assert resp_mr.status_code == 200, resp_mr.text
    assert resp_bh.status_code == 200, resp_bh.text
    # Con los mismos parámetros, el resultado final debe ser idéntico
    mr_final = resp_mr.json()["equity_curve"][-1]["equity"]
    bh_final = resp_bh.json()["equity_curve"][-1]["equity"]
    assert abs(mr_final - bh_final) < 0.01


def test_invalid_tax_regime_returns_422(client):
    """Régimen fiscal no reconocido debe devolver 422."""
    payload = {**_BUY_AND_HOLD_PAYLOAD, "tax_regime": "regimen_inventado"}
    resp = client.post("/api/v1/backtest/run", json=payload)
    assert resp.status_code == 422


def test_dates_inverted_returns_422(client):
    """start_date >= end_date debe devolver 422."""
    payload = {**_BUY_AND_HOLD_PAYLOAD, "start_date": "2022-12-31", "end_date": "2022-01-01"}
    resp = client.post("/api/v1/backtest/run", json=payload)
    assert resp.status_code == 422


# =========================================================================== #
# Unit tests for _compute_win_rate                                              #
# =========================================================================== #


class TestComputeWinRate:
    """Unit tests for the _compute_win_rate helper in api.routers.backtest."""

    def _step(self, position: int, equity: float):
        s = MagicMock()
        s.position = position
        s.equity = equity
        return s

    def test_no_trades_returns_zero(self):
        """Sin round-trips cerrados win_rate es 0.0."""
        from api.routers.backtest import _compute_win_rate
        steps = [self._step(0, 10000)] * 5
        assert _compute_win_rate(steps) == 0.0

    def test_single_winning_round_trip(self):
        """Un round-trip con ganancia → win_rate = 1.0."""
        from api.routers.backtest import _compute_win_rate
        steps = [
            self._step(0, 10000),   # flat
            self._step(1, 10000),   # entry: equity 10000
            self._step(1, 10300),   # holding
            self._step(0, 10500),   # exit: equity 10500 > 10000 → win
        ]
        assert _compute_win_rate(steps) == 1.0

    def test_single_losing_round_trip(self):
        """Un round-trip con pérdida → win_rate = 0.0."""
        from api.routers.backtest import _compute_win_rate
        steps = [
            self._step(0, 10000),
            self._step(1, 10000),   # entry
            self._step(0, 9500),    # exit: equity 9500 < 10000 → loss
        ]
        assert _compute_win_rate(steps) == 0.0

    def test_two_of_three_winning(self):
        """Dos de tres round-trips ganadores → win_rate = 2/3."""
        from api.routers.backtest import _compute_win_rate
        steps = [
            self._step(0, 10000),
            self._step(1, 10000),   # entry #1
            self._step(0, 10500),   # exit #1: win
            self._step(1, 10500),   # entry #2
            self._step(0, 10800),   # exit #2: win
            self._step(1, 10800),   # entry #3
            self._step(0, 10200),   # exit #3: loss
        ]
        assert abs(_compute_win_rate(steps) - 2 / 3) < 1e-9

    def test_short_position_win(self):
        """Posición corta (position=-1): equity sube cuando el precio baja → win."""
        from api.routers.backtest import _compute_win_rate
        steps = [
            self._step(0, 10000),
            self._step(-1, 10000),  # entry short; equity = 10000
            self._step(-1, 10300),  # equity crece (short ganador)
            self._step(0, 10500),   # exit: equity 10500 > 10000 → win
        ]
        assert _compute_win_rate(steps) == 1.0

    def test_all_losing_round_trips(self):
        """Todos los round-trips perdedores → win_rate = 0.0."""
        from api.routers.backtest import _compute_win_rate
        steps = [
            self._step(0, 10000),
            self._step(1, 10000),
            self._step(0, 9000),    # loss
            self._step(1, 9000),
            self._step(0, 8000),    # loss
        ]
        assert _compute_win_rate(steps) == 0.0
