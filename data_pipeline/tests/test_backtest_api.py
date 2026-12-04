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

from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch


@contextmanager
def _fake_slot():
    """Simula try_acquire_slot() concediendo siempre el hueco de concurrencia."""
    yield object()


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


@pytest.fixture(autouse=True)
def _authenticated_and_unmetered(auth_override):
    """
    POST /backtest/run ahora exige Depends(get_verified_user) y pasa por
    cuota diaria + hueco de concurrencia antes de ejecutar (ver item 5-7 del
    plan). Este módulo prueba el MOTOR de backtest a través del endpoint,
    no la cuota ni la concurrencia (que tienen su propia suite dedicada,
    test_backtest_quota_and_guards.py) — así que:
      - reutiliza `auth_override` de conftest.py (usuario id=1, verificado)
        para no chocar con los tests de 401/403 de la otra suite.
      - parchea la reserva de cuota para que siempre tenga hueco: sin esto,
        los ~12 POSTs de este módulo agotarían BACKTEST_DAILY_LIMIT=10 y
        empezarían a fallar con 429 a partir del 11.º, dependiendo del
        orden de ejecución de pytest.
      - parchea el hueco de concurrencia para que siempre esté libre: los
        tests de este módulo no corren en paralelo entre sí, pero
        compartirían el lock real de Postgres con otras suites si se
        ejecutan en la misma sesión de test.
    """
    with patch("api.routers.backtest._reserve_quota", return_value=True), \
         patch("api.routers.backtest.try_acquire_slot", side_effect=_fake_slot):
        yield auth_override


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


class _FakeWindowModel:
    """
    Simula el padding de lookback-1 ceros de gru.py/lstm.py::predict()
    (nunca se modifica gru.py -- ver B6): antepone `lookback-1` filas de
    ceros a lo que reciba y predice con una ventana deslizante, así que el
    resultado en las primeras `lookback-1` filas depende de si esas filas
    tenían historial real por delante (X completo) o ceros sintéticos
    (X ya recortado a [start, end] antes de predecir -- el bug de B6).
    """
    lookback = 5

    def predict(self, X):
        arr = X.to_numpy(dtype=float)
        pad = np.zeros((self.lookback - 1, arr.shape[1]))
        padded = np.vstack([pad, arr])
        return np.array([
            padded[i : i + self.lookback].sum() for i in range(len(arr))
        ])


def test_load_model_predictions_same_dates_regardless_of_start_date():
    """
    B6: _load_model_predictions debe predecir sobre X COMPLETO y aplicar
    la máscara [start, end] DESPUÉS de predecir -- las predicciones en las
    fechas COMUNES a dos rangos con distinto start_date deben coincidir.

    Antes de B6, recortar X a [start, end] ANTES de predecir hacía que el
    padding de ceros del modelo (lookback-1 filas) ocupara el lugar de
    historial real descartado por el recorte, cambiando las primeras
    lookback-1 predicciones de cualquier rango cuyo start_date no
    coincidiera con el arranque real del histórico.
    """
    from datetime import date as _date
    from unittest.mock import MagicMock

    n = 30
    dates_full = pd.DatetimeIndex(pd.bdate_range("2022-01-03", periods=n))
    rng = np.random.default_rng(1)
    X_full = pd.DataFrame(
        rng.normal(0, 1, size=(n, 3)), columns=["f1", "f2", "f3"], index=range(n)
    )
    y_full = pd.Series(rng.normal(0, 1, n))

    metadata = MagicMock()
    metadata.task_type             = "regression"
    metadata.feature_cols          = ["f1", "f2", "f3"]
    metadata.nan_passthrough_cols  = []
    metadata.imputation_mechanism  = "none"
    metadata.imputation_constants  = {}
    metadata.scaler_state          = None  # GRU: scaler interno, no en metadata
    metadata.trained_at            = "2022-01-01T00:00:00"

    fake_model = _FakeWindowModel()

    from api.routers.backtest import _load_model_predictions

    with patch(
        "data_pipeline.ml.serialization.get_best_model",
        return_value=(fake_model, metadata),
    ), patch(
        "data_pipeline.ml.ml_contract._reconstruct_inference_X",
        return_value=(X_full, y_full, dates_full),
    ):
        # Rango A: desde el arranque real del histórico.
        preds_a, _, _, _ = _load_model_predictions(
            db_url="unused", ticker="SPY", model_name="gru", horizon=1,
            granularity="daily",
            start=dates_full[0].date(), end=dates_full[-1].date(),
        )
        # Rango B: empieza 10 días después -- distinto start_date.
        start_b = dates_full[10].date()
        preds_b, _, _, _ = _load_model_predictions(
            db_url="unused", ticker="SPY", model_name="gru", horizon=1,
            granularity="daily",
            start=start_b, end=dates_full[-1].date(),
        )

    common_dates = preds_b.index
    pd.testing.assert_series_equal(
        preds_a.loc[common_dates], preds_b.loc[common_dates],
        check_names=False,
        obj="predicciones en fechas comunes con start_date distinto",
    )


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


def test_buy_and_hold_with_contributions_benchmark_return_equals_total_return(client):
    """
    B2: con strategy_name='buy_and_hold' y aportaciones periódicas, la
    estrategia ES su propio benchmark — benchmark_return debe ser
    exactamente igual a total_return (mismo BacktestResult, mismo
    denominador total_contributed), y alpha debe ser 0.
    """
    payload = {
        **_BUY_AND_HOLD_PAYLOAD,
        "periodic_contributions": {
            "tranches": [{"amount": 200.0, "frequency": "monthly"}],
        },
    }
    resp = client.post("/api/v1/backtest/run", json=payload)
    assert resp.status_code == 200, resp.text
    metrics = resp.json()["metrics"]
    assert metrics["benchmark_return"] is not None
    assert metrics["alpha"] is not None
    assert metrics["benchmark_return"] == pytest.approx(metrics["total_return"], abs=1e-9)
    assert metrics["alpha"] == pytest.approx(0.0, abs=1e-9)


def test_benchmark_return_and_alpha_null_when_bh_fails(client):
    """
    B2: si la ejecución del benchmark B&H falla, benchmark_return y alpha
    deben quedar en null -- nunca en 0, que se confundiría con un
    benchmark real de retorno plano.

    `_execute_backtest` importa run_backtest localmente como `_engine` en
    cada llamada (`from data_pipeline.backtest.backtest_engine import
    run_backtest as _engine`), así que para interceptar esa llamada hay que
    parchear la función en su módulo de origen, no el nombre local.
    """
    payload = {**_MEAN_REVERSION_PAYLOAD}

    from data_pipeline.backtest.backtest_engine import run_backtest as _real_run_backtest
    from data_pipeline.backtest.strategies import BuyAndHoldStrategy

    def _flaky_run_backtest(*args, **kwargs):
        strategy = kwargs.get("strategy", args[1] if len(args) > 1 else None)
        if isinstance(strategy, BuyAndHoldStrategy):
            raise RuntimeError("boom: benchmark B&H no disponible (simulado)")
        return _real_run_backtest(*args, **kwargs)

    with patch(
        "data_pipeline.backtest.backtest_engine.run_backtest",
        side_effect=_flaky_run_backtest,
    ):
        resp = client.post("/api/v1/backtest/run", json=payload)

    assert resp.status_code == 200, resp.text
    metrics = resp.json()["metrics"]
    assert metrics["benchmark_return"] is None
    assert metrics["alpha"] is None


def test_first_day_never_contributes_legacy(client):
    """
    B3b: el primer día del backtest nunca recibe aportación -- ese flujo
    ya es initial_capital. Ruta legacy (periodic_contribution_amount/
    frequency): 2022-01-01..2022-12-31 cubre 12 meses distintos, así que
    n_contributions debe ser 11 (12 - 1), no 12.
    """
    payload = {
        **_BUY_AND_HOLD_PAYLOAD,
        "periodic_contribution_amount":    200.0,
        "periodic_contribution_frequency": "monthly",
    }
    resp = client.post("/api/v1/backtest/run", json=payload)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    months = {(pt["date"][:4], pt["date"][5:7]) for pt in body["equity_curve"]}
    assert body["n_contributions"] == len(months) - 1, (
        f"n_contributions={body['n_contributions']} vs meses distintos-1="
        f"{len(months) - 1} (meses={len(months)})"
    )


def test_first_day_never_contributes_tranches(client):
    """B3b, ruta de tramos (periodic_contributions.tranches)."""
    payload = {
        **_BUY_AND_HOLD_PAYLOAD,
        "periodic_contributions": {
            "tranches": [{"amount": 200.0, "frequency": "monthly"}],
        },
    }
    resp = client.post("/api/v1/backtest/run", json=payload)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    months = {(pt["date"][:4], pt["date"][5:7]) for pt in body["equity_curve"]}
    assert body["n_contributions"] == len(months) - 1, (
        f"n_contributions={body['n_contributions']} vs meses distintos-1="
        f"{len(months) - 1} (meses={len(months)})"
    )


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
