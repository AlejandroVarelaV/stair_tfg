"""
data_pipeline/tests/test_transaction_costs.py
===============================================
Tests del módulo de costes de transacción configurables (Prompt C).

Cero llamadas reales a BD ni APIs externas — todo mockeado.
"""

import pytest

from data_pipeline.backtest.transaction_costs import (
    BROKER_PRESETS,
    DEFAULT_COST_MODEL,
    MIN_SLIPPAGE_BPS,
    TransactionCostModel,
)


# ── Test 1 — Cálculo básico ───────────────────────────────────────────────────

def test_cost_model_basic():
    """commission=10, slippage=2, trade=10000 → total=12€"""
    m = TransactionCostModel(commission_bps=10.0, slippage_bps=2.0)
    result = m.apply(10_000.0)
    assert result["commission"] == pytest.approx(10.0, abs=1e-4)
    assert result["slippage"]   == pytest.approx(2.0,  abs=1e-4)
    assert result["total"]      == pytest.approx(12.0, abs=1e-4)


# ── Test 2 — Comisión negativa rechazada ──────────────────────────────────────

def test_cost_model_rejects_negative_commission():
    """commission_bps=-1 debe lanzar ValueError."""
    with pytest.raises(ValueError, match="commission_bps"):
        TransactionCostModel(commission_bps=-1.0, slippage_bps=1.0)


# ── Test 3 — Slippage=0 rechazado ────────────────────────────────────────────

def test_cost_model_rejects_zero_slippage():
    """slippage_bps=0 debe lanzar ValueError con mensaje explicativo."""
    with pytest.raises(ValueError) as exc_info:
        TransactionCostModel(commission_bps=5.0, slippage_bps=0.0)
    msg = str(exc_info.value).lower()
    # El mensaje debe explicar por qué no puede ser 0
    assert "slippage" in msg
    assert any(word in msg for word in ["spread", "0.5", "market", "mínimo", "minimo"])


# ── Test 4 — Slippage mínimo aceptado ────────────────────────────────────────

def test_cost_model_accepts_minimum_slippage():
    """slippage_bps=0.5 (mínimo permitido) no debe lanzar excepción."""
    m = TransactionCostModel(commission_bps=5.0, slippage_bps=MIN_SLIPPAGE_BPS)
    assert m.slippage_bps == MIN_SLIPPAGE_BPS


# ── Test 5 — Presets tienen los campos requeridos ─────────────────────────────

def test_broker_presets_have_required_fields():
    """Cada preset debe tener label, commission_bps, slippage_bps, url, verified_on."""
    required = {"label", "commission_bps", "slippage_bps", "url", "verified_on"}
    for broker_id, preset in BROKER_PRESETS.items():
        missing = required - set(preset.keys())
        assert not missing, f"Preset '{broker_id}' sin campos: {missing}"
        assert isinstance(preset["label"], str) and preset["label"]
        assert isinstance(preset["commission_bps"], float | int)
        assert isinstance(preset["slippage_bps"], float | int)
        assert isinstance(preset["url"], str) and preset["url"].startswith("https://")
        assert isinstance(preset["verified_on"], str) and preset["verified_on"]


# ── Test 6 — Todos los presets tienen slippage >= mínimo ─────────────────────

def test_broker_presets_slippage_above_minimum():
    """Ningún preset debe tener slippage < MIN_SLIPPAGE_BPS (0.5)."""
    for broker_id, preset in BROKER_PRESETS.items():
        assert preset["slippage_bps"] >= MIN_SLIPPAGE_BPS, (
            f"Preset '{broker_id}' tiene slippage_bps={preset['slippage_bps']} < {MIN_SLIPPAGE_BPS}"
        )


# ── Test 7 — Default conservador del sistema ──────────────────────────────────

def test_default_cost_model_is_conservative():
    """DEFAULT_COST_MODEL debe tener al menos 5 bps all-in."""
    assert DEFAULT_COST_MODEL.total_bps >= 5.0


# ── Test extra — Propiedades del modelo ───────────────────────────────────────

def test_cost_model_properties():
    m = TransactionCostModel(commission_bps=5.0, slippage_bps=2.0)
    assert m.total_bps == pytest.approx(7.0)
    assert m.as_rate   == pytest.approx(0.0007)


def test_cost_model_zero_commission_allowed():
    """commission_bps=0 está permitido (planes de ahorro automáticos gratuitos)."""
    m = TransactionCostModel(commission_bps=0.0, slippage_bps=1.0)
    assert m.commission_bps == 0.0


def test_cost_model_is_frozen():
    """TransactionCostModel debe ser inmutable."""
    m = TransactionCostModel(commission_bps=5.0, slippage_bps=2.0)
    with pytest.raises((AttributeError, TypeError)):
        m.commission_bps = 10.0  # type: ignore[misc]


def test_all_broker_presets_are_valid_models():
    """Cada preset debe poder instanciar un TransactionCostModel válido."""
    for broker_id, preset in BROKER_PRESETS.items():
        try:
            m = TransactionCostModel(
                commission_bps=preset["commission_bps"],
                slippage_bps=preset["slippage_bps"],
            )
            assert m.total_bps > 0, f"Preset '{broker_id}': total_bps debe ser > 0"
        except ValueError as exc:
            pytest.fail(f"Preset '{broker_id}' no pasa validación: {exc}")
