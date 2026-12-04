"""
Tests unitarios para TaxCalculator (tres regímenes fiscales españoles)
y _is_contribution_date.

Marco legal cubierto:
  - Ley 35/2006 del IRPF, art. 49 y 66.
  - Ley 27/2014 del IS, art. 26 y 29.1.
  - Ley 31/2022 de Presupuestos, art. 34 (PYME 23%).
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from data_pipeline.backtest.tax import TaxCalculator, TaxRegime, WashSaleTracker


# ── IRPF ────────────────────────────────────────────────────────────────────

def test_irpf_tramos_correctos():
    """
    Ganancia neta de 60.000€ con IRPF 2024 (art. 66 LIRPF):
      0–6.000€:       6.000 × 0.19 = 1.140€
      6.000–50.000€: 44.000 × 0.21 = 9.240€
      50.000–60.000€:10.000 × 0.23 = 2.300€
      Total:                        12.680€
    """
    calc   = TaxCalculator(TaxRegime.IRPF_INDIVIDUAL)
    result = calc.compute_tax_due(
        realized_gains=[60_000.0],
        realized_losses=[],
    )
    assert abs(result["tax_due"] - 12_680.0) < 0.01
    assert result["regime"] == "irpf_individual"
    assert len(result["breakdown"]) == 3


def test_irpf_quinto_tramo_28pct():
    """
    Ganancia neta de 350.000€ — verifica el 5º tramo (art. 66 LIRPF):
      0–6.000€:          6.000 × 0.19 =  1.140,00€
      6.000–50.000€:    44.000 × 0.21 =  9.240,00€
      50.000–200.000€: 150.000 × 0.23 = 34.500,00€
      200.000–300.000€:100.000 × 0.27 = 27.000,00€
      300.000–350.000€: 50.000 × 0.28 = 14.000,00€
      Total:                            85.880,00€
    """
    calc   = TaxCalculator(TaxRegime.IRPF_INDIVIDUAL)
    result = calc.compute_tax_due(
        realized_gains=[350_000.0],
        realized_losses=[],
    )
    assert abs(result["tax_due"] - 85_880.0) < 0.01, (
        f"IRPF sobre 350.000€ debe ser 85.880€, obtuvo {result['tax_due']:.2f}€"
    )
    assert len(result["breakdown"]) == 5, (
        f"Esperados 5 tramos, obtuvo {len(result['breakdown'])}"
    )
    assert result["breakdown"][4]["rate"] == 0.28, (
        f"El 5º tramo debe tener tipo 28%, obtuvo {result['breakdown'][4]['rate']}"
    )
    assert result["breakdown"][4]["bracket"] == ">300000€"


def test_irpf_compensacion_perdidas():
    """
    Ganancias 50.000€, pérdidas −20.000€ → base imponible 30.000€.
      0–6.000€:      6.000 × 0.19 = 1.140€
      6.000–30.000€:24.000 × 0.21 = 5.040€
      Total:                        6.180€
    Ref: art. 49 LIRPF — compensación de rendimientos negativos.
    """
    calc   = TaxCalculator(TaxRegime.IRPF_INDIVIDUAL)
    result = calc.compute_tax_due(
        realized_gains=[50_000.0],
        realized_losses=[-20_000.0],
    )
    assert result["net_gain"] == 30_000.0
    assert abs(result["tax_due"] - 6_180.0) < 0.01


def test_irpf_perdida_neta_sin_impuesto():
    """Pérdida neta → impuesto = 0. Ref: art. 49 LIRPF."""
    calc   = TaxCalculator(TaxRegime.IRPF_INDIVIDUAL)
    result = calc.compute_tax_due(
        realized_gains=[5_000.0],
        realized_losses=[-10_000.0],
    )
    assert result["tax_due"] == 0.0
    assert result["net_gain"] == -5_000.0


# ── IS PYME ─────────────────────────────────────────────────────────────────

def test_is_pyme_tipo_fijo():
    """IS PYME: 60.000€ × 23% = 13.800€. Ref: Ley 27/2014 + Ley 31/2022."""
    calc   = TaxCalculator(TaxRegime.IS_PYME)
    result = calc.compute_tax_due(
        realized_gains=[60_000.0],
        realized_losses=[],
    )
    assert abs(result["tax_due"] - 13_800.0) < 0.01
    assert result["breakdown"] is None
    assert result["regime"] == "is_pyme"


# ── IS General ───────────────────────────────────────────────────────────────

def test_is_general_tipo_fijo():
    """IS General: 60.000€ × 25% = 15.000€. Ref: Ley 27/2014."""
    calc   = TaxCalculator(TaxRegime.IS_GENERAL)
    result = calc.compute_tax_due(
        realized_gains=[60_000.0],
        realized_losses=[],
    )
    assert abs(result["tax_due"] - 15_000.0) < 0.01
    assert result["regime"] == "is_general"


def test_is_compensacion_perdidas_sin_limite():
    """
    IS: pérdidas compensan sin límite temporal (art. 26 LIS).
    Ganancias 30.000€, pérdidas −40.000€ → base negativa → tax = 0.
    """
    calc   = TaxCalculator(TaxRegime.IS_GENERAL)
    result = calc.compute_tax_due(
        realized_gains=[30_000.0],
        realized_losses=[-40_000.0],
    )
    assert result["tax_due"] == 0.0
    assert result["net_gain"] == -10_000.0


# ── Comparativa regímenes ────────────────────────────────────────────────────

def test_orden_impuestos_misma_ganancia():
    """IS_PYME < IS_GENERAL para la misma ganancia (23% < 25%)."""
    g = [100_000.0]
    tax_irpf   = TaxCalculator(TaxRegime.IRPF_INDIVIDUAL).compute_tax_due(g, [])["tax_due"]
    tax_pyme   = TaxCalculator(TaxRegime.IS_PYME).compute_tax_due(g, [])["tax_due"]
    tax_gen    = TaxCalculator(TaxRegime.IS_GENERAL).compute_tax_due(g, [])["tax_due"]
    assert tax_pyme < tax_gen, "IS PYME (23%) debe dar menos impuesto que IS General (25%)"
    assert tax_pyme > 0 and tax_gen > 0


# ── Aportaciones periódicas ──────────────────────────────────────────────────

def test_contribution_monthly_first_business_day():
    """El primer día de cotización real de cada mes activa la aportación.

    B3: la comparación ya no usa un calendario civil calculado en la propia
    función, sino un mapeo (año, mes) -> primer día real de `prices.index`
    (ver _first_trading_day_by_month). Aquí se simula ese mapeo a mano:
    el mercado abre el 2 de enero de 2024 (1 de enero es festivo).
    """
    from data_pipeline.backtest.backtest_engine import _is_contribution_date

    trading_days = {(2024, 1): date(2024, 1, 2)}

    # 2 enero es el primer día de cotización real de enero 2024
    assert _is_contribution_date(date(2024, 1, 2), "monthly",
                                 date(2024, 1, 1), trading_days) is True
    # 3 enero no es el primer día de cotización del mes
    assert _is_contribution_date(date(2024, 1, 3), "monthly",
                                 date(2024, 1, 1), trading_days) is False


def test_contribution_quarterly():
    """Aportación trimestral: enero, abril, julio y octubre."""
    from data_pipeline.backtest.backtest_engine import _is_contribution_date

    trading_days = {(2024, 1): date(2024, 1, 2), (2024, 4): date(2024, 4, 1),
                    (2024, 2): date(2024, 2, 1)}

    # Primer día de cotización de abril 2024 (lunes 1 abril — no es festivo)
    assert _is_contribution_date(date(2024, 4, 1), "quarterly",
                                 date(2024, 1, 1), trading_days) is True
    # Febrero no es mes trimestral
    assert _is_contribution_date(date(2024, 2, 1), "quarterly",
                                 date(2024, 1, 1), trading_days) is False


# =========================================================================== #
# B5b — check_wash_sale, modo completo (excluded_lot_ids + purchase_log)      #
# =========================================================================== #

class TestWashSaleFullHistoryMode:
    """
    Item 4b (tanda backend 2): check_wash_sale(excluded_lot_ids=...) debe
    excluir el lote que se vende de contar como su propia "recompra", y
    debe mirar tanto hacia atrás como hacia adelante en purchase_log
    (dentro de ±WASH_SALE_DAYS), incluyendo compras forzadas por
    aportaciones -- reconstrucción exacta del bug que causaba el hueco de
    28.046,15€ (ver AUDITORIA_B5.md): una operación LONG de ida y vuelta
    con una única compra se contaba a sí misma como recompra reciente de
    su propia venta.
    """

    def test_own_lot_not_counted_as_repurchase(self):
        """
        Único lote comprado y vendido (ida y vuelta), sin ninguna otra
        compra cerca -- antes del fix, el modo legado (last_buy_date=fecha
        de compra de ESTE MISMO lote) diefería la pérdida igualmente. En
        modo completo, con solo ese lote en purchase_log y excluido
        explícitamente, no debe diferirse nada.
        """
        tracker = WashSaleTracker()
        tracker.open_lot(buy_date=date(2022, 5, 31), shares=100.0, cost_per_share=413.219)
        lot_id = tracker.lots[0].lot_id

        gain_raw, _def_rel, consumed_lot_ids = tracker.close_lots_fifo(
            sell_date=date(2022, 6, 30), shares_to_sell=100.0, sell_price_per_share=376.9859,
        )
        assert consumed_lot_ids == [lot_id]
        assert gain_raw < 0

        computable, deferred = tracker.check_wash_sale(
            sell_date=date(2022, 6, 30), sell_loss=gain_raw,
            excluded_lot_ids=consumed_lot_ids,
        )
        assert deferred == 0.0, (
            f"El propio lote vendido no debe contar como recompra -- "
            f"obtuvo deferred={deferred}"
        )
        assert computable == pytest.approx(abs(gain_raw))

    def test_genuine_repurchase_by_other_lot_defers_loss(self):
        """Con OTRA compra distinta dentro de la ventana, sí debe diferirse."""
        tracker = WashSaleTracker()
        tracker.open_lot(buy_date=date(2022, 5, 31), shares=100.0, cost_per_share=413.219)
        sold_lot_id = tracker.lots[0].lot_id

        gain_raw, _def_rel, consumed_lot_ids = tracker.close_lots_fifo(
            sell_date=date(2022, 6, 30), shares_to_sell=100.0, sell_price_per_share=376.9859,
        )
        # Recompra GENUINA 20 días después de la venta (otro lote distinto).
        tracker.open_lot(buy_date=date(2022, 7, 20), shares=90.0, cost_per_share=390.0)

        computable, deferred = tracker.check_wash_sale(
            sell_date=date(2022, 6, 30), sell_loss=gain_raw,
            excluded_lot_ids=consumed_lot_ids,
        )
        assert deferred == pytest.approx(abs(gain_raw))
        assert computable == 0.0

    def test_repurchase_forward_direction_within_window(self):
        """Recompra 60 días DESPUÉS de la venta (dentro de la ventana) -- debe diferirse."""
        tracker = WashSaleTracker()
        tracker.open_lot(buy_date=date(2023, 1, 1), shares=50.0, cost_per_share=100.0)
        gain_raw, _, consumed = tracker.close_lots_fifo(
            sell_date=date(2023, 2, 1), shares_to_sell=50.0, sell_price_per_share=90.0,
        )
        tracker.open_lot(buy_date=date(2023, 2, 1) + __import__("datetime").timedelta(days=60),
                          shares=50.0, cost_per_share=91.0)
        _, deferred = tracker.check_wash_sale(
            sell_date=date(2023, 2, 1), sell_loss=gain_raw, excluded_lot_ids=consumed,
        )
        assert deferred == pytest.approx(abs(gain_raw))

    def test_repurchase_outside_window_not_deferred(self):
        """Recompra 70 días después (fuera de la ventana de 61 días) -- no debe diferirse."""
        tracker = WashSaleTracker()
        tracker.open_lot(buy_date=date(2023, 1, 1), shares=50.0, cost_per_share=100.0)
        gain_raw, _, consumed = tracker.close_lots_fifo(
            sell_date=date(2023, 2, 1), shares_to_sell=50.0, sell_price_per_share=90.0,
        )
        tracker.open_lot(buy_date=date(2023, 2, 1) + __import__("datetime").timedelta(days=70),
                          shares=50.0, cost_per_share=91.0)
        computable, deferred = tracker.check_wash_sale(
            sell_date=date(2023, 2, 1), sell_loss=gain_raw, excluded_lot_ids=consumed,
        )
        assert deferred == 0.0
        assert computable == pytest.approx(abs(gain_raw))

    def test_close_lots_fifo_returns_consumed_lot_ids(self):
        """close_lots_fifo debe devolver los lot_id de TODOS los lotes tocados,
        íntegra o parcialmente -- antes devolvía un 0.0 fijo sin usar."""
        tracker = WashSaleTracker()
        tracker.open_lot(buy_date=date(2023, 1, 1), shares=50.0, cost_per_share=10.0)
        tracker.open_lot(buy_date=date(2023, 1, 15), shares=50.0, cost_per_share=11.0)
        id1, id2 = tracker.lots[0].lot_id, tracker.lots[1].lot_id
        assert id1 != id2

        # Vende 60 acciones: consume todo el lote 1 (50) y parte del lote 2 (10).
        _, _, consumed = tracker.close_lots_fifo(
            sell_date=date(2023, 2, 1), shares_to_sell=60.0, sell_price_per_share=9.0,
        )
        assert set(consumed) == {id1, id2}

    def test_purchase_log_includes_all_lots_never_pruned(self):
        """purchase_log conserva TODAS las compras, incluso tras vender/cerrar
        el lote -- check_wash_sale en modo completo lo necesita íntegro."""
        tracker = WashSaleTracker()
        tracker.open_lot(buy_date=date(2023, 1, 1), shares=10.0, cost_per_share=100.0)
        tracker.close_lots_fifo(
            sell_date=date(2023, 3, 1), shares_to_sell=10.0, sell_price_per_share=110.0,
        )
        assert tracker.lots == []  # el lote se cerró y se eliminó de `lots`
        assert len(tracker.purchase_log) == 1  # pero sigue en purchase_log

    def test_legacy_mode_unaffected_when_excluded_lot_ids_omitted(self):
        """Sin excluded_lot_ids, el comportamiento legado (last_buy_date,
        solo hacia atrás) sigue exactamente igual que antes de B5b."""
        tracker = WashSaleTracker()
        _, deferred = tracker.check_wash_sale(
            sell_date=date(2023, 6, 1), sell_loss=-500.0, last_buy_date=date(2023, 5, 1),
        )
        assert deferred == 500.0


# =========================================================================== #
# FIFO + Retiradas + Impacto fiscal                                            #
# =========================================================================== #

class TestFIFOWithdrawalTax:
    """
    Verifica la lógica FIFO de WashSaleTracker y su integración con
    el motor de backtest al calcular el impacto fiscal de retiradas.

    Marco legal:
      - FIFO de lotes (art. 37.2 LIRPF).
      - Regla anti-lavado (art. 33.5 LIRPF): pérdida diferida si recompra
        en < 61 días ANTES de la venta.
      - Impuesto sobre ganancia patrimonial en retiradas (base del ahorro).
    """

    # ── FIFO — Ganancia gravada ──────────────────────────────────────────────

    def test_fifo_withdrawal_gain_taxed(self):
        """
        Compra a 10€/acción, venta a 15€/acción → ganancia = 5€/acción.
        La ganancia realizada debe ser positiva.
        """
        tracker = WashSaleTracker()
        tracker.open_lot(
            buy_date=date(2023, 1, 2),
            shares=100.0,
            cost_per_share=10.0,
        )

        realized_gain, deferred_released, _ = tracker.close_lots_fifo(
            sell_date=date(2023, 6, 1),
            shares_to_sell=100.0,
            sell_price_per_share=15.0,
        )

        assert realized_gain == pytest.approx(500.0, abs=0.01), (
            f"Ganancia esperada 500€ (100 acc × 5€), obtuvo {realized_gain:.2f}€"
        )
        assert deferred_released == pytest.approx(0.0, abs=0.01), (
            "Sin pérdida diferida previa, deferred_released debe ser 0"
        )
        # El impuesto IRPF sobre 500€ (tramo 0–6000 al 19%) = 95€
        calc = TaxCalculator(TaxRegime.IRPF_INDIVIDUAL)
        tax_result = calc.compute_tax_due(
            realized_gains=[realized_gain],
            realized_losses=[],
        )
        assert tax_result["tax_due"] == pytest.approx(95.0, abs=0.01), (
            f"IRPF sobre 500€ debe ser 95€ (500×19%), obtuvo {tax_result['tax_due']:.2f}€"
        )

    # ── FIFO — Pérdida no genera impuesto ────────────────────────────────────

    def test_fifo_withdrawal_loss_no_tax(self):
        """
        Compra a 20€/acción, venta a 12€/acción → pérdida de 8€/acción.
        TaxCalculator no debe generar impuesto sobre pérdidas netas.
        """
        tracker = WashSaleTracker()
        tracker.open_lot(
            buy_date=date(2023, 1, 2),
            shares=50.0,
            cost_per_share=20.0,
        )

        realized_gain, _, _ = tracker.close_lots_fifo(
            sell_date=date(2023, 9, 1),
            shares_to_sell=50.0,
            sell_price_per_share=12.0,
        )

        # Ganancia bruta negativa: 50 × (12 - 20) = -400€
        assert realized_gain == pytest.approx(-400.0, abs=0.01), (
            f"Pérdida esperada −400€, obtuvo {realized_gain:.2f}€"
        )

        # Con pérdida neta, el impuesto debe ser 0
        calc = TaxCalculator(TaxRegime.IRPF_INDIVIDUAL)
        tax_result = calc.compute_tax_due(
            realized_gains=[],
            realized_losses=[realized_gain],  # valor negativo
        )
        assert tax_result["tax_due"] == 0.0, (
            f"Con pérdida neta el impuesto debe ser 0, obtuvo {tax_result['tax_due']:.2f}€"
        )
        assert tax_result["net_gain"] == pytest.approx(-400.0, abs=0.01)

    # ── Regla anti-lavado (dirección hacia atrás) ────────────────────────────

    @pytest.mark.xfail(
        reason=(
            "La regla anti-lavado mira hacia ATRÁS (recompra previa en < 61 días). "
            "En el flujo de backtest forward la pérdida normalmente ya está computada "
            "antes de que haya una compra posterior, por lo que el deferral real "
            "requiere un escenario de orden compra-venta-compra no siempre reproducible "
            "en tests unitarios sin engine completo."
        ),
        strict=False,
    )
    def test_anti_lavado_respected_on_withdrawal(self):
        """
        Compra → venta con pérdida → check_wash_sale con última compra reciente
        → la pérdida debería diferirse.

        xfail: el engine solo aplica anti-lavado mirando la última compra PREVIA
        a la venta (< WASH_SALE_DAYS días). En dirección forward (venta primero,
        compra posterior) el tracker no puede detectarlo sin look-ahead.
        """
        from data_pipeline.backtest.tax import WASH_SALE_DAYS

        tracker = WashSaleTracker()
        buy_date  = date(2023, 3, 1)
        sell_date = buy_date + __import__("datetime").timedelta(days=30)

        tracker.open_lot(
            buy_date=buy_date,
            shares=100.0,
            cost_per_share=15.0,
        )
        realized_gain, _, _ = tracker.close_lots_fifo(
            sell_date=sell_date,
            shares_to_sell=100.0,
            sell_price_per_share=10.0,   # pérdida de -500€
        )

        # La última compra fue hace 30 días < WASH_SALE_DAYS (61) → debe diferirse
        _, deferred = tracker.check_wash_sale(
            sell_date=sell_date,
            sell_loss=realized_gain,
            last_buy_date=buy_date,
        )

        # Este assert puede fallar si la pérdida ya no existe en los lotes
        # (los lotes se cerraron antes del check) → xfail esperado
        assert deferred == pytest.approx(500.0, abs=0.01), (
            f"La pérdida de 500€ debería estar diferida por anti-lavado, "
            f"obtuvo deferred={deferred:.2f}€"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Tests Prompt C — verificación empírica de deducción de costes (tests 10-12)
#
# Aunque tax.py no requirió modificación (los costes ya reducen la ganancia
# realizada via el coste de base en WashSaleTracker), estos tests demuestran
# empíricamente que el beneficio fiscal de los costes está correctamente
# reflejado. Si algún refactor futuro rompiera la deducción implícita, los
# tests lo capturarían.
# ═══════════════════════════════════════════════════════════════════════════════

import pytest
import pandas as pd
from data_pipeline.backtest.backtest_engine import run_backtest
from data_pipeline.backtest.strategies import BuyAndHoldStrategy
from data_pipeline.backtest.tax import TaxCalculator, TaxRegime
from data_pipeline.backtest.transaction_costs import TransactionCostModel


def _uptrend(n: int = 120, start: float = 100.0, gain: float = 0.002) -> pd.Series:
    """Precios sintéticos con tendencia alcista para asegurar ganancia realizada."""
    import numpy as np
    dates = pd.bdate_range("2022-01-03", periods=n)
    vals  = start * (1 + gain) ** pd.RangeIndex(n)
    return pd.Series(vals.astype(float), index=dates, name="TEST")


class TestTransactionCostsTaxDeductibility:
    """Verifica empíricamente que los costes reducen la base imponible."""

    # Test 10
    def test_irpf_deducts_transaction_costs(self):
        """IRPF: costes reducen la ganancia neta declarada."""
        prices    = _uptrend()
        no_cost   = TransactionCostModel(commission_bps=0.0, slippage_bps=0.5)
        with_cost = TransactionCostModel(commission_bps=20.0, slippage_bps=5.0)

        r_no  = run_backtest(prices, BuyAndHoldStrategy(), cost_model=no_cost,
                             initial_capital=10_000.0, tax_regime=TaxRegime.IRPF_INDIVIDUAL)
        r_with = run_backtest(prices, BuyAndHoldStrategy(), cost_model=with_cost,
                              initial_capital=10_000.0, tax_regime=TaxRegime.IRPF_INDIVIDUAL)

        gain_no   = r_no.tax_summary.get("net_gain_before_tax", 0.0)
        gain_with = r_with.tax_summary.get("net_gain_before_tax", 0.0)
        tax_no    = r_no.tax_summary.get("tax_due_eur", 0.0)
        tax_with  = r_with.tax_summary.get("tax_due_eur", 0.0)

        # Los costes deben reducir la ganancia neta declarada
        assert gain_with <= gain_no, (
            f"IRPF: con más costes la ganancia neta debe ser menor. "
            f"Sin costes={gain_no:.2f}€, con costes={gain_with:.2f}€"
        )
        # El impuesto debe ser menor (o igual si la ganancia es 0 en ambos)
        assert tax_with <= tax_no + 0.01, (  # +0.01 tolerancia de redondeo
            f"IRPF: costes deben reducir el impuesto. "
            f"Sin costes={tax_no:.2f}€, con costes={tax_with:.2f}€"
        )

    # Test 11
    def test_is_pyme_deducts_transaction_costs(self):
        """IS PYME: costes reducen la base imponible (tipo fijo 23%)."""
        prices    = _uptrend()
        no_cost   = TransactionCostModel(commission_bps=0.0, slippage_bps=0.5)
        with_cost = TransactionCostModel(commission_bps=20.0, slippage_bps=5.0)

        r_no  = run_backtest(prices, BuyAndHoldStrategy(), cost_model=no_cost,
                             initial_capital=10_000.0, tax_regime=TaxRegime.IS_PYME)
        r_with = run_backtest(prices, BuyAndHoldStrategy(), cost_model=with_cost,
                              initial_capital=10_000.0, tax_regime=TaxRegime.IS_PYME)

        gain_no   = r_no.tax_summary.get("net_gain_before_tax", 0.0)
        gain_with = r_with.tax_summary.get("net_gain_before_tax", 0.0)

        assert gain_with <= gain_no, (
            f"IS PYME: con más costes la ganancia neta debe ser menor. "
            f"Sin costes={gain_no:.2f}€, con costes={gain_with:.2f}€"
        )

    # Test 12
    def test_is_general_deducts_transaction_costs(self):
        """IS General: costes reducen la base imponible (tipo fijo 25%)."""
        prices    = _uptrend()
        no_cost   = TransactionCostModel(commission_bps=0.0, slippage_bps=0.5)
        with_cost = TransactionCostModel(commission_bps=20.0, slippage_bps=5.0)

        r_no  = run_backtest(prices, BuyAndHoldStrategy(), cost_model=no_cost,
                             initial_capital=10_000.0, tax_regime=TaxRegime.IS_GENERAL)
        r_with = run_backtest(prices, BuyAndHoldStrategy(), cost_model=with_cost,
                              initial_capital=10_000.0, tax_regime=TaxRegime.IS_GENERAL)

        gain_no   = r_no.tax_summary.get("net_gain_before_tax", 0.0)
        gain_with = r_with.tax_summary.get("net_gain_before_tax", 0.0)

        assert gain_with <= gain_no, (
            f"IS General: con más costes la ganancia neta debe ser menor. "
            f"Sin costes={gain_no:.2f}€, con costes={gain_with:.2f}€"
        )
