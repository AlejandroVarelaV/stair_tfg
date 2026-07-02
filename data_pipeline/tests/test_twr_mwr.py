"""
data_pipeline/tests/test_twr_mwr.py

Tests unitarios para calculate_twr y calculate_mwr de metrics.py.
Todos los casos usan datos sintéticos — sin BD, sin ficheros externos.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from data_pipeline.backtest.metrics import calculate_twr, calculate_mwr


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _make_curve(values: list[float], start: str = "2022-01-03") -> list[dict]:
    """Construye una equity curve de dicts a partir de una lista de valores."""
    base = date.fromisoformat(start)
    # Usar días calendario consecutivos para simplificar la indexación
    return [
        {"date": str(base + timedelta(days=i)), "portfolio_value": float(v)}
        for i, v in enumerate(values)
    ]


def _make_event(day_index: int, amount: float, start: str = "2022-01-03") -> dict:
    """Construye un evento de aportación/retirada en el índice dado."""
    base = date.fromisoformat(start)
    return {
        "date": str(base + timedelta(days=day_index)),
        "amount": float(amount),
        "price": 100.0,   # precio de referencia, no afecta al TWR/MWR
    }


# =========================================================================== #
# 1. TWR                                                                        #
# =========================================================================== #

class TestTWR:
    """Tests para calculate_twr (Time-Weighted Return)."""

    def test_no_events_equals_total_return(self):
        """Sin eventos, TWR = (V_final / V_inicial) - 1 = 20%."""
        curve = _make_curve([10_000, 10_500, 11_000, 11_500, 12_000])
        twr = calculate_twr(curve, [])
        assert twr == pytest.approx(0.20, abs=1e-9)

    def test_single_contribution_isolates_manager_performance(self):
        """
        Aportación a mitad del período.  El TWR encadena los retornos de cada
        sub-período independientemente del capital invertido.

        Diseño del escenario (días de calendario, no bursátiles):
          - Días 0-99:  equity 10 000 → 11 000 (sub-período 1: +10%)
          - Día 100:    equity = 11 000 **antes** de la aportación (registro del motor)
          - Aportación +1 000€ en día 100  →  denom = 11 000 + 1 000 = 12 000
          - Días 101-199: equity crece de ~12 000 a 13 200 (sub-período 2: +10%)

        HPR1 = V(día 99) / V(día 0)          = 11 000 / 10 000 = 1.10
        HPR2 = V(último día) / (V(día 100) + aportación)
                                              = 13 200 / 12 000 = 1.10
        TWR  = 1.10 × 1.10 − 1 = 0.21 (±0.005)
        """
        # Construir equity curve de 200 días
        vals = np.empty(200)
        # Sub-período 1: días 0-99 linealmente 10000→11000 (100 puntos)
        vals[:100] = np.linspace(10_000.0, 11_000.0, 100)
        # Día 100: valor ANTES de la aportación = 11000 (coincide con day 99)
        vals[100] = 11_000.0
        # Sub-período 2: días 101-199 — portfolio sube de ~12000 a 13200
        vals[101:] = np.linspace(12_000.0, 13_200.0, 99)

        base = date(2022, 1, 3)
        curve = [
            {"date": str(base + timedelta(days=i)), "portfolio_value": float(v)}
            for i, v in enumerate(vals)
        ]
        event_date = str(base + timedelta(days=100))
        events = [{"date": event_date, "amount": 1_000.0, "price": 110.0}]

        twr = calculate_twr(curve, events)
        assert twr == pytest.approx(0.21, abs=0.005), (
            f"TWR={twr:.4f} — esperado 0.21 ± 0.005 (HPR1=1.10 × HPR2=1.10)"
        )

    def test_withdrawal_twr_differs_from_simple_return(self):
        """
        Retirada a mitad → el TWR aisla el rendimiento del gestor del
        capital retirado. Verifica que TWR ≠ retorno total simple.
        """
        # Días 0-100: equity 10 000 → 15 000 (+50%)
        # Día 100: retirada de 2 000 (equity registrada = 15 000, ANTES de retirada)
        # Días 101-199: equity 13 000 → 14 000 (+7.69%)
        vals = np.empty(200)
        vals[:101] = np.linspace(10_000.0, 15_000.0, 101)
        vals[101:] = np.linspace(13_000.0, 14_000.0, 99)

        base = date(2022, 1, 3)
        curve = [
            {"date": str(base + timedelta(days=i)), "portfolio_value": float(v)}
            for i, v in enumerate(vals)
        ]
        event_date = str(base + timedelta(days=100))
        events = [{"date": event_date, "amount": -2_000.0, "price": 150.0}]

        twr = calculate_twr(curve, events)

        # Retorno total simple: (14000 - 10000) / 10000 = 0.40
        simple_return = (14_000.0 - 10_000.0) / 10_000.0

        assert twr != pytest.approx(simple_return, abs=0.01), (
            f"TWR={twr:.4f} con retirada debe diferir del retorno simple {simple_return:.4f}"
        )
        # TWR debe ser positivo (el gestor generó retorno)
        assert twr > 0.0

    def test_empty_equity_curve_returns_zero(self):
        """Curva vacía → retorna 0.0 sin excepción."""
        assert calculate_twr([], []) == 0.0

    def test_empty_curve_with_events_returns_zero(self):
        """Curva vacía con eventos → retorna 0.0 (sin datos no hay retorno)."""
        events = [{"date": "2022-01-03", "amount": 500.0, "price": 100.0}]
        assert calculate_twr([], events) == 0.0

    def test_multiple_events_same_date_are_summed(self):
        """
        Dos eventos en la misma fecha → sus amounts se suman antes de calcular el HPR.
        El resultado debe ser idéntico al de un único evento con la suma de ambos.
        """
        vals = np.empty(100)
        vals[:50] = np.linspace(10_000.0, 11_000.0, 50)
        vals[50] = 11_000.0
        vals[51:] = np.linspace(11_000.0, 12_100.0, 49)

        base = date(2022, 1, 3)
        curve = [
            {"date": str(base + timedelta(days=i)), "portfolio_value": float(v)}
            for i, v in enumerate(vals)
        ]
        ev_date = str(base + timedelta(days=50))

        # Dos eventos de 500€ en la misma fecha
        events_two = [
            {"date": ev_date, "amount": 500.0, "price": 110.0},
            {"date": ev_date, "amount": 500.0, "price": 110.0},
        ]
        # Un solo evento de 1000€
        events_one = [{"date": ev_date, "amount": 1_000.0, "price": 110.0}]

        twr_two = calculate_twr(curve, events_two)
        twr_one = calculate_twr(curve, events_one)

        assert twr_two == pytest.approx(twr_one, abs=1e-9), (
            f"Dos eventos de 500€ ({twr_two:.6f}) != un evento de 1000€ ({twr_one:.6f})"
        )

    def test_event_before_curve_start_is_ignored(self):
        """
        Evento con fecha anterior al primer punto de la curva → se filtra
        (no influye en el resultado ni lanza excepción).
        """
        curve = _make_curve([10_000, 10_500, 11_000, 11_500, 12_000])
        # Evento 10 días antes del comienzo
        before_start = str(date.fromisoformat("2022-01-03") - timedelta(days=10))
        events = [{"date": before_start, "amount": 5_000.0, "price": 100.0}]

        twr_with_early = calculate_twr(curve, events)
        twr_no_events  = calculate_twr(curve, [])

        # Con un evento filtrado el resultado = sin eventos = retorno total simple
        assert twr_with_early == pytest.approx(twr_no_events, abs=1e-9), (
            f"Evento anterior al inicio ({before_start}) no debería afectar el TWR"
        )

    def test_twr_positive_on_rising_market(self):
        """Mercado alcista constante → TWR > 0."""
        curve = _make_curve(np.linspace(10_000, 13_000, 252).tolist())
        twr = calculate_twr(curve, [])
        assert twr > 0.0

    def test_twr_negative_on_falling_market(self):
        """Mercado bajista constante → TWR < 0."""
        curve = _make_curve(np.linspace(10_000, 7_000, 252).tolist())
        twr = calculate_twr(curve, [])
        assert twr < 0.0


# =========================================================================== #
# 2. MWR                                                                        #
# =========================================================================== #

class TestMWR:
    """Tests para calculate_mwr (Money-Weighted Return / TIR)."""

    def test_no_events_approximates_cagr(self):
        """
        Sin eventos, MWR ≈ CAGR: portfolio de 10 000 → 12 000 en ~365 días.

        El NPV se resuelve con brentq:
          NPV(r) = -10 000 + 12 000 / (1+r)^(days/365) = 0  →  r ≈ 0.20 (±0.01)
        """
        # Usar días calendario para que total_days ≈ 365
        vals = np.linspace(10_000.0, 12_000.0, 366)
        base = date(2022, 1, 1)
        curve = [
            {"date": str(base + timedelta(days=i)), "portfolio_value": float(v)}
            for i, v in enumerate(vals)
        ]
        mwr = calculate_mwr(curve, [], initial_capital=10_000.0)
        assert mwr == pytest.approx(0.20, abs=0.01), (
            f"MWR sin eventos = {mwr:.4f}, esperado ≈ 0.20"
        )

    def test_early_contribution_affects_mwr(self):
        """
        Aportación grande al inicio → el inversor tiene más capital durante
        el período rentable → MWR refleja ese mayor peso del capital invertido.
        La verificación es que el resultado sea diferente al CAGR simple.
        """
        # 365 días, mercado plano 100 días luego sube 20%
        vals = np.empty(366)
        vals[:101] = 10_000.0                              # plano días 0-100
        vals[101:] = np.linspace(10_000.0, 12_000.0, 265) # sube 20% días 101-365
        base = date(2022, 1, 1)
        curve = [
            {"date": str(base + timedelta(days=i)), "portfolio_value": float(v)}
            for i, v in enumerate(vals)
        ]
        # Aportación temprana: día 10
        early_event = {"date": str(base + timedelta(days=10)), "amount": 5_000.0, "price": 100.0}

        mwr_early = calculate_mwr(curve, [early_event], initial_capital=10_000.0)
        cagr_simple = (vals[-1] / vals[0]) ** (365.0 / 365.0) - 1   # ~0.20

        # MWR es calculable y difiere del CAGR simple cuando hay aportaciones
        assert mwr_early != pytest.approx(cagr_simple, abs=0.001), (
            "MWR con aportación temprana debería diferir del CAGR sin aportaciones"
        )
        # El retorno debe ser razonable (no NaN, no extremo)
        assert -0.5 < mwr_early < 5.0

    def test_late_contribution_vs_early_contribution(self):
        """
        En un mercado que sube uniformemente, una aportación tardía (cuando el
        precio ya es alto) tiene MENOS tiempo para rendir que una temprana.
        Por eso MWR(tardía) < MWR(temprana) para el mismo monto y el mismo mercado.
        """
        vals = np.linspace(10_000.0, 12_000.0, 366).tolist()
        base = date(2022, 1, 1)
        curve = [
            {"date": str(base + timedelta(days=i)), "portfolio_value": float(v)}
            for i, v in enumerate(vals)
        ]
        early = {"date": str(base + timedelta(days=30)),  "amount": 3_000.0, "price": 100.0}
        late  = {"date": str(base + timedelta(days=330)), "amount": 3_000.0, "price": 100.0}

        mwr_early = calculate_mwr(curve, [early], initial_capital=10_000.0)
        mwr_late  = calculate_mwr(curve, [late],  initial_capital=10_000.0)

        # La aportación tardía (con menos tiempo para crecer) produce un MWR menor
        assert mwr_late < mwr_early, (
            f"MWR(tardía)={mwr_late:.4f} debería ser < MWR(temprana)={mwr_early:.4f}"
        )

    def test_withdrawal_reflected_in_mwr(self):
        """
        Retirada a mitad genera cash flow positivo para el inversor antes del
        final → el MWR debe ser positivo en un mercado alcista y estar
        en un rango razonable.
        """
        vals = np.empty(366)
        vals[:183] = np.linspace(10_000.0, 14_000.0, 183)  # sube 40%
        vals[183:] = np.linspace(14_000.0, 16_000.0, 183)  # sube 14% más
        base = date(2022, 1, 1)
        curve = [
            {"date": str(base + timedelta(days=i)), "portfolio_value": float(v)}
            for i, v in enumerate(vals)
        ]
        # Retirada de 2 000€ a mitad del período
        withdrawal = {"date": str(base + timedelta(days=182)), "amount": -2_000.0, "price": 140.0}

        mwr = calculate_mwr(curve, [withdrawal], initial_capital=10_000.0)

        assert mwr > 0.0, f"MWR con mercado alcista debe ser positivo, obtuvo {mwr:.4f}"
        assert mwr < 3.0, f"MWR={mwr:.4f} parece demasiado alto — revisar cálculo"

    def test_convergence_fallback_on_flat_curve(self):
        """
        Equity constante (retorno 0) → brentq puede no converger o puede
        encontrar r=0.  En cualquier caso no debe lanzar excepción.
        """
        vals = [10_000.0] * 252
        base = date(2022, 1, 3)
        curve = [
            {"date": str(base + timedelta(days=i)), "portfolio_value": float(v)}
            for i, v in enumerate(vals)
        ]
        # No debe lanzar, el resultado puede ser 0.0 o cercano
        mwr = calculate_mwr(curve, [], initial_capital=10_000.0)
        assert abs(mwr) < 0.05, f"MWR en curva plana debe ser ≈ 0, obtuvo {mwr:.6f}"

    def test_mwr_vs_twr_ordering_late_contribution(self):
        """
        Aportación grande justo antes de una caída: MWR < TWR.

        El inversor duplica su exposición en el máximo y el mercado
        después retrocede −15%.  El TWR (por subperíodos geométricos) no
        penaliza el tamaño de la aportación, mientras que el MWR sí lo
        hace porque el grueso del capital estuvo dentro durante la bajada.

        Escenario:
          - Días   0-200: +100%  (10 000 → 20 000)
          - Día  200:     aportación +10 000  (portfolio sube a 30 000)
          - Días 201-300: −15%   (30 000 → 25 500)

        TWR = (1 + 1.0) × (1 − 0.15) − 1 = 0.70   (70%)
        MWR ≈ 0.40–0.50  (penalizado por mayor capital durante la bajada)
        """
        vals = np.empty(301)
        vals[:201] = np.linspace(10_000.0, 20_000.0, 201)   # +100% días 0-200
        # Después de la aportación el portfolio vale 30 000 y cae −15%
        vals[201:] = np.linspace(30_000.0, 25_500.0, 100)   # −15% días 201-300

        base = date(2022, 1, 1)
        curve = [
            {"date": str(base + timedelta(days=i)), "portfolio_value": float(v)}
            for i, v in enumerate(vals)
        ]
        contribution = {"date": str(base + timedelta(days=200)), "amount": 10_000.0, "price": 200.0}

        twr = calculate_twr(curve, [contribution])
        mwr = calculate_mwr(curve, [contribution], initial_capital=10_000.0)

        # TWR = 70 % — mide el retorno del gestor, no se ve afectado por el
        # tamaño de la aportación.
        # MWR < TWR — el inversor duplicó capital justo antes de la caída.
        assert twr == pytest.approx(0.70, abs=0.02), (
            f"TWR esperado ≈ 0.70, obtuvo {twr:.4f}"
        )
        assert mwr < twr, (
            f"Con aportación tardía antes de caída: MWR={mwr:.4f} debe ser < TWR={twr:.4f}"
        )

    def test_empty_curve_returns_zero(self):
        """Curva vacía → retorna 0.0."""
        assert calculate_mwr([], [], initial_capital=10_000.0) == 0.0

    def test_zero_initial_capital_returns_zero(self):
        """Capital inicial <= 0 → retorna 0.0."""
        curve = _make_curve([10_000, 11_000])
        assert calculate_mwr(curve, [], initial_capital=0.0) == 0.0
        assert calculate_mwr(curve, [], initial_capital=-100.0) == 0.0
