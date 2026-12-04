"""
data_pipeline/tests/test_monthly_retrain_gate.py
====================================================
Fase 2 (GATE DE FRESCURA) de scripts/monthly_retrain.py.

Entregable J: el gate NO cuenta días hábiles (lunes-viernes) — en un
festivo de mercado (Acción de Gracias, Viernes Santo, Año Nuevo...) no hay
barra nueva y un gate que contara días hábiles sin calendario NYSE abortaría
un reentreno válido. En su lugar, tolera una antigüedad máxima en días
NATURALES sobre max(date) de market_features (MAX_DATE_LAG_DAYS=4 por
defecto, mismo mecanismo que daily_pipeline_cron.sh::MAX_DATE_LAG_DAYS).
"""

from __future__ import annotations

import os
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.monthly_retrain import _freshness_lag_reason, PhaseFailure


class TestFreshnessLagReason:
    def test_within_tolerance_is_none(self):
        # 3 días de antigüedad, tolerancia 4 -> fresco
        assert _freshness_lag_reason(date(2026, 8, 18), date(2026, 8, 21), max_lag_days=4) is None

    def test_exactly_at_tolerance_is_none(self):
        # Exactamente 4 días de antigüedad, tolerancia 4 -> todavía fresco (no estricto)
        assert _freshness_lag_reason(date(2026, 8, 17), date(2026, 8, 21), max_lag_days=4) is None

    def test_beyond_tolerance_returns_reason(self):
        reason = _freshness_lag_reason(date(2026, 8, 16), date(2026, 8, 21), max_lag_days=4)
        assert reason is not None
        assert "5d" in reason

    def test_same_day_is_none(self):
        assert _freshness_lag_reason(date(2026, 8, 21), date(2026, 8, 21), max_lag_days=4) is None

    def test_none_max_date_returns_reason(self):
        reason = _freshness_lag_reason(None, date(2026, 8, 21), max_lag_days=4)
        assert reason is not None
        assert "vacío" in reason

    def test_market_holiday_does_not_trigger_false_abort(self):
        """
        Caso motivador de J: Acción de Gracias (jueves festivo). El pipeline
        diario del jueves no corre; max(date) queda en el miércoles. Un gate
        que contara días hábiles (miércoles->jueves = 1 día hábil, pero el
        jueves es festivo así que "esperaría" jueves y abortaría) fallaría
        aquí. El gate de días naturales, con tolerancia >=1, no aborta.
        """
        # Miércoles 2026-11-25, jueves 26 es Acción de Gracias (festivo, sin barra),
        # viernes 27 el reentreno corre: max(date) sigue en el miércoles -> 2 días.
        reason = _freshness_lag_reason(date(2026, 11, 25), date(2026, 11, 27), max_lag_days=4)
        assert reason is None


class TestPhaseFailure:
    def test_carries_phase_and_reason(self):
        exc = PhaseFailure("GATE", "datos viejos")
        assert exc.phase == "GATE"
        assert exc.reason == "datos viejos"
        assert "GATE" in str(exc)
        assert "datos viejos" in str(exc)
