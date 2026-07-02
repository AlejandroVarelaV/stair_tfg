"""
api/routers/config.py
======================
Endpoints de configuración del sistema.

ENDPOINTS:
  GET /api/v1/config/broker_presets  — presets de brokers verificados
"""

from __future__ import annotations

from fastapi import APIRouter

from data_pipeline.backtest.transaction_costs import (
    BROKER_PRESETS,
    DEFAULT_COST_MODEL,
)

router = APIRouter(tags=["Config"])


@router.get(
    "/broker_presets",
    summary="Presets de brokers con comisiones verificadas",
    description=(
        "Devuelve los presets de costes de transacción para los cuatro brokers "
        "españoles verificados (Trade Republic, IBKR, ING, MyInvestor) más el "
        "default conservador del sistema. Los valores de commission_bps y "
        "slippage_bps están verificados en las páginas oficiales de cada broker."
    ),
)
def get_broker_presets() -> dict:
    """
    Devuelve los presets de broker disponibles.

    La respuesta incluye:
    - ``presets``: dict con los 4 brokers verificados.
    - ``default``: preset conservador del sistema (5 + 2 = 7 bps).
    - ``min_slippage_bps``: mínimo global (0.5 bps).

    El frontend puede cachear esta respuesta; los presets solo cambian
    cuando se actualizan los datos de comisiones de los brokers.
    """
    return {
        "presets": BROKER_PRESETS,
        "default": {
            "label":          "Sistema (conservador)",
            "commission_bps": DEFAULT_COST_MODEL.commission_bps,
            "slippage_bps":   DEFAULT_COST_MODEL.slippage_bps,
            "total_bps":      DEFAULT_COST_MODEL.total_bps,
            "description":    (
                "Default conservador del sistema: 5 + 2 = 7 bps all-in. "
                "Representa un broker retail típico sin ventajas especiales. "
                "Más conservador que Trade Republic (3.5 bps) pero más barato "
                "que ING (12 bps) o MyInvestor (14 bps)."
            ),
        },
        "min_slippage_bps": 0.5,
        "slippage_tooltip": (
            "El slippage es el diferencial entre el precio teórico (último cierre) "
            "y el precio real de ejecución. No puede ser 0: incluso los market-makers "
            "tienen spread bid/ask. Para SPY en horario regular NYSE, 1-2 bps es típico. "
            "Para tickers menos líquidos o horarios extendidos, sube a 5-10 bps. "
            "Mínimo permitido: 0.5 bps."
        ),
    }
