"""
data_pipeline/backtest/strategies.py

Tres estrategias de trading con sus variantes y filtros combinables.

Estrategia 1 — BuyAndHoldStrategy:
    Baseline. Compra en t=0 y mantiene hasta el final.

Estrategia 2 — MeanReversionStrategy:
    "Comprar barato, vender caro" con hasta 3 filtros combinables:
      a) Momentum inverso: precio actual < precio hace N días
      b) Mean reversion:   precio actual < media móvil M días
      c) Filtro modelo:    además, el modelo predice subida

Estrategia 3 — ModelSignalStrategy:
    Opera exclusivamente por la señal del modelo con umbral de confianza:
      - Regresión:       comprar si predicted_return > umbral_compra
                         vender   si predicted_return < umbral_venta
      - Clasificación:   comprar si P(subida) > umbral_compra
                         vender   si P(subida) < 1 - umbral_venta

Cada estrategia devuelve en cada paso una señal:
    +1 = abrir/mantener largo
     0 = cerrar / estar en efectivo
    -1 = abrir/mantener corto (si allow_short=True)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class Signal(int, Enum):
    SHORT = -1
    FLAT  =  0
    LONG  = +1


# ---------------------------------------------------------------------------
# Estrategia 1 — Buy and Hold
# ---------------------------------------------------------------------------

@dataclass
class BuyAndHoldStrategy:
    """
    Compra el primer día y mantiene indefinidamente.
    Sirve como benchmark natural para cualquier estrategia activa.
    """
    name: str = "buy_and_hold"

    def signal(
        self,
        t: int,
        prices: pd.Series,
        predicted_return: Optional[float] = None,
        predicted_prob: Optional[float] = None,
    ) -> Signal:
        return Signal.LONG


# ---------------------------------------------------------------------------
# Estrategia 2 — Mean Reversion / Momentum Inverso
# ---------------------------------------------------------------------------

@dataclass
class MeanReversionStrategy:
    """
    Genera señal de compra cuando el precio está "barato" según uno o
    varios filtros combinables. Todos los filtros activos deben cumplirse
    simultáneamente (AND lógico) para generar señal de compra.

    Filtros disponibles (activar con True):
      use_momentum_filter:  precio < precio hace momentum_lookback días
      use_ma_filter:        precio < media móvil de ma_window días
      use_model_filter:     predicted_return > model_buy_threshold (regresión)
                            o predicted_prob  > model_prob_threshold (clasificación)

    La señal de venta se activa cuando se invierte cualquiera de las
    condiciones de compra activas (OR lógico para la salida).

    Posición corta (allow_short=True):
      Se invierte la lógica: corto cuando el precio está "caro"
      (precio > precio hace N días O > media móvil).
    """

    # ── Filtros de entrada (compra) ──────────────────────────────────────
    use_momentum_filter:    bool  = True
    momentum_lookback:      int   = 20      # días hacia atrás para comparar precio
    use_ma_filter:          bool  = False
    ma_window:              int   = 50      # ventana de la media móvil
    use_model_filter:       bool  = False
    model_buy_threshold:    float = 0.0     # predicted_return mínimo para comprar
    model_prob_threshold:   float = 0.55    # P(subida) mínima para comprar

    # ── Configuración general ────────────────────────────────────────────
    allow_short:            bool  = False
    short_sizing_fraction:  float = 1.0     # fracción del capital para el corto
    name:                   str   = "mean_reversion"

    def signal(
        self,
        t: int,
        prices: pd.Series,
        predicted_return: Optional[float] = None,
        predicted_prob:   Optional[float] = None,
    ) -> Signal:
        """
        Genera señal para el paso t.

        Args:
            t:                Índice temporal actual (entero).
            prices:           Serie de precios históricos hasta t (inclusive).
            predicted_return: Retorno predicho por el modelo para t+1.
            predicted_prob:   Probabilidad de subida predicha por el modelo.

        Returns:
            Signal.LONG, Signal.FLAT o Signal.SHORT.
        """
        if len(prices) == 0 or t >= len(prices):
            return Signal.FLAT

        current_price = float(prices.iloc[t])

        # ── Evaluar filtros de compra (todos deben cumplirse) ────────────
        buy_conditions = []

        if self.use_momentum_filter:
            ref_idx = t - self.momentum_lookback
            if ref_idx >= 0:
                past_price = float(prices.iloc[ref_idx])
                buy_conditions.append(current_price < past_price)
            else:
                buy_conditions.append(False)  # Sin historia suficiente → no operar

        if self.use_ma_filter:
            start = max(0, t - self.ma_window + 1)
            ma = float(prices.iloc[start:t + 1].mean())
            buy_conditions.append(current_price < ma)

        if self.use_model_filter:
            if predicted_return is not None:
                buy_conditions.append(predicted_return > self.model_buy_threshold)
            elif predicted_prob is not None:
                buy_conditions.append(predicted_prob > self.model_prob_threshold)
            else:
                buy_conditions.append(False)

        if not buy_conditions:
            # Sin ningún filtro activo → siempre en largo (equivale a buy & hold)
            logger.debug("MeanReversionStrategy: sin filtros activos, señal LONG")
            return Signal.LONG

        all_buy = all(buy_conditions)

        if all_buy:
            return Signal.LONG

        # ── Evaluar señal corta (si se permite) ─────────────────────────
        if self.allow_short:
            short_conditions = []
            if self.use_momentum_filter:
                ref_idx = t - self.momentum_lookback
                if ref_idx >= 0:
                    past_price = float(prices.iloc[ref_idx])
                    short_conditions.append(current_price > past_price)
            if self.use_ma_filter:
                start = max(0, t - self.ma_window + 1)
                ma = float(prices.iloc[start:t + 1].mean())
                short_conditions.append(current_price > ma)
            if short_conditions and all(short_conditions):
                return Signal.SHORT

        return Signal.FLAT


# ---------------------------------------------------------------------------
# Estrategia 3 — Model Signal con umbral de confianza
# ---------------------------------------------------------------------------

@dataclass
class ModelSignalStrategy:
    """
    Opera según la señal del modelo ML con umbrales de confianza.

    Para modelos de regresión (task_type='regression'):
      LONG  si predicted_return > buy_threshold
      FLAT  si buy_threshold >= predicted_return >= sell_threshold
      SHORT si predicted_return < sell_threshold  (y allow_short=True)

    Para modelos de clasificación (task_type='classification'):
      La entrada esperada es predicted_prob = P(subida ∈ [0,1]).
      LONG  si predicted_prob > buy_threshold  (e.g., > 0.60)
      SHORT si predicted_prob < sell_threshold (e.g., < 0.40)
      FLAT  en la zona neutra [sell_threshold, buy_threshold]

      La zona neutra existe cuando sell_threshold < buy_threshold.
      Parámetros recomendados para clasificación:
        buy_threshold=0.60, sell_threshold=0.40 → zona neutra [0.40, 0.60]

    Los umbrales por defecto (buy=0.001, sell=-0.001) son válidos para regresión.
    Para clasificación siempre especificar umbrales en [0, 1]. Ver ADVERTENCIA abajo.
    """

    task_type:              str   = "regression"  # "regression" | "classification"

    # ── Umbrales de entrada/salida ───────────────────────────────────────
    # Regresión: retorno predicho mínimo para comprar / máximo para vender
    buy_threshold:          float = 0.001   # +0.1% predicho → comprar
    sell_threshold:         float = -0.001  # -0.1% predicho → vender / cerrar
    #
    # ADVERTENCIA sobre sell_threshold para clasificación:
    #   El default sell_threshold=-0.001 está diseñado para regresión.
    #   En clasificación, la condición de corto es:
    #     predicted_prob < 1.0 - sell_threshold = 1.0 - (-0.001) = 1.001
    #   Como ninguna probabilidad supera 1.0, con allow_short=True la condición
    #   es SIEMPRE verdadera → no hay zona neutra y cualquier predicción no-LONG
    #   activa SHORT inmediatamente.
    #   Para clasificación, usar: sell_threshold=0.40
    #     → SHORT cuando P(subida) < 1.0 - 0.40 = 0.60 (misma que buy_threshold)
    #     → zona neutra entre 0.40 y buy_threshold si buy_threshold > 0.60
    #   Ejemplo: buy_threshold=0.65, sell_threshold=0.40
    #     → LONG si P > 0.65 / SHORT si P < 0.60 / FLAT en [0.60, 0.65]

    # ── Configuración general ────────────────────────────────────────────
    allow_short:            bool  = False
    short_sizing_fraction:  float = 1.0
    name:                   str   = "model_signal"

    def signal(
        self,
        t: int,
        prices: pd.Series,
        predicted_return: Optional[float] = None,
        predicted_prob:   Optional[float] = None,
    ) -> Signal:
        """
        Genera señal para el paso t a partir de la predicción del modelo.

        Args:
            t:                Índice temporal (no usado directamente, por simetría de API).
            prices:           Serie de precios (no usada directamente).
            predicted_return: Retorno predicho (para regresión).
            predicted_prob:   Probabilidad de subida (para clasificación).

        Returns:
            Signal.
        """
        if self.task_type == "regression":
            if predicted_return is None:
                return Signal.FLAT
            if predicted_return > self.buy_threshold:
                return Signal.LONG
            if self.allow_short and predicted_return < self.sell_threshold:
                return Signal.SHORT
            return Signal.FLAT

        # classification
        if predicted_prob is None:
            return Signal.FLAT
        if predicted_prob > self.buy_threshold:
            return Signal.LONG
        # Para clasificación, la condición de corto es directamente:
        #   predicted_prob < sell_threshold
        # Esto crea una zona neutra simétrica: [sell_threshold, buy_threshold].
        # Ejemplo: buy=0.60, sell=0.40 → LONG si P>0.60, SHORT si P<0.40, FLAT entre medias.
        # Con sell_threshold=-0.001 (default de regresión) no hay zona neutra en clasificación,
        # ya que toda probabilidad es > -0.001 → nunca SHORT. Ver ADVERTENCIA en la clase.
        if self.allow_short and predicted_prob < self.sell_threshold:
            return Signal.SHORT
        return Signal.FLAT
