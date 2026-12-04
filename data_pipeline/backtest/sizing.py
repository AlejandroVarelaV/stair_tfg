"""
data_pipeline/backtest/sizing.py

Métodos de dimensionamiento de posición (position sizing):

  - FULL:     Invertir el 100% del capital disponible.
  - FRACTION: Invertir una fracción fija configurable (e.g., 50%).
  - KELLY:    Kelly Criterion. El usuario elige entre completo (f*) o
              fraccionado (f*/2, convención habitual para reducir varianza).

Referencia Kelly:
  Kelly, J. L. (1956). A new interpretation of information rate.
  Bell System Technical Journal, 35(4), 917–926.
  https://doi.org/10.1002/j.1538-7305.1956.tb03809.x

  Thorp, E. O. (2006). The Kelly criterion in blackjack, sports betting,
  and the stock market. Handbook of Asset and Liability Management, 1, 385–428.

  MacLean, L. C., Thorp, E. O., & Ziemba, W. T. (2011). The Kelly capital
  growth investment criterion. World Scientific. (Cap. 3: sobreestimación
  in-sample del Kelly óptimo sobre datos históricos.)
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Fracción máxima permitida para evitar ruina total (cap de seguridad)
#
# B8: incluso tras corregir las unidades de Kelly continuo (convertir
# predicted_return a un retorno diario equivalente antes de dividir entre
# la varianza diaria, ver backtest_engine.py::step()), f*=μ/σ² sigue
# disparándose con frecuencia por encima de 1.0 para volatilidades diarias
# típicas de un índice (σ≈0.01 → σ²≈0.0001): un retorno diario esperado de
# solo 0.05% ya da f*=5. Este motor no modela apalancamiento (no hay
# posiciones >100% de la cartera ni préstamo de margen), así que capar a
# KELLY_MAX_FRACTION=0.95 seguirá activándose a menudo -- es el
# comportamiento esperado, no un síntoma de que las unidades sigan mal.
KELLY_MAX_FRACTION = 0.95


class SizingMethod(str, Enum):
    FULL     = "full"      # 100% del capital disponible
    FRACTION = "fraction"  # Fracción fija configurable
    KELLY    = "kelly"     # Kelly Criterion (completo o fraccionado)


def compute_fraction(
    method: SizingMethod,
    *,
    # Parámetros para FRACTION
    fixed_fraction: float = 1.0,
    # Parámetros para KELLY
    kelly_half: bool = True,
    kelly_fraction: Optional[float] = None,  # fracción del Kelly óptimo; None → 0.25 (conservador)
    win_rate: Optional[float] = None,
    avg_win: Optional[float] = None,
    avg_loss: Optional[float] = None,
    predicted_return: Optional[float] = None,
    volatility: Optional[float] = None,
    # Dirección: +1 = largo, -1 = corto
    direction: int = 1,
) -> float:
    """
    Calcula la fracción del capital a invertir en la próxima operación.

    Args:
        method:           Método de sizing.
        fixed_fraction:   Fracción fija [0, 1] para SizingMethod.FRACTION.
        kelly_half:       DEPRECADO en favor de kelly_fraction. Si True y
                          kelly_fraction==0.25 (default), se aplica f*/2 por
                          compatibilidad hacia atrás.
        kelly_fraction:   Fracción del Kelly óptimo a usar [0, 1].
                          Si se especifica, tiene precedencia sobre kelly_half.
                          0.25 = Kelly/4 (muy conservador).
                          0.50 = Kelly/2 (equivalente a kelly_half=True).
                          1.00 = Kelly completo (equivalente a kelly_half=False).

                          Jerarquía de parámetros:
                            1. kelly_fraction (si no es None) — siempre gana.
                            2. kelly_half=False → effective_fraction = 1.0.
                            3. kelly_half=True  → effective_fraction = 0.5
                               (semántica original: "Kelly a la mitad").

                          ADVERTENCIA: el Kelly calculado sobre datos históricos
                          in-sample sobreestima el sizing óptimo out-of-sample.
                          Usar kelly_fraction < 1.0 siempre es más seguro.
                          Ref: MacLean, Thorp & Ziemba (2011).
        win_rate:         Probabilidad histórica de operaciones ganadoras [0,1].
        avg_win:          Retorno medio de operaciones ganadoras (positivo).
        avg_loss:         Retorno medio de operaciones perdedoras (positivo,
                          valor absoluto de la pérdida).
        predicted_return: Retorno predicho por el modelo (para Kelly continuo).
        volatility:       Volatilidad estimada del activo (para Kelly continuo).
        direction:        +1 largo, -1 corto. La fracción devuelta es siempre
                          positiva; el signo se aplica externamente.

    Returns:
        Fracción del capital [0, KELLY_MAX_FRACTION] a destinar a la posición.
    """
    if method == SizingMethod.FULL:
        return 1.0

    if method == SizingMethod.FRACTION:
        f = float(fixed_fraction)
        if not (0 < f <= 1):
            raise ValueError(f"fixed_fraction debe estar en (0, 1], recibido: {f}")
        return f

    # ── Kelly Criterion ──────────────────────────────────────────────────────
    if method == SizingMethod.KELLY:
        f_star = _kelly_fraction(
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            predicted_return=predicted_return,
            volatility=volatility,
            direction=direction,
        )
        if f_star <= 0:
            logger.debug("Kelly f*=%.4f → no abrir posición.", f_star)
            return 0.0

        # kelly_fraction es el parámetro canónico y siempre tiene precedencia.
        # kelly_half se mantiene como alias de compatibilidad hacia atrás:
        # kelly_half=False equivale a kelly_fraction=1.0, pero solo se aplica
        # cuando kelly_fraction=None (no especificado por el usuario).
        # Default: 0.25 (conservador — MacLean, Thorp & Ziemba, 2011).
        if kelly_fraction is not None:
            # kelly_fraction tiene precedencia cuando se especifica explícitamente.
            effective_fraction = float(kelly_fraction)
        elif not kelly_half:
            # kelly_half=False → Kelly completo (semántica original).
            effective_fraction = 1.0
        else:
            # kelly_half=True → Kelly a la mitad (semántica original preservada).
            # Para control más fino usar kelly_fraction=0.25 explícitamente.
            effective_fraction = 0.5

        fraction = f_star * effective_fraction
        fraction = min(fraction, KELLY_MAX_FRACTION)
        logger.debug(
            "Kelly f*=%.4f  kelly_fraction=%.2f  fracción final=%.4f",
            f_star, effective_fraction, fraction,
        )
        return fraction

    raise ValueError(f"SizingMethod desconocido: {method}")


def _kelly_fraction(
    win_rate: Optional[float],
    avg_win: Optional[float],
    avg_loss: Optional[float],
    predicted_return: Optional[float],
    volatility: Optional[float],
    direction: int = 1,
) -> float:
    """
    Calcula f* según el método disponible:

    Método discreto (win_rate + avg_win + avg_loss):
      f* = (p * b - q) / b
      donde p = win_rate, q = 1 - p, b = avg_win / avg_loss

    Método continuo (predicted_return + volatility):
      f* = direction * μ / σ²
      Derivado del criterio de Kelly generalizado para distribuciones
      normales (Thorp, 2006). `direction` (+1 largo, -1 corto) se aplica
      ANTES del umbral f*<=0 de compute_fraction: para SHORT (direction=-1)
      con predicted_return negativo (la única situación en la que
      ModelSignalStrategy emite SHORT, ver strategies.py), el producto
      invierte el signo y produce f*>0 proporcional a la ventaja predicha
      -- igual que ya ocurre naturalmente para LONG. Sin esto, f* siempre
      sale negativo para SHORT y compute_fraction lo capa a 0.0, abriendo
      un corto de tamaño económico cero (B4).

    Si ningún método tiene datos suficientes, devuelve 0 (no operar).
    """
    # Método continuo — preferido cuando viene del modelo ML
    if predicted_return is not None and volatility is not None and volatility > 0:
        f_star = direction * float(predicted_return) / (float(volatility) ** 2)
        return f_star

    # Método discreto — basado en histórico de operaciones
    if win_rate is not None and avg_win is not None and avg_loss is not None:
        p = float(win_rate)
        q = 1.0 - p
        if avg_loss <= 0:
            logger.warning("avg_loss debe ser > 0 para Kelly discreto. Devolviendo 0.")
            return 0.0
        b = float(avg_win) / float(avg_loss)
        f_star = (p * b - q) / b
        return f_star

    logger.warning(
        "Kelly: parámetros insuficientes. "
        "Necesita (win_rate, avg_win, avg_loss) o (predicted_return, volatility). "
        "Devolviendo fracción 0."
    )
    return 0.0


def estimate_kelly_params_from_history(
    returns: "np.ndarray",
) -> dict:
    """
    Estima win_rate, avg_win y avg_loss a partir del historial de retornos
    diarios para alimentar el Kelly discreto.

    Args:
        returns: Array de retornos (positivos y negativos).

    Returns:
        {'win_rate': float, 'avg_win': float, 'avg_loss': float}
    """
    returns = np.asarray(returns, dtype=float)
    wins   = returns[returns > 0]
    losses = returns[returns < 0]

    n = len(returns)
    if n == 0:
        return {"win_rate": 0.5, "avg_win": 0.01, "avg_loss": 0.01}

    win_rate = len(wins) / n
    avg_win  = float(np.mean(wins))  if len(wins)   > 0 else 0.01
    avg_loss = float(np.mean(np.abs(losses))) if len(losses) > 0 else 0.01

    return {"win_rate": win_rate, "avg_win": avg_win, "avg_loss": avg_loss}
