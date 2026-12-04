"""
api/routers/analysis.py
========================
Endpoint de análisis de resultados de backtest mediante LLM (Groq).

ENDPOINT:
  POST /api/v1/analysis/backtest-summary
"""

from __future__ import annotations

import logging
import math
import os
from datetime import date
from typing import List, Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException

from api.auth.dependencies import get_verified_user
from api.quota_db import reserve as _reserve_quota, seconds_until_midnight_utc
from api.schemas import BacktestAnalysisRequest, BacktestAnalysisResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Analysis"])

_GROQ_URL   = "https://api.groq.com/openai/v1/chat/completions"
_GROQ_MODEL = "openai/gpt-oss-20b"

# Cuota diaria por usuario para POST /analysis/backtest-summary (llama a la
# API de pago de Groq) — ver api/quota_db.py y migración
# 046_endpoint_quota.sql. Configurable por entorno para tests/staging.
AI_ANALYSIS_DAILY_LIMIT: int = int(os.getenv("AI_ANALYSIS_DAILY_LIMIT", "5"))
_QUOTA_ENDPOINT_KEY = "ai_analysis"

# ─── System prompts por idioma ────────────────────────────────────────────────

_SYSTEM_PROMPTS: dict[str, str] = {
    "es": (
        "Eres un analista financiero experto especializado en estrategias de inversión cuantitativa. "
        "Tu tarea es analizar los resultados de un backtest de inversión y proporcionar un análisis "
        "conciso, claro y útil en español. Destaca los puntos fuertes y débiles de la estrategia, "
        "compara con el benchmark cuando los datos estén disponibles, y ofrece una valoración global. "
        "Sé directo y usa terminología financiera apropiada. Responde en máximo 300 palabras, "
        "sin encabezados ni listas — un texto fluido de 2-3 párrafos."
    ),
    "en": (
        "You are an expert financial analyst specializing in quantitative investment strategies. "
        "Your task is to analyze the results of an investment backtest and provide a concise, "
        "clear, and useful analysis in English. Highlight the strengths and weaknesses of the strategy, "
        "compare with the benchmark when data is available, and offer an overall assessment. "
        "Be direct and use appropriate financial terminology. Respond in 300 words maximum, "
        "no headers or bullet points — a flowing text of 2-3 paragraphs."
    ),
    "gl": (
        "Es un analista financeiro experto especializado en estratexias de investimento cuantitativo. "
        "A túa tarefa é analizar os resultados dun backtest de investimento e proporcionar unha análise "
        "concisa, clara e útil en galego. Destaca os puntos fortes e febles da estratexia, "
        "compara co benchmark cando os datos estean dispoñibles, e ofrece unha valoración global. "
        "Sé directo e usa terminoloxía financeira apropiada. Responde en máximo 300 palabras, "
        "sen encabezados nin listas — un texto fluído de 2-3 parágrafos."
    ),
}

_DEFAULT_SYSTEM = _SYSTEM_PROMPTS["es"]


def _build_user_prompt(req: BacktestAnalysisRequest) -> str:
    """Construye el prompt de usuario a partir de los datos del backtest."""
    locale = req.locale

    # Labels bilingüe (es/en/gl para el prompt al modelo)
    def pct(v: float) -> str:
        return f"{v * 100:+.2f}%"

    lines: list[str] = []

    # Cabecera
    if locale == "en":
        lines.append(f"**Backtest results — {req.strategy_name}**")
        lines.append(f"Period: {req.start_date} → {req.end_date}  |  Initial capital: {req.initial_capital:,.0f} €  |  Tax regime: {req.tax_regime}")
    elif locale == "gl":
        lines.append(f"**Resultados do backtest — {req.strategy_name}**")
        lines.append(f"Período: {req.start_date} → {req.end_date}  |  Capital inicial: {req.initial_capital:,.0f} €  |  Réxime fiscal: {req.tax_regime}")
    else:
        lines.append(f"**Resultados del backtest — {req.strategy_name}**")
        lines.append(f"Período: {req.start_date} → {req.end_date}  |  Capital inicial: {req.initial_capital:,.0f} €  |  Régimen fiscal: {req.tax_regime}")

    if req.model_name:
        if locale == "en":
            lines.append(f"Model: {req.model_name}  |  Horizon: {req.horizon} days")
        elif locale == "gl":
            lines.append(f"Modelo: {req.model_name}  |  Horizonte: {req.horizon} días")
        else:
            lines.append(f"Modelo: {req.model_name}  |  Horizonte: {req.horizon} días")

    lines.append("")

    # Métricas principales
    if locale == "en":
        lines.append("**Main metrics (strategy):**")
        lines.append(f"- Total return: {pct(req.total_return)}")
        lines.append(f"- CAGR: {pct(req.cagr)}")
        lines.append(f"- Sharpe ratio: {req.sharpe:.4f}")
        lines.append(f"- Max drawdown: {pct(req.max_drawdown)}")
        lines.append(f"- Number of trades: {req.n_trades}")
    elif locale == "gl":
        lines.append("**Métricas principais (estratexia):**")
        lines.append(f"- Rendibilidade total: {pct(req.total_return)}")
        lines.append(f"- CAGR: {pct(req.cagr)}")
        lines.append(f"- Ratio de Sharpe: {req.sharpe:.4f}")
        lines.append(f"- Drawdown máximo: {pct(req.max_drawdown)}")
        lines.append(f"- Número de operacións: {req.n_trades}")
    else:
        lines.append("**Métricas principales (estrategia):**")
        lines.append(f"- Rentabilidad total: {pct(req.total_return)}")
        lines.append(f"- CAGR: {pct(req.cagr)}")
        lines.append(f"- Ratio de Sharpe: {req.sharpe:.4f}")
        lines.append(f"- Drawdown máximo: {pct(req.max_drawdown)}")
        lines.append(f"- Número de operaciones: {req.n_trades}")

    # Benchmark
    if req.benchmark_total_return is not None or req.benchmark_cagr is not None:
        lines.append("")
        if locale == "en":
            lines.append("**Benchmark (Buy & Hold):**")
        elif locale == "gl":
            lines.append("**Benchmark (Buy & Hold):**")
        else:
            lines.append("**Benchmark (Buy & Hold):**")

        if req.benchmark_total_return is not None:
            label = "Total return" if locale == "en" else "Rendibilidade total" if locale == "gl" else "Rentabilidad total"
            lines.append(f"- {label}: {pct(req.benchmark_total_return)}")
        if req.benchmark_cagr is not None:
            lines.append(f"- CAGR: {pct(req.benchmark_cagr)}")
        if req.benchmark_sharpe is not None:
            label = "Sharpe ratio" if locale == "en" else "Ratio de Sharpe"
            lines.append(f"- {label}: {req.benchmark_sharpe:.4f}")

        # Alpha
        if req.benchmark_total_return is not None:
            alpha = req.total_return - req.benchmark_total_return
            if locale == "en":
                lines.append(f"- Alpha vs benchmark: {pct(alpha)}")
            elif locale == "gl":
                lines.append(f"- Alfa vs benchmark: {pct(alpha)}")
            else:
                lines.append(f"- Alfa vs benchmark: {pct(alpha)}")

    # TWR / MWR (solo si hay aportaciones)
    if req.twr is not None or req.mwr is not None:
        lines.append("")
        if locale == "en":
            lines.append("**Flow-adjusted returns (contribution schedule applied):**")
        elif locale == "gl":
            lines.append("**Rendibilidade axustada por fluxos (con aportacións periódicas):**")
        else:
            lines.append("**Rentabilidad ajustada por flujos (con aportaciones periódicas):**")

        if req.twr is not None:
            lines.append(f"- TWR (Time-Weighted Return): {pct(req.twr)}")
        if req.mwr is not None:
            lines.append(f"- MWR / TIR (Money-Weighted Return): {pct(req.mwr)}")

    # Flujos de capital
    if req.total_contributed is not None and req.total_contributed > 0:
        lines.append("")
        if locale == "en":
            lines.append("**Capital flows:**")
            lines.append(f"- Total contributed: {req.total_contributed:,.0f} €")
            if req.total_withdrawn is not None and req.total_withdrawn > 0:
                lines.append(f"- Total withdrawn: {req.total_withdrawn:,.0f} €")
            if req.tax_impact_from_withdrawals is not None and req.tax_impact_from_withdrawals > 0:
                lines.append(f"- Tax impact from withdrawals: {req.tax_impact_from_withdrawals:,.0f} €")
        elif locale == "gl":
            lines.append("**Fluxos de capital:**")
            lines.append(f"- Total aportado: {req.total_contributed:,.0f} €")
            if req.total_withdrawn is not None and req.total_withdrawn > 0:
                lines.append(f"- Total retirado: {req.total_withdrawn:,.0f} €")
            if req.tax_impact_from_withdrawals is not None and req.tax_impact_from_withdrawals > 0:
                lines.append(f"- Impacto fiscal retiradas: {req.tax_impact_from_withdrawals:,.0f} €")
        else:
            lines.append("**Flujos de capital:**")
            lines.append(f"- Total aportado: {req.total_contributed:,.0f} €")
            if req.total_withdrawn is not None and req.total_withdrawn > 0:
                lines.append(f"- Total retirado: {req.total_withdrawn:,.0f} €")
            if req.tax_impact_from_withdrawals is not None and req.tax_impact_from_withdrawals > 0:
                lines.append(f"- Impacto fiscal retiradas: {req.tax_impact_from_withdrawals:,.0f} €")

    return "\n".join(lines)


# =========================================================================== #
# Validación de coherencia de métricas (antes de reservar cuota)               #
# =========================================================================== #

_ALPHA_MAX_ABS     = 5.0    # |alpha| > 500 pp es un valor imposible/roto
_CAGR_TOLERANCE_PP = 0.05   # 5 puntos porcentuales


def _validate_metrics_consistency(req: BacktestAnalysisRequest) -> List[str]:
    """
    Comprueba invariantes básicos de las métricas del backtest ANTES de
    reservar cuota diaria y llamar a la API de pago de Groq -- un payload
    con métricas rotas (p.ej. alpha desbordado por un denominador
    incompatible, cagr incoherente con total_return, una TIR que no
    converge) no debería consumir cuota ni generar un análisis en lenguaje
    natural sobre números sin sentido.

    Devuelve la lista de comprobaciones que fallaron (vacía si todo OK).
    """
    checks: List[str] = []

    # 1) |alpha| > 5 (500 puntos porcentuales). Un valor así solo puede
    #    venir de un denominador incompatible entre estrategia y benchmark
    #    (ver B2 en plan_backtest.md) o de datos corruptos -- nunca de una
    #    estrategia real, por optimista o pésima que sea.
    if req.benchmark_total_return is not None:
        alpha = req.total_return - req.benchmark_total_return
        if abs(alpha) > _ALPHA_MAX_ABS:
            checks.append(
                f"alpha={alpha:.4f} supera el máximo admitido (±{_ALPHA_MAX_ABS})"
            )

    # 2) Sin aportaciones periódicas: cagr debe ser coherente con
    #    total_return y la duración del período (tolerancia 5 pp). Con
    #    aportaciones, total_return y cagr no siguen la relación simple
    #    (1+cagr)**años -- dependen del calendario de flujos (ver TWR/MWR)
    #    -- así que el check se omite en ese caso.
    has_contributions = req.total_contributed is not None and req.total_contributed > 0
    if not has_contributions:
        try:
            start = date.fromisoformat(req.start_date)
            end   = date.fromisoformat(req.end_date)
            years = (end - start).days / 365.25
        except ValueError:
            years = 0.0
        if years > 0:
            implied_total_return = (1.0 + req.cagr) ** years - 1.0
            if abs(implied_total_return - req.total_return) > _CAGR_TOLERANCE_PP:
                checks.append(
                    f"cagr={req.cagr:.4f} implica total_return≈{implied_total_return:.4f} "
                    f"en {years:.2f} años, pero total_return={req.total_return:.4f} "
                    f"(tolerancia ±{_CAGR_TOLERANCE_PP})"
                )

    # 3) mwr no finito (NaN/Inf) -- una TIR que no converge no debería
    #    describirse en lenguaje natural como si fuera un número real.
    if req.mwr is not None and not math.isfinite(req.mwr):
        checks.append(f"mwr no es finito: {req.mwr!r}")

    return checks


# =========================================================================== #
# POST /analysis/backtest-summary                                               #
# =========================================================================== #


@router.post(
    "/backtest-summary",
    response_model=BacktestAnalysisResponse,
    summary="Análisis de backtest con IA",
    description=(
        "Genera un análisis en lenguaje natural de los resultados de un backtest "
        "usando la API de Groq (openai/gpt-oss-20b). "
        "Requiere la variable de entorno `GROQ_API_KEY`."
    ),
    responses={
        429: {"description": "Cuota diaria agotada (reason='daily_quota_exceeded')."},
    },
)
async def analyze_backtest(
    req: BacktestAnalysisRequest,
    current_user: dict = Depends(get_verified_user),
) -> BacktestAnalysisResponse:
    """
    Analiza los resultados del backtest usando Groq LLM.

    - Requiere GROQ_API_KEY en el entorno.
    - Soporta locales 'es' (español), 'en' (inglés) y 'gl' (galego).
    - Devuelve un análisis de ~200-300 palabras en texto libre.
    - Orden: auth (Depends) -> validación de coherencia de métricas ->
      cuota diaria -> ejecución. La validación va ANTES de reservar cuota:
      un payload con métricas rotas no debe consumir cuota ni llegar a
      llamar a Groq. Sin hueco de concurrencia (a diferencia de POST
      /backtest/run) — este endpoint solo hace una llamada de red a Groq,
      no ejecuta BacktestEngine.
    """
    checks = _validate_metrics_consistency(req)
    if checks:
        raise HTTPException(
            status_code=422,
            detail={"error": "inconsistent_metrics", "checks": checks},
        )

    if not _reserve_quota(current_user["id"], _QUOTA_ENDPOINT_KEY, AI_ANALYSIS_DAILY_LIMIT):
        retry_after = seconds_until_midnight_utc()
        raise HTTPException(
            status_code=429,
            headers={"Retry-After": str(retry_after)},
            detail={
                "error": "rate_limit_exceeded",
                "reason": "daily_quota_exceeded",
                "endpoint": _QUOTA_ENDPOINT_KEY,
                "limit": AI_ANALYSIS_DAILY_LIMIT,
                "retry_after_sec": retry_after,
            },
        )

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY no configurada en el servidor. El análisis IA no está disponible.",
        )

    locale = req.locale if req.locale in _SYSTEM_PROMPTS else "es"
    system_prompt = _SYSTEM_PROMPTS[locale]
    user_prompt   = _build_user_prompt(req)

    payload = {
        "model": _GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        "max_tokens":  800,
        "temperature": 0.4,
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type":  "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(_GROQ_URL, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
    except httpx.TimeoutException:
        logger.error("Groq API timeout al analizar backtest")
        raise HTTPException(status_code=504, detail="La API de IA no respondió a tiempo. Inténtalo de nuevo.")
    except httpx.HTTPStatusError as exc:
        logger.error("Groq API error %s: %s", exc.response.status_code, exc.response.text[:300])
        raise HTTPException(
            status_code=502,
            detail=f"Error de la API de IA ({exc.response.status_code}). Inténtalo de nuevo.",
        )
    except Exception as exc:
        logger.exception("Error inesperado al llamar a Groq: %s", exc)
        raise HTTPException(status_code=500, detail="Error interno al generar el análisis.")

    try:
        summary = data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError) as exc:
        logger.error("Respuesta inesperada de Groq: %s", data)
        raise HTTPException(status_code=502, detail="Respuesta inesperada de la API de IA.")

    return BacktestAnalysisResponse(
        summary=summary,
        model_used=_GROQ_MODEL,
        locale=locale,
    )
