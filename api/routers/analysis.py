"""
api/routers/analysis.py
========================
Endpoint de análisis de resultados de backtest mediante LLM (Groq).

ENDPOINT:
  POST /api/v1/analysis/backtest-summary
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import httpx
from fastapi import APIRouter, HTTPException

from api.schemas import BacktestAnalysisRequest, BacktestAnalysisResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Analysis"])

_GROQ_URL   = "https://api.groq.com/openai/v1/chat/completions"
_GROQ_MODEL = "llama-3.3-70b-versatile"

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
# POST /analysis/backtest-summary                                               #
# =========================================================================== #


@router.post(
    "/backtest-summary",
    response_model=BacktestAnalysisResponse,
    summary="Análisis de backtest con IA",
    description=(
        "Genera un análisis en lenguaje natural de los resultados de un backtest "
        "usando la API de Groq (llama-3.3-70b-versatile). "
        "Requiere la variable de entorno `GROQ_API_KEY`."
    ),
)
async def analyze_backtest(req: BacktestAnalysisRequest) -> BacktestAnalysisResponse:
    """
    Analiza los resultados del backtest usando Groq LLM.

    - Requiere GROQ_API_KEY en el entorno.
    - Soporta locales 'es' (español), 'en' (inglés) y 'gl' (galego).
    - Devuelve un análisis de ~200-300 palabras en texto libre.
    """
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
