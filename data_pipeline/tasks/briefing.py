"""
data_pipeline/tasks/briefing.py
================================
Lógica reutilizable de generación y cacheo del briefing diario.

Sin dependencias de FastAPI ni api.*. Los errores HTTP (HTTPException)
quedan en api/routers/data.py. Este módulo lanza excepciones Python
estándar que la capa HTTP traduce.

Excepciones que puede lanzar build_briefing_from_headlines:
  - httpx.HTTPStatusError  → el endpoint lo convierte en HTTP 503
  - Cualquier otra         → el endpoint lo convierte en HTTP 500

Excepción que lanza fetch_news_for_briefing:
  - LookupError            → el endpoint lo convierte en HTTP 404
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional, Tuple

import httpx
import pandas as pd
from sqlalchemy import text as _sa_text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)

# ── Constantes Groq ───────────────────────────────────────────────────────────

GROQ_URL   = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.3-70b-versatile"

_LOCALE_SYSTEM_PROMPTS: dict[str, str] = {
    "es": "Eres un analista financiero experto. Redacta el briefing en español.",
    "en": "You are an expert financial analyst. Write the briefing in English.",
    "gl": "Es un analista financeiro experto. Redacta o briefing en galego.",
}

_LOCALE_USER_INSTRUCTIONS: dict[str, str] = {
    "es": "Redacta un briefing de mercado de 2-3 frases en español. Solo devuelve el texto del briefing, sin cabeceras ni listas.",
    "en": "Write a 2-3 sentence market briefing in English. Return only the briefing text, no headings or bullet points.",
    "gl": "Redacta un briefing de mercado de 2-3 frases en galego. Devolve só o texto do briefing, sen cabeceiras nin listas.",
}


# ── Utilidades ────────────────────────────────────────────────────────────────

def sentiment_label(score: float) -> str:
    if score >= 0.15:
        return "positive"
    if score <= -0.15:
        return "negative"
    return "neutral"


# ── Tipo de retorno (sin dependencias de FastAPI/api) ─────────────────────────

@dataclass
class BriefingResult:
    """Resultado de la generación de un briefing."""
    content: str
    sentiment_summary: str
    highlights: List[str] = field(default_factory=list)
    generated_at: str = ""  # ISO 8601


# ── Acceso a BD ───────────────────────────────────────────────────────────────

_NEWS_QUERY = """
    WITH recent AS (
        SELECT title, sentiment_score, published_at, url, relevance_score
        FROM public.news_sentiment_raw
        WHERE market_ticker = %(ticker)s
        ORDER BY published_at DESC
        LIMIT 200
    ),
    deduped AS (
        SELECT DISTINCT ON (url)
            title, sentiment_score, published_at
        FROM recent
        ORDER BY url, relevance_score DESC, published_at DESC
    )
    SELECT title, sentiment_score
    FROM deduped
    ORDER BY published_at DESC
    LIMIT 8
"""


def fetch_news_for_briefing(engine: Engine, ticker: str) -> Tuple[List[str], float]:
    """Lee noticias de news_sentiment_raw para el briefing.

    Returns
    -------
    (headlines, avg_score)

    Raises
    ------
    LookupError
        Si no hay noticias para el ticker (→ HTTP 404 en el endpoint).
    Cualquier excepción de SQLAlchemy/DB
        Si la consulta falla (→ HTTP 500 en el endpoint).
    """
    df = pd.read_sql(_NEWS_QUERY, con=engine, params={"ticker": ticker})
    if df.empty:
        raise LookupError(f"No hay noticias para ticker='{ticker}'.")
    return df["title"].tolist(), float(df["sentiment_score"].mean())


def read_cached_briefing(
    engine: Engine,
    briefing_date: str,
    ticker: str,
    locale: str,
) -> Optional[BriefingResult]:
    """Devuelve el BriefingResult cacheado para la clave dada, o None si no existe.

    Raises
    ------
    Cualquier excepción de SQLAlchemy/DB si la consulta falla.
    """
    cache_row = pd.read_sql(
        """
        SELECT content, sentiment_summary, highlights, generated_at
        FROM public.daily_briefing
        WHERE briefing_date = %(date)s
          AND ticker        = %(ticker)s
          AND locale        = %(locale)s
        LIMIT 1
        """,
        con=engine,
        params={"date": briefing_date, "ticker": ticker, "locale": locale},
    )
    if cache_row.empty:
        return None
    row = cache_row.iloc[0]
    highlights_raw = row["highlights"]
    if isinstance(highlights_raw, str):
        highlights_raw = json.loads(highlights_raw)
    return BriefingResult(
        content=str(row["content"]),
        sentiment_summary=str(row["sentiment_summary"]),
        highlights=list(highlights_raw) if highlights_raw else [],
        generated_at=(
            row["generated_at"].isoformat()
            if hasattr(row["generated_at"], "isoformat")
            else str(row["generated_at"])
        ),
    )


def write_briefing_cache(
    engine: Engine,
    briefing_date: str,
    ticker: str,
    locale: str,
    result: BriefingResult,
) -> None:
    """INSERT ON CONFLICT (briefing_date, ticker, locale) DO NOTHING en daily_briefing.

    Raises
    ------
    Cualquier excepción de SQLAlchemy/DB si la escritura falla.
    """
    with engine.begin() as conn:
        conn.execute(
            _sa_text("""
                INSERT INTO public.daily_briefing
                    (briefing_date, ticker, locale, content, sentiment_summary, highlights, generated_at)
                VALUES
                    (:date, :ticker, :locale, :content, :sentiment_summary,
                     CAST(:highlights AS jsonb), :generated_at)
                ON CONFLICT (briefing_date, ticker, locale) DO NOTHING
            """),
            {
                "date":              briefing_date,
                "ticker":            ticker,
                "locale":            locale,
                "content":           result.content,
                "sentiment_summary": result.sentiment_summary,
                "highlights":        json.dumps(result.highlights or []),
                "generated_at":      result.generated_at,
            },
        )


# ── Generación vía Groq ───────────────────────────────────────────────────────

def build_briefing_from_headlines(
    ticker: str,
    headlines: List[str],
    avg_score: float,
    locale: str = "es",
) -> BriefingResult:
    """Llama a Groq y construye un BriefingResult. Sin FastAPI.

    Parameters
    ----------
    ticker:
        Símbolo del activo.
    headlines:
        Lista de titulares (hasta 8 se envían al LLM).
    avg_score:
        Score medio de sentimiento de las noticias.
    locale:
        Código de idioma: 'es' | 'en' | 'gl'.

    Raises
    ------
    httpx.HTTPStatusError
        Si Groq responde con un error HTTP (→ HTTP 503 en el endpoint).
    Cualquier otra excepción
        Error de red, parsing, etc. (→ HTTP 500 en el endpoint).
    """
    api_key = os.getenv("GROQ_API_KEY", "")
    system_prompt = _LOCALE_SYSTEM_PROMPTS.get(locale, _LOCALE_SYSTEM_PROMPTS["es"])
    instruction   = _LOCALE_USER_INSTRUCTIONS.get(locale, _LOCALE_USER_INSTRUCTIONS["es"])
    user_prompt = (
        f"Tienes los siguientes titulares recientes sobre {ticker}:\n"
        + "\n".join(f"- {h}" for h in headlines[:8])
        + f"\n\n{instruction}"
    )
    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        "max_tokens": 250,
        "temperature": 0.4,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=20) as client:
        resp = client.post(GROQ_URL, json=payload, headers=headers)
    resp.raise_for_status()
    text = resp.json()["choices"][0]["message"]["content"].strip()
    return BriefingResult(
        content=text,
        sentiment_summary=sentiment_label(avg_score),
        highlights=headlines[:3],
        generated_at=datetime.now(timezone.utc).isoformat(),
    )
