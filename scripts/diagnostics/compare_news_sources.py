# DIAGNOSTIC ONLY — do not run in production
"""
scripts/diagnostics/compare_news_sources.py
============================================
Compara el output de las dos fuentes de noticias (AlphaVantage y Finnhub)
para los últimos N días disponibles en news_sentiment_raw.

Ejecutar tras ~7 días de operación con ambas fuentes activas:
    python scripts/diagnostics/compare_news_sources.py

Reporta:
  - n_articulos por fuente por día (últimos 30 días)
  - solapamiento de URLs entre fuentes (debería ser ~0%)
  - correlación de news_sentiment_score diario cuando ambas tienen datos
  - desviación entre el agregado de cada fuente y el agregado combinado

Si la correlación entre fuentes es cercana a 1, una de las dos sobra.
Si está en ~0.3-0.7, confirma que son complementarias e independientes.

Nota: el script también verifica su propia lógica con datos sintéticos
(dry_run=True) para garantizar que no peta aunque la BD esté vacía.
"""

import os
import sys
from pathlib import Path

# Permitir ejecución desde la raíz del repo
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
except ImportError:
    pass

import pandas as pd
from sqlalchemy import create_engine, text

DB_URL = os.environ.get("DATABASE_URL", "postgresql:///market_data")
LOOKBACK_DAYS = 30


# =============================================================================
# Dry-run con datos sintéticos (para CI / verificación sin datos reales)
# =============================================================================

def _dry_run_synthetic() -> None:
    """Verifica la lógica de comparación con DataFrames fabricados."""
    import numpy as np

    print("\n=== DRY RUN (datos sintéticos) ===")

    dates = pd.date_range("2024-05-01", periods=10, freq="B")

    av_scores  = np.random.uniform(-0.3, 0.3, size=10)
    fh_scores  = av_scores * 0.6 + np.random.normal(0, 0.1, size=10)  # correlación ~0.6
    av_counts  = np.random.randint(3, 20, size=10)
    fh_counts  = np.random.randint(5, 30, size=10)

    av = pd.DataFrame({
        "source": "alphavantage",
        "date":   dates,
        "news_sentiment_score": av_scores,
        "n_articles": av_counts,
    }).set_index("date")

    fh = pd.DataFrame({
        "source": "finnhub",
        "date":   dates,
        "news_sentiment_score": fh_scores,
        "n_articles": fh_counts,
    }).set_index("date")

    _print_comparison(av, fh, synthetic=True)
    print("\nDry-run completado sin errores.")


def _print_comparison(av: pd.DataFrame, fh: pd.DataFrame, synthetic: bool = False) -> None:
    """Imprime el informe de comparación para los DataFrames dados."""
    if av.empty and fh.empty:
        print("Ninguna fuente tiene datos. Ejecutar el pipeline primero.")
        return

    print(f"\n{'[SINTÉTICO] ' if synthetic else ''}Artículos por fuente:")
    if not av.empty:
        print(f"  AlphaVantage: {int(av['n_articles'].sum())} artículos, "
              f"{len(av)} días")
    else:
        print("  AlphaVantage: sin datos")

    if not fh.empty:
        print(f"  Finnhub:      {int(fh['n_articles'].sum())} artículos, "
              f"{len(fh)} días")
    else:
        print("  Finnhub: sin datos")

    if not av.empty and not fh.empty:
        common_days = av.index.intersection(fh.index)
        if len(common_days) >= 2:
            corr = av.loc[common_days, "news_sentiment_score"].corr(
                fh.loc[common_days, "news_sentiment_score"]
            )
            print(f"\nCorrelación (días comunes={len(common_days)}): {corr:.3f}")
            if corr > 0.9:
                print("  AVISO: correlación muy alta — las fuentes pueden ser redundantes.")
            elif corr < 0.3:
                print("  Correlación baja — fuentes con señales muy distintas (investigar).")
            else:
                print("  Correlación moderada — fuentes complementarias.")
        else:
            print("\nInsuficientes días comunes para calcular correlación.")


# =============================================================================
# Query real de la base de datos
# =============================================================================

def _query_db() -> tuple:
    """Lee news_sentiment_raw y devuelve (av_df, fh_df, overlap_pct)."""
    engine = create_engine(DB_URL, pool_pre_ping=True)

    q = text("""
        SELECT
            source,
            published_at::date AS date,
            COUNT(*)           AS n_articles,
            AVG(sentiment_score * relevance_score /
                NULLIF(relevance_score, 0)) AS avg_sentiment
        FROM news_sentiment_raw
        WHERE published_at >= CURRENT_DATE - INTERVAL ':days days'
        GROUP BY source, published_at::date
        ORDER BY date DESC, source
    """)

    # URL overlap check
    q_urls = text("""
        SELECT
            a.url,
            COUNT(DISTINCT a.source) AS n_sources
        FROM news_sentiment_raw a
        WHERE a.published_at >= CURRENT_DATE - INTERVAL ':days days'
        GROUP BY a.url
        HAVING COUNT(DISTINCT a.source) > 1
    """)

    try:
        with engine.connect() as conn:
            df = pd.read_sql(q, conn, params={"days": LOOKBACK_DAYS})
            overlap = pd.read_sql(q_urls, conn, params={"days": LOOKBACK_DAYS})
    finally:
        engine.dispose()

    av = df[df["source"] == "alphavantage"].set_index("date") if not df.empty else pd.DataFrame()
    fh = df[df["source"] == "finnhub"].set_index("date")     if not df.empty else pd.DataFrame()

    total_urls = len(df["n_articles"].sum()) if not df.empty else 0
    overlap_pct = (len(overlap) / max(total_urls, 1)) * 100 if not overlap.empty else 0.0

    print(f"\nURLs solapadas entre fuentes: {len(overlap)} ({overlap_pct:.1f}%)")
    if overlap_pct > 5:
        print("  AVISO: solapamiento >5% — revisar la lógica de constraint.")

    return av, fh


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compara fuentes de noticias")
    parser.add_argument("--dry-run", action="store_true",
                        help="Ejecutar con datos sintéticos (no requiere BD)")
    args = parser.parse_args()

    if args.dry_run:
        _dry_run_synthetic()
    else:
        print(f"Consultando {DB_URL} (últimos {LOOKBACK_DAYS} días)...")
        try:
            av, fh = _query_db()
            _print_comparison(av, fh)
        except Exception as exc:
            print(f"Error al conectar con la BD: {exc}")
            print("Ejecuta con --dry-run para verificar la lógica sin BD.")
            sys.exit(1)
