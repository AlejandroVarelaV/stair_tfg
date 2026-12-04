"""
data_pipeline/flows/daily_pipeline.py
========================================
Flow principal del pipeline diario de datos financieros.

Secuencia de pasos
------------------
  0.  Cargar configuración (settings.yaml + env vars).
  1.  Obtener tickers activos de la BD.
  2.  Obtener last_dates por ticker.
  3.  Fetch de precios (AlphaVantage / yfinance).
  4.  Fetch de datos macroeconómicos (FRED).
  4.5 Fetch de sentimiento (VIX + noticias AlphaVantage).  ← NUEVO
  5.  Validar datos crudos.
  6.  Calcular spreads de tipos.
  7.  Generar features técnicas (volatilidad, momentum, retornos).
  7.6 Merge de sentimiento en featured_data.               ← NUEVO
  8.  Validación cruzada de fuentes.
  9.  Persistir en market_features (UPSERT).
  10. Registrar run en pipeline_runs.
  11. Pre-generar briefings LLM (best-effort, 3 locales × tickers).
"""

from __future__ import annotations

import logging
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import yaml
from prefect import flow, get_run_logger

# ── Tasks del pipeline ────────────────────────────────────────────────────────
from data_pipeline.tasks.ingestion import (
    fetch_market_data,
    fetch_macro_data,
    fetch_rolling_context,
    get_last_date_from_db,
    compute_yield_spread,
)
from data_pipeline.tasks.features import generate_features
from data_pipeline.tasks.storage import log_pipeline_run, store_in_db
from data_pipeline.tasks.cross_validation import cross_validate_prices
from data_pipeline.tasks.sentiment import (
    fetch_news_sentiment,
    fetch_vix_data,
    merge_news_sources,
    merge_sentiment,
)
from data_pipeline.tasks.finnhub_news import fetch_finnhub_news
from data_pipeline.tasks.validation import validate_raw_data, ValidationError
from data_pipeline.tasks.gdelt_news import fetch_gdelt_news
from data_pipeline.tasks.macro_features import (
    compute_vix_features,
    compute_macro_features,
)
from data_pipeline.tasks.advanced_sentiment import (
    fetch_epu_data,
    merge_epu_into_featured,
    compute_fear_greed_proxy,
)
from data_pipeline.tasks.lm_sentiment import merge_lm_sentiment_into_featured
from data_pipeline.tasks.constituents import update_sp500_constituents
from data_pipeline.tasks.briefing import (
    fetch_news_for_briefing,
    build_briefing_from_headlines,
    write_briefing_cache,
)
from sqlalchemy import create_engine

# ── Logger de fichero (fuera de Prefect, para diagnóstico local) ──────────────
file_logger = logging.getLogger("daily_pipeline.file")
logger      = logging.getLogger(__name__)

# Nº de días que se reprocesan en cada corrida además del día nuevo, aunque ya
# tengan fila en BD (el UPSERT de storage.py los sobrescribe sin duplicar).
# Existe por dos motivos que solo se manifiestan con lotes de un día (cron
# diario desde 2026-06-29):
#   (a) FRED publica VIXCLS / yield_spread_10y3m con 1-2 sesiones de retraso.
#       Con fetch_start = last_date + 1 día, la ventana de un solo día cae en
#       un valor aún no publicado, sale vacía, y como fetch_start ya avanzó
#       nadie vuelve a pedir ese día — queda NaN para siempre.
#   (b) target_direction = shift(-1) sobre log_return (features.py). La
#       última fila de cada lote nace en NaN porque su t+1 no existe todavía;
#       con lotes de un día, esa fila nunca se re-visita para rellenarla.
# Reprocesar los últimos N días le da a ambos una segunda oportunidad: la fila
# de ayer se vuelve a tocar hoy, cuando FRED ya publicó y ya existe la fila
# t+1 para calcular su target_direction.
INGEST_LOOKBACK_DAYS = 7


# =============================================================================
# Helpers
# =============================================================================

_BRIEFING_LOCALES = ("es", "en", "gl")


def _generate_briefings(
    db_url: str,
    tickers: List[str],
    today_iso: str,
    log,
) -> tuple[int, int]:
    """Pre-genera briefings LLM para todos los locales de cada ticker.

    Nunca lanza excepciones — todos los fallos se registran como WARNING.
    Returns (generated, skipped).
    """
    total = len(tickers) * len(_BRIEFING_LOCALES)
    try:
        engine = create_engine(db_url, pool_pre_ping=True)
    except Exception as exc:
        log.warning("Paso 11: no se pudo crear engine (%s). Todos saltados.", exc)
        return 0, total

    generated = 0
    skipped = 0
    try:
        for ticker in tickers:
            for locale in _BRIEFING_LOCALES:
                try:
                    headlines, avg_score = fetch_news_for_briefing(engine, ticker)
                    result = build_briefing_from_headlines(ticker, headlines, avg_score, locale)
                    write_briefing_cache(engine, today_iso, ticker, locale, result)
                    generated += 1
                except Exception as exc:
                    log.warning(
                        "Paso 11: briefing saltado | ticker=%s locale=%s motivo=%s",
                        ticker, locale, exc,
                    )
                    skipped += 1
    finally:
        engine.dispose()

    return generated, skipped


def _load_config(path: str = "data_pipeline/config/settings.yaml") -> dict:
    """Carga settings.yaml y devuelve el dict de configuración."""
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# =============================================================================
# Flow principal
# =============================================================================

@flow(name="daily_pipeline", retries=0)
def daily_pipeline(
    db_url: str,
    start_fallback: str = "2000-01-01",
    dry_run: bool = False,
) -> None:
    """Ejecuta el pipeline diario completo de ingesta y feature engineering.

    Parameters
    ----------
    db_url:
        SQLAlchemy connection URL de la base de datos de destino.
    start_fallback:
        Fecha ISO usada como inicio cuando no hay datos previos en BD.
    dry_run:
        Si ``True``, ejecuta todos los pasos excepto la escritura en BD.
        Útil para verificar la configuración sin efectos secundarios.
    """
    prefect_logger = get_run_logger()

    # ══ 0. Cargar configuración ═══════════════════════════════════════════
    config            = _load_config()
    sentiment_cfg     = config.get("sentiment", {})
    sentiment_enabled = sentiment_cfg.get("enabled", False)
    component_tickers: List[str] = sentiment_cfg.get("component_tickers", [])

    prefect_logger.info(
        "Pipeline iniciado | dry_run=%s | sentiment_enabled=%s",
        dry_run, sentiment_enabled,
    )

    # ── Variables de estado (mutables a lo largo del flow) ─────────────────
    active_tickers: List[str]              = []
    last_dates: Dict[str, Optional[date]]  = {}
    last_dates_true: Dict[str, Optional[date]] = {}
    raw_data: Dict[str, pd.DataFrame]      = {}
    rolling_context: Dict[str, pd.DataFrame] = {}
    featured_data: Dict[str, pd.DataFrame] = {}
    vix_data:  pd.DataFrame                = pd.DataFrame()
    news_data: pd.DataFrame                = pd.DataFrame()
    epu_data:  pd.DataFrame                = pd.DataFrame()

    feat_cfg = config.get("features", {})
    windows: List[int] = sorted(set(
        feat_cfg.get("volatility_windows", [5, 10, 21, 63]) +
        feat_cfg.get("momentum_windows",   [5, 10, 21, 63, 126, 252])
    ))

    try:
        # ══ 1. Obtener tickers activos ════════════════════════════════════
        # active_tickers = get_active_tickers(db_url=db_url)
        # (stub: en producción se llama a la tarea correspondiente)
        active_tickers = ["SPY"]  # placeholder

        # ══ 2. Obtener last_dates por ticker ══════════════════════════════
        last_dates_true = get_last_date_from_db(
            db_url=db_url,
            tickers=active_tickers,
            start_date_fallback=start_fallback,
        )

        # Ventana de solapamiento (ver INGEST_LOOKBACK_DAYS arriba): todos los
        # fetchers de este flow (precios, FRED, VIX, noticias) reciben este
        # last_dates recortado hacia atrás, no last_dates_true. Así se
        # benefician todos desde un único punto sin tocar cada fetcher.
        # last_dates_true se conserva solo para el log de auditoría del
        # Paso 10 (pipeline_runs), que debe reflejar el estado real de la BD
        # antes de esta corrida, no la ventana ampliada de reprocesado.
        last_dates: Dict[str, Optional[date]] = {
            ticker: (d - timedelta(days=INGEST_LOOKBACK_DAYS)) if d is not None else None
            for ticker, d in last_dates_true.items()
        }

        # ══ 3. Fetch de precios ═══════════════════════════════════════════
        rolling_context = fetch_rolling_context(
            db_url=db_url,
            tickers=active_tickers,
            max_window=max(windows),
        )
        raw_data = fetch_market_data(
            tickers=active_tickers,
            last_dates=last_dates,
            rolling_context=rolling_context,
            start_date_fallback=start_fallback,
        )
        prefect_logger.info(
            "Paso 3: fetch_market_data OK | tickers=%s",
            list(raw_data.keys()),
        )

        # ══ 3.5 Actualizar top holdings del ETF ══════════════════════════════
        try:
            n_constituents = update_sp500_constituents(db_url=db_url)
            prefect_logger.info(
                "Paso 3.5: update_sp500_constituents OK | rows=%d",
                n_constituents,
            )
        except Exception as exc:
            prefect_logger.warning(
                "Paso 3.5: update_sp500_constituents failed (%s). "
                "Pipeline continues without updating constituents.",
                exc,
            )

        # ══ 4. Fetch de datos macroeconómicos ════════════════════════════
        # No es crítico: si FRED no responde el pipeline continúa sin macro
        # (yield_spread_10y3m se calcula más abajo, en Paso 7.8.5).
        macro_data: pd.DataFrame = pd.DataFrame()
        try:
            # El default de .get() solo se alcanza si settings.yaml no
            # define data_sources.fred.series — no debería ocurrir en un
            # despliegue normal, pero si el YAML cambia sin querer este
            # fallback debe seguir pidiendo las MISMAS series diarias que
            # el YAML (DGS10/DGS3MO), nunca TB3MS (mensual — ver comentario
            # en settings.yaml sobre por qué una serie mensual deja
            # rate_3m en NULL con la ventana de fetch de 2-3 días del cron).
            fred_series = (
                config.get("data_sources", {})
                      .get("fred", {})
                      .get("series", [
                          {"id": "DGS10",  "name": "rate_10y"},  # daily 10Y CMT
                          {"id": "DGS3MO", "name": "rate_3m"},   # daily 3M CMT (matches historical base)
                      ])
            )
            macro_data = fetch_macro_data(
                last_dates=last_dates,
                fred_series=fred_series,
                start_date_fallback=start_fallback,
            )
            # [N4] "OK" ya no es automático: si alguna serie volvió con 0
            # observaciones no-nulas (fetch_macro_data ya lo marcó como
            # WARNING internamente), Paso 4 no puede declararse OK sin más
            # — eso es exactamente el patrón que dejó yield_spread_10y3m
            # NULL en producción semanas sin que nadie lo viera en Telegram.
            empty_series = [
                col for col in macro_data.columns if macro_data[col].notna().sum() == 0
            ] if not macro_data.empty else []
            if empty_series:
                prefect_logger.warning(
                    "Paso 4: fetch_macro_data DEGRADADO | rows=%d | "
                    "series sin ninguna observación: %s",
                    len(macro_data), empty_series,
                )
            else:
                prefect_logger.info(
                    "Paso 4: fetch_macro_data OK | rows=%d",
                    len(macro_data),
                )
        except Exception as exc:
            prefect_logger.warning(
                "Paso 4: fetch_macro_data failed (%s). "
                "Pipeline continues without macro data.",
                exc,
            )
            file_logger.warning("FRED error: %s", exc, exc_info=True)

        # ══ 4.5 Fetch sentiment data (multi-fuente, fallos aislados) ═════════
        if sentiment_enabled:
            last_date_for_news: Optional[date] = (
                last_dates.get(active_tickers[0]) if active_tickers else None
            )
            market_ticker_for_news = active_tickers[0] if active_tickers else "SPY"
            fh_cfg = sentiment_cfg.get("finnhub", {})

            # VIX — best-effort
            try:
                vix_data = fetch_vix_data(
                    last_dates=last_dates,
                    start_date_fallback=start_fallback,
                )
                prefect_logger.info("Paso 4.5a: fetch_vix_data OK | rows=%d", len(vix_data))
            except Exception as exc:
                prefect_logger.warning("Paso 4.5a: fetch_vix_data failed (%s).", exc)
                vix_data = pd.DataFrame()

            # AlphaVantage news — best-effort, fallo no bloquea Finnhub
            av_news: pd.DataFrame = pd.DataFrame()
            try:
                av_news = fetch_news_sentiment(
                    market_ticker=market_ticker_for_news,
                    component_tickers=component_tickers,
                    last_date=last_date_for_news,
                    db_url=db_url,
                    max_av_requests=sentiment_cfg.get("max_av_requests", 1),
                    historical_mode=False,
                )
                prefect_logger.info(
                    "Paso 4.5b: fetch_news_sentiment (AV) OK | days=%d", len(av_news),
                )
            except Exception as exc:
                prefect_logger.warning(
                    "Paso 4.5b: fetch_news_sentiment (AV) failed (%s). "
                    "Continuing without AV news.", exc,
                )
                file_logger.warning("AV sentiment error: %s", exc, exc_info=True)

            # Finnhub news — best-effort, fallo no bloquea AV
            fh_news: pd.DataFrame = pd.DataFrame()
            if fh_cfg.get("enabled", True):
                try:
                    fh_news = fetch_finnhub_news(
                        market_ticker=market_ticker_for_news,
                        last_date=last_date_for_news,
                        db_url=db_url,
                        max_requests=fh_cfg.get("max_requests_per_run", 3),
                    )
                    prefect_logger.info(
                        "Paso 4.5c: fetch_finnhub_news OK | days=%d", len(fh_news),
                    )
                except Exception as exc:
                    prefect_logger.warning(
                        "Paso 4.5c: fetch_finnhub_news failed (%s). "
                        "Continuing without Finnhub news.", exc,
                    )
                    file_logger.warning("Finnhub sentiment error: %s", exc, exc_info=True)

            # GDELT — best-effort, fallo aislado
            gdelt_news: pd.DataFrame = pd.DataFrame()
            gdelt_cfg = sentiment_cfg.get("gdelt", {})
            if gdelt_cfg.get("enabled", True):
                try:
                    gdelt_lookback = gdelt_cfg.get("historical_lookback_days", 7)
                    gdelt_news = fetch_gdelt_news(
                        market_ticker=market_ticker_for_news,
                        start_date=date.today() - timedelta(days=gdelt_lookback),
                        end_date=date.today(),
                        db_url=db_url,
                        max_bytes_billed=gdelt_cfg.get("max_bytes_per_run", 50_000_000_000),
                    )
                    prefect_logger.info(
                        "Paso 4.5d: fetch_gdelt_news OK | days=%d", len(gdelt_news),
                    )
                except Exception as exc:
                    prefect_logger.warning(
                        "Paso 4.5d: fetch_gdelt_news FALLÓ — %s. Continúa sin GDELT.", exc,
                    )
                    file_logger.warning("GDELT sentiment error: %s", exc, exc_info=True)

            # Combinar las tres fuentes
            news_data = merge_news_sources(av_news, fh_news, gdelt_news)
            prefect_logger.info(
                "Paso 4.5: news_combined | days=%d, total_articles=%s",
                len(news_data),
                int(news_data["news_article_count"].sum()) if not news_data.empty else 0,
            )

        # ══ 4.6 Fetch EPU (Economic Policy Uncertainty) ══════════════════
        # Best-effort: si la descarga falla, epu_data queda vacío y
        # epu_normalized será NULL en todas las filas de ese run.
        try:
            epu_data = fetch_epu_data()
            prefect_logger.info(
                "Paso 4.6: fetch_epu_data OK | rows=%d",
                len(epu_data),
            )
        except Exception as exc:
            prefect_logger.warning(
                "Paso 4.6: fetch_epu_data failed (%s). "
                "epu_normalized será NULL en este run.",
                exc,
            )
            epu_data = pd.DataFrame()

        # ══ 5. Validar datos crudos ══════════════════════════════════════
        prefect_logger.info("Paso 5: validate_raw_data")
        validation_report = validate_raw_data(raw_data, macro_data, config)
        prefect_logger.info(
            "Paso 5: validate_raw_data OK | %s",
            {k: v.get("status") for k, v in validation_report.items()},
        )

        # ══ 6. (marcador) spreads calculados en Paso 7.8.5 tras featured_data ═
        # compute_yield_spread requiere featured_data (listo en Paso 7); se ejecuta
        # justo después de compute_macro_features para agrupar features macro.

        # ══ 7. Generar features técnicas ═════════════════════════════════
        # generate_features espera DatetimeIndex; fetch_market_data devuelve
        # 'date' como columna → convertimos antes de llamar.
        indexed_raw: Dict[str, pd.DataFrame] = {}
        for t, df in raw_data.items():
            if not df.empty and "date" in df.columns:
                df2 = df.copy()
                df2["date"] = pd.to_datetime(df2["date"])
                indexed_raw[t] = df2.set_index("date")
            else:
                indexed_raw[t] = df

        featured_data = generate_features(
            clean_market_data=indexed_raw,
            rolling_context=rolling_context,
            windows=windows,
        )
        prefect_logger.info(
            "Paso 7: generate_features OK | tickers=%d",
            len(featured_data),
        )

        # ══ 7.6 Merge sentiment ═══════════════════════════════════════════
        if sentiment_enabled and (not vix_data.empty or not news_data.empty):
            featured_data = merge_sentiment(
                featured_data=featured_data,
                vix_data=vix_data,
                news_data=news_data,
                db_url=db_url,
            )
            prefect_logger.info("Paso 7.6: merge_sentiment OK")

        # ══ 7.7 VIX-derived features (requires vix_close from merge_sentiment) ═
        # Graceful degradation: if vix_close absent (sentiment disabled), skip.
        try:
            featured_data = compute_vix_features(
                featured_data=featured_data,
                db_url=db_url,
            )
            prefect_logger.info("Paso 7.7: compute_vix_features OK")
        except Exception as exc:
            prefect_logger.warning(
                "Paso 7.7: compute_vix_features failed (%s). "
                "VIX-derived features will be NULL.",
                exc,
            )

        # ══ 7.8 Macro features (FEDFUNDS, TLT, GLD) ══════════════════════
        try:
            featured_data = compute_macro_features(featured_data=featured_data)
            prefect_logger.info("Paso 7.8: compute_macro_features OK")
        except Exception as exc:
            prefect_logger.warning(
                "Paso 7.8: compute_macro_features failed (%s). "
                "Macro features will be NULL.",
                exc,
            )

        # ══ 7.8.5 Yield spread (PIT-04 fix — sustituye Paso 6 stub) ═════
        # Formula: rate_10y − rate_3m (DGS10 − DGS3MO), forward-filled a diario.
        # No-op si macro_data está vacío (FRED no disponible en este run).
        try:
            featured_data = compute_yield_spread(
                macro_data=macro_data,
                featured_data=featured_data,
            )
            prefect_logger.info("Paso 7.8.5: compute_yield_spread OK")
        except Exception as exc:
            prefect_logger.warning(
                "Paso 7.8.5: compute_yield_spread failed (%s). "
                "yield_spread_10y3m no se actualizará en este run.",
                exc,
            )

        # ══ 7.9 Advanced sentiment (EPU + Fear & Greed proxy) ════════════
        # EPU: merge del z-score mensual forward-filled a daily.
        # Fear & Greed: proxy propio [0,1] calculado desde VIX + momentum.
        # Ambos son best-effort: NULL si los datos no están disponibles.
        try:
            featured_data = merge_epu_into_featured(
                featured_data=featured_data,
                epu_data=epu_data,
            )
            prefect_logger.info("Paso 7.9a: merge_epu_into_featured OK")
        except Exception as exc:
            prefect_logger.warning(
                "Paso 7.9a: merge_epu_into_featured failed (%s). "
                "epu_normalized será NULL.",
                exc,
            )

        try:
            featured_data = compute_fear_greed_proxy(featured_data=featured_data)
            prefect_logger.info("Paso 7.9b: compute_fear_greed_proxy OK")
        except Exception as exc:
            prefect_logger.warning(
                "Paso 7.9b: compute_fear_greed_proxy failed (%s). "
                "fear_greed_proxy será NULL.",
                exc,
            )

        # ══ 7.9c LM sentiment (Loughran-McDonald, 2011) ══════════════════
        # Lee news_sentiment_raw directamente — no consume cuota de API.
        # Best-effort: NULL si el léxico no está o la BD no tiene noticias.
        try:
            featured_data = merge_lm_sentiment_into_featured(
                featured_data=featured_data,
                db_url=db_url,
            )
            prefect_logger.info("Paso 7.9c: merge_lm_sentiment_into_featured OK")
        except Exception as exc:
            prefect_logger.warning(
                "Paso 7.9c: merge_lm_sentiment_into_featured failed (%s). "
                "news_lm_* será NULL en este run.",
                exc,
            )

        # ══ 8. Validación cruzada de fuentes ═════════════════════════════
        # No es crítico: si AlphaVantage no está disponible continúa sin validar.
        try:
            cross_validate_prices(
                db_url=db_url,
                tickers=active_tickers,
                validate_new_only=True,
                max_av_requests=sentiment_cfg.get("max_av_requests", 5),
            )
            prefect_logger.info("Paso 8: cross_validate_prices OK")
        except Exception as exc:
            prefect_logger.warning(
                "Paso 8: cross_validate_prices failed (%s). "
                "Pipeline continues without cross-validation.",
                exc,
            )
            file_logger.warning("Cross-validation error: %s", exc, exc_info=True)

        # ══ 9. Persistir en BD ═══════════════════════════════════════════
        if not dry_run:
            store_in_db(featured_data=featured_data, db_url=db_url)
            prefect_logger.info("Paso 9: store_in_db OK")
        else:
            prefect_logger.info("Paso 9: OMITIDO (dry_run=True)")

        # ══ 10. Registrar run ════════════════════════════════════════════
        for t in active_tickers:
            log_pipeline_run(
                db_url=db_url,
                ticker=t,
                records_upserted=len(featured_data.get(t, pd.DataFrame())),
                last_date_before=last_dates_true.get(t),
            )
        prefect_logger.info("Paso 10: log_pipeline_run OK")

        # ══ 11. Pre-generar briefings LLM (best-effort) ══════════════════
        # Itera active_tickers × 3 locales (es/en/gl). Fallback a ["SPY"]
        # si active_tickers está vacío (stub). Un fallo de Groq, red, o
        # datos no rompe el pipeline: cada (ticker, locale) falla de forma
        # independiente y el resto continúa.
        _briefing_tickers = active_tickers if active_tickers else ["SPY"]
        try:
            _generated, _skipped = _generate_briefings(
                db_url=db_url,
                tickers=_briefing_tickers,
                today_iso=date.today().isoformat(),
                log=prefect_logger,
            )
            prefect_logger.info(
                "Paso 11: briefing pre-generado OK | generados=%d, saltados=%d",
                _generated, _skipped,
            )
        except Exception as exc:
            prefect_logger.warning(
                "Paso 11: briefing step inesperadamente falló (%s). Pipeline OK.", exc,
            )

    except Exception as exc:
        prefect_logger.error("Pipeline error: %s", exc, exc_info=True)
        raise


# =============================================================================
# Entry point CLI
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Daily financial data pipeline")
    parser.add_argument("--db-url",       default="postgresql://localhost/finance")
    parser.add_argument("--start-fallback", default="2000-01-01")
    parser.add_argument("--dry-run",      action="store_true")
    args = parser.parse_args()

    daily_pipeline(
        db_url=args.db_url,
        start_fallback=args.start_fallback,
        dry_run=args.dry_run,
    )
