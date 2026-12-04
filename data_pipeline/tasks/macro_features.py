"""
data_pipeline/tasks/macro_features.py
=======================================
Feature engineering for macro-economic and VIX-derived signals.

Design principles
-----------------
* All features respect the no-lookahead constraint: only data available at
  end of trading day t is used to compute the feature for day t.
* If a data source is unavailable (FRED key missing, yfinance offline), the
  affected feature columns are set to NULL for the entire batch rather than
  raising an exception.  This mirrors the existing yield_spread_10y3m pattern.
* VIX rolling features (vix_ratio_6m, vix_change_21d) require historical
  context.  The context is fetched from market_features (where vix_close is
  already stored from prior pipeline runs) so that a 1-row daily update
  produces correct rolling values immediately.
* TLT and GLD prices are fetched from Yahoo Finance from their inception date
  (TLT: 2002-07-30, GLD: 2004-11-18) on every run, giving complete history
  for tlt_return_21d and gld_close_norm (PIT-05 fix).  Unknown aux tickers
  fall back to the last ~450 calendar days.
* FEDFUNDS (monthly) is fetched in full from FRED and forward-filled to daily
  on every run.

PARTE A — VIX signals (Prefect task: compute_vix_features)
  vix_level        : raw VIX close (alias of vix_close for ML naming clarity)
  vix_above_20     : 1.0 if VIX > 20, else 0.0
  vix_above_30     : 1.0 if VIX > 30, else 0.0
  vix_ratio_6m     : VIX / rolling_mean_126d(VIX)  — relative fear level
  vix_change_21d   : pct_change of VIX over 21 trading days

PARTE B — Macro signals (Prefect task: compute_macro_features)
  fed_funds_rate       : FEDFUNDS rate (%), monthly → daily forward-fill
  fed_funds_change_21d : Change in fed_funds_rate over 21 days (pct points)
  fed_raising_cycle    : 1.0 if fed_funds_rate > fed_funds_rate 63 days ago
  tlt_return_21d       : 21-day price return of TLT (long-dated bond ETF)
  gld_close_norm       : GLD close z-scored over 252-day rolling window
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf
from prefect import get_run_logger, task

from data_pipeline.tasks.utils import get_secret, setup_file_logger

logger = logging.getLogger(__name__)

# ─── tunables ─────────────────────────────────────────────────────────────────
_VIX_CONTEXT_ROWS = 300   # historical vix_close rows loaded from DB
_AUX_CALENDAR_DAYS = 450  # calendar-day look-back window for unknown aux tickers
_MIN_PERIODS_FRAC  = 0.5  # mirrors features.py default

# Known inception dates for auxiliary tickers (PIT-05 fix: fetch full history).
# Pre-inception rows will be NaN — that is a real source limit, not a bug.
_INCEPTION_DATES: Dict[str, date] = {
    "TLT": date(2002, 7, 30),   # iShares 20+ Year Treasury Bond ETF
    "GLD": date(2004, 11, 18),  # SPDR Gold Shares ETF
}


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _fetch_vix_context(
    db_url: str,
    tickers: List[str],
    n_rows: int = _VIX_CONTEXT_ROWS,
) -> Dict[str, pd.Series]:
    """
    Load historical vix_close from market_features for rolling-window anchoring.

    Returns a dict {ticker: pd.Series(vix_close, DatetimeIndex)}.
    Empty Series for tickers with no VIX history.
    """
    from sqlalchemy import create_engine, text  # deferred — not needed at import

    engine = create_engine(db_url, pool_pre_ping=True)
    result: Dict[str, pd.Series] = {}
    try:
        with engine.connect() as conn:
            for ticker in tickers:
                rows = conn.execute(
                    text("""
                        SELECT date, vix_close
                        FROM   public.market_features
                        WHERE  ticker    = :ticker
                          AND  vix_close IS NOT NULL
                        ORDER  BY date DESC
                        LIMIT  :n
                    """),
                    {"ticker": ticker, "n": n_rows},
                ).fetchall()

                if rows:
                    ctx = pd.DataFrame(rows, columns=["date", "vix_close"])
                    ctx["date"] = pd.to_datetime(ctx["date"])
                    ctx = ctx.sort_values("date").set_index("date")
                    result[ticker] = ctx["vix_close"].astype(float)
                else:
                    result[ticker] = pd.Series(dtype=float, name="vix_close")
    finally:
        engine.dispose()
    return result


def _fetch_fedfunds(start: date, end: date) -> Optional[pd.Series]:
    """
    Fetch the Effective Federal Funds Rate (FEDFUNDS) from FRED.

    Monthly series; returned with DatetimeIndex.
    Returns None if FRED_API_KEY is unavailable or the request fails.
    """
    try:
        from fredapi import Fred  # noqa: PLC0415
        api_key = get_secret("fred-api-key", "FRED_API_KEY")
        fred    = Fred(api_key=api_key)
        data    = fred.get_series(
            "FEDFUNDS",
            observation_start=str(start),
            observation_end=str(end),
        )
        data.name  = "fed_funds_rate"
        data.index = pd.to_datetime(data.index).normalize()
        return data.sort_index()
    except Exception:  # network / auth / missing key
        # [N4] str(exc) puede llegar vacío (visto en producción: "FEDFUNDS
        # fetch failed (None)"), lo que hace el log inútil para diagnosticar.
        # logger.exception() registra la traza completa.
        logger.exception("FEDFUNDS fetch failed — macro features will be NULL.")
        return None


def _fetch_aux_close(ticker: str, n_calendar_days: int = _AUX_CALENDAR_DAYS) -> pd.Series:
    """
    Fetch daily closing prices for an auxiliary ticker (TLT / GLD) from Yahoo Finance.

    For known tickers (TLT, GLD) fetches from their inception date so that
    gld_close_norm and tlt_return_21d have full coverage back to 2002/2004
    (PIT-05 fix).  Unknown tickers fall back to the last `n_calendar_days`.

    Returns an empty Series on failure.
    """
    end   = date.today()
    start = _INCEPTION_DATES.get(ticker, end - timedelta(days=n_calendar_days))
    try:
        obj = yf.Ticker(ticker)
        raw = obj.history(
            start=str(start),
            end=str(end + timedelta(days=1)),  # yfinance end is exclusive
            interval="1d",
            auto_adjust=True,
            raise_errors=False,
        )
        if raw.empty:
            return pd.Series(dtype=float, name=ticker)
        if hasattr(raw.index, "tz") and raw.index.tz is not None:
            raw.index = raw.index.tz_convert(None)
        raw.index = raw.index.normalize()
        return raw["Close"].rename(ticker).sort_index()
    except Exception as exc:
        logger.warning("[%s] yfinance fetch failed: %s", ticker, exc)
        return pd.Series(dtype=float, name=ticker)


# ─────────────────────────────────────────────────────────────────────────────
# Task: compute_vix_features  (PARTE A)
# ─────────────────────────────────────────────────────────────────────────────

@task(
    name="compute_vix_features",
    retries=1,
    description="Compute VIX-derived features (vix_level, thresholds, ratio, change).",
)
def compute_vix_features(
    featured_data: Dict[str, pd.DataFrame],
    db_url: str,
) -> Dict[str, pd.DataFrame]:
    """
    Compute VIX-derived features from vix_close.

    Precondition: merge_sentiment must have run so vix_close is present in
    each ticker's DataFrame.  If vix_close is absent the function is a no-op
    (all VIX feature columns will be absent / NULL after store_in_db).

    Rolling features (vix_ratio_6m, vix_change_21d) are anchored against
    historical context loaded from market_features (last 300 rows where
    vix_close IS NOT NULL).  This ensures a single-row daily update produces
    correct rolling values rather than NaN.
    """
    prefect_log = get_run_logger()
    file_log    = setup_file_logger("macro_features")

    tickers_with_vix = [
        t for t, df in featured_data.items()
        if not df.empty and "vix_close" in df.columns and df["vix_close"].notna().any()
    ]

    if not tickers_with_vix:
        prefect_log.info("compute_vix_features: vix_close absent — VIX features skipped.")
        return featured_data

    vix_ctx = _fetch_vix_context(db_url, tickers_with_vix)

    result = dict(featured_data)

    for ticker in tickers_with_vix:
        df       = result[ticker].copy()
        ctx_vix  = vix_ctx.get(ticker, pd.Series(dtype=float))

        new_vix = (
            df["vix_close"]
            .copy()
            .pipe(lambda s: s.set_axis(pd.to_datetime(s.index)))
            .astype(float)
        )

        if not ctx_vix.empty:
            combined_vix = (
                pd.concat([ctx_vix, new_vix])
                .sort_index()
            )
            combined_vix = combined_vix[~combined_vix.index.duplicated(keep="last")]
        else:
            combined_vix = new_vix
            file_log.info(
                f"[{ticker}] No VIX context rows — rolling VIX features may be NaN."
            )

        idx = df.index

        df["vix_level"]    = new_vix.reindex(idx)
        df["vix_above_20"] = (combined_vix > 20.0).astype(float).reindex(idx)
        df["vix_above_30"] = (combined_vix > 30.0).astype(float).reindex(idx)

        _mp126 = max(1, int(126 * _MIN_PERIODS_FRAC))
        vix_mean_126 = combined_vix.rolling(window=126, min_periods=_mp126).mean()
        df["vix_ratio_6m"] = (
            combined_vix / vix_mean_126.replace(0.0, np.nan)
        ).reindex(idx)

        df["vix_change_21d"] = combined_vix.pct_change(periods=21).reindex(idx)

        result[ticker] = df
        file_log.info(
            f"[{ticker}] VIX features added: "
            f"vix_level non-null={int(df['vix_level'].notna().sum())}/{len(df)}"
        )

    prefect_log.info(
        "compute_vix_features OK | tickers=%s", tickers_with_vix
    )
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Task: compute_macro_features  (PARTE B)
# ─────────────────────────────────────────────────────────────────────────────

@task(
    name="compute_macro_features",
    retries=1,
    description="Compute FEDFUNDS, TLT return, and GLD z-score macro features.",
)
def compute_macro_features(
    featured_data: Dict[str, pd.DataFrame],
) -> Dict[str, pd.DataFrame]:
    """
    Compute macro-economic features for every ticker in featured_data.

    Data sources:
      FEDFUNDS — FRED series, monthly, forward-filled to daily.
      TLT      — iShares 20+ Year Treasury Bond ETF (Yahoo Finance, last 450 days).
      GLD      — SPDR Gold Shares ETF (Yahoo Finance, last 450 days).

    All sources degrade gracefully: if unavailable the affected columns are
    NULL (pd.NA).  This mirrors the existing pattern for yield_spread_10y3m.

    Features produced:
      fed_funds_rate       : FEDFUNDS rate (%), daily forward-fill of monthly obs.
      fed_funds_change_21d : fed_funds_rate(t) - fed_funds_rate(t-21) in pct-pts.
      fed_raising_cycle    : 1.0 if fed_funds_rate > fed_funds_rate 63 days ago.
      tlt_return_21d       : 21-day price return of TLT.
      gld_close_norm       : GLD close z-scored over 252-day rolling window.
    """
    prefect_log = get_run_logger()
    file_log    = setup_file_logger("macro_features")

    # ── FEDFUNDS (FRED) ───────────────────────────────────────────────────────
    fedfunds_raw = _fetch_fedfunds(date(2000, 1, 1), date.today())

    if fedfunds_raw is not None:
        # Forward-fill monthly observations to every calendar day
        full_daily_idx = pd.date_range(
            fedfunds_raw.index.min(), date.today(), freq="D"
        )
        fedfunds_daily = fedfunds_raw.reindex(full_daily_idx).ffill()
        prefect_log.info(
            "FEDFUNDS: %d monthly obs → %d daily obs (ffill)",
            len(fedfunds_raw), len(fedfunds_daily),
        )
    else:
        fedfunds_daily = None

    # ── TLT / GLD (Yahoo Finance) ─────────────────────────────────────────────
    tlt_close = _fetch_aux_close("TLT")
    gld_close = _fetch_aux_close("GLD")

    if not tlt_close.empty:
        prefect_log.info("TLT: %d rows (%s → %s)", len(tlt_close),
                         tlt_close.index.min().date(), tlt_close.index.max().date())
    else:
        prefect_log.warning("TLT: fetch failed — tlt_return_21d will be NULL.")

    if not gld_close.empty:
        prefect_log.info("GLD: %d rows (%s → %s)", len(gld_close),
                         gld_close.index.min().date(), gld_close.index.max().date())
    else:
        prefect_log.warning("GLD: fetch failed — gld_close_norm will be NULL.")

    # Pre-compute TLT 21d return and GLD z-score on full historical series
    tlt_return_series: Optional[pd.Series] = None
    if not tlt_close.empty:
        tlt_return_series = tlt_close.pct_change(periods=21)

    gld_norm_series: Optional[pd.Series] = None
    if not gld_close.empty:
        _mp252 = max(1, int(252 * _MIN_PERIODS_FRAC))
        gld_mean = gld_close.rolling(252, min_periods=_mp252).mean()
        gld_std  = gld_close.rolling(252, min_periods=_mp252).std()
        gld_norm_series = (gld_close - gld_mean) / gld_std.replace(0.0, np.nan)

    result = dict(featured_data)

    for ticker, df in featured_data.items():
        if df.empty:
            result[ticker] = df
            continue

        df  = df.copy()
        idx = pd.to_datetime(df.index)

        # ── FEDFUNDS features ─────────────────────────────────────────────────
        # F-INGEST-2: diff(21)/shift(63) se calculan sobre `fedfunds_daily`
        # completo (ya cubre 2000-01-01 → hoy) y SOLO DESPUÉS se reindexa a
        # `idx`. Antes se reindexaba primero y se diferenciaba/desplazaba
        # sobre esa serie recortada al lote — con lotes de pocas filas
        # (cron diario) nunca hay 21/63 filas dentro de `idx` y el resultado
        # era NaN siempre, con independencia de que FEDFUNDS estuviera bien.
        #
        # NOTA de semántica: `fedfunds_daily` está indexado a calendario
        # completo (freq="D", incluye fines de semana), así que "21"/"63" aquí
        # pasan a ser días NATURALES, no de trading (~21 trading days ≈ 29
        # naturales) — antes del bug esto habría sido trading days sobre
        # `idx`. Para FEDFUNDS (función escalón, ~8 cambios/año en reuniones
        # FOMC) la diferencia práctica es mínima: ambas ventanas rara vez
        # difieren en si capturan o no el mismo cambio de tipo. Si se necesita
        # equivalencia exacta a trading days habría que anclar contra el
        # calendario de trading real (igual que vix_sentiment vía
        # _fetch_vix_context), no solo contra el calendario natural.
        if fedfunds_daily is not None:
            fed_change_21d_full = fedfunds_daily.diff(21)
            fed_raising_full    = (fedfunds_daily > fedfunds_daily.shift(63)).astype(float)

            df["fed_funds_rate"]       = fedfunds_daily.reindex(idx).values
            df["fed_funds_change_21d"] = fed_change_21d_full.reindex(idx).values
            df["fed_raising_cycle"]    = fed_raising_full.reindex(idx).values
        else:
            df["fed_funds_rate"]       = None
            df["fed_funds_change_21d"] = None
            df["fed_raising_cycle"]    = None

        # ── TLT 21d return ────────────────────────────────────────────────────
        if tlt_return_series is not None:
            df["tlt_return_21d"] = tlt_return_series.reindex(idx).values
        else:
            df["tlt_return_21d"] = None

        # ── GLD z-score ───────────────────────────────────────────────────────
        if gld_norm_series is not None:
            df["gld_close_norm"] = gld_norm_series.reindex(idx).values
        else:
            df["gld_close_norm"] = None

        result[ticker] = df
        file_log.info(
            f"[{ticker}] Macro features added | "
            f"fed_funds non-null={int(pd.notna(df['fed_funds_rate']).sum())}/{len(df)} | "
            f"tlt non-null={int(pd.notna(df['tlt_return_21d']).sum())}/{len(df)} | "
            f"gld non-null={int(pd.notna(df['gld_close_norm']).sum())}/{len(df)}"
        )

    prefect_log.info(
        "compute_macro_features OK | tickers=%d", len(result)
    )
    return result
