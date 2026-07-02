"""
validation.py — Data validation task.

Applies data quality checks to raw market and macro data before any
transformation. The philosophy is: fail fast on hard errors, warn on
soft anomalies, and produce a structured report consumed by downstream tasks.

Validation tiers:
  CRITICAL  → raises ValidationError immediately (pipeline stops).
  WARNING   → logged + reported, but pipeline continues.

Checks performed on market data:
  1. Required columns present.
  2. No duplicate (ticker, date) pairs.
  3. Dates are monotonically increasing.
  4. adj_close is always positive and non-null.
  5. volume is non-negative where non-null.
  6. Date gaps (consecutive missing trading-day-like heuristic — see check).

Checks performed on macro data:
  7. NaN percentage per column within acceptable bounds.

NOTE — extreme return check:
  A prior version included a check for |pct_change| > max_daily_return here.
  This was removed because _validate_ohlcv() in ingestion.py already covers
  this with CRITICAL severity (threshold: _EXTREME_RETURN_THRESHOLD = 0.20)
  before data ever reaches this task. Keeping both created two desynchronised
  thresholds for the same anomaly with no documented relationship between them.
  If _EXTREME_RETURN_THRESHOLD is changed in ingestion.py, this task is
  unaffected. max_daily_return in settings.yaml is retained for reference but
  is no longer used here.
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from prefect import get_run_logger, task

from data_pipeline.tasks.utils import setup_file_logger


class ValidationError(Exception):
    """Raised when raw data fails a CRITICAL validation check."""


# ─────────────────────────────────────────────────────────────────────────────
# Task: validate_raw_data
# ─────────────────────────────────────────────────────────────────────────────

@task(
    name="validate_raw_data",
    retries=1,
    description="Apply data quality checks to raw market and macro data.",
)
def validate_raw_data(
    market_data: Dict[str, pd.DataFrame],
    macro_data: pd.DataFrame,
    config: dict,
) -> Dict[str, dict]:
    """
    Validate raw data and return a structured report.

    Args:
        market_data: Dict[ticker, DataFrame] from fetch_market_data.
        macro_data: DataFrame from fetch_macro_data.
        config: Full pipeline config dict (from load_config()).

    Returns:
        Dict with one entry per ticker + "__macro__" key.
        Each entry: {"status": "ok"|"warning"|"skipped", "warnings": [...]}

    Raises:
        ValidationError: On any CRITICAL data quality failure.
    """
    prefect_log = get_run_logger()
    file_log    = setup_file_logger("validation")

    val_cfg         = config.get("validation", {})
    # max_daily_return intentionally not loaded — see module docstring.
    min_vol         = int(val_cfg.get("min_volume", 1_000_000))
    max_gap_days    = int(val_cfg.get("max_gap_calendar_days", 5))
    macro_null_thr  = float(val_cfg.get("macro_max_null_pct", 20.0))

    required_cols = {"date", "open", "high", "low", "close", "adj_close", "volume"}
    report: Dict[str, dict] = {}

    # ── Market data validation ─────────────────────────────────────────────────
    for ticker, df in market_data.items():

        if df.empty:
            report[ticker] = {"status": "skipped", "reason": "empty_no_new_data", "warnings": []}
            file_log.info(f"[{ticker}] Validation skipped — already up to date.")
            continue

        warnings: List[str] = []

        # ── Check 1: Required columns ──────────────────────────────────────────
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValidationError(
                f"[{ticker}] CRITICAL: Missing required columns: {sorted(missing_cols)}. "
                f"Got: {sorted(df.columns.tolist())}"
            )

        # ── Check 2: Duplicate dates ───────────────────────────────────────────
        dup_dates = df.loc[df.duplicated(subset=["date"], keep=False), "date"].unique()
        if len(dup_dates) > 0:
            raise ValidationError(
                f"[{ticker}] CRITICAL: Duplicate dates detected: {dup_dates[:5].tolist()}"
            )

        # ── Check 3: Monotonically increasing dates ────────────────────────────
        if not df["date"].is_monotonic_increasing:
            raise ValidationError(
                f"[{ticker}] CRITICAL: Dates are not monotonically increasing. "
                f"Verify yfinance output sorting."
            )

        # ── Check 4: Positive adj_close (no nulls) ────────────────────────────
        null_adj = df["adj_close"].isna().sum()
        if null_adj > 0:
            raise ValidationError(
                f"[{ticker}] CRITICAL: {null_adj} NaN values in adj_close."
            )
        non_pos_adj = (df["adj_close"] <= 0).sum()
        if non_pos_adj > 0:
            raise ValidationError(
                f"[{ticker}] CRITICAL: {non_pos_adj} non-positive adj_close values."
            )

        # ── Check 5: Non-negative volume ──────────────────────────────────────
        neg_vol = (df["volume"] < 0).sum()
        if neg_vol > 0:
            raise ValidationError(
                f"[{ticker}] CRITICAL: {neg_vol} rows with negative volume."
            )

        low_vol = (df["volume"] < min_vol).sum()
        if low_vol > 0:
            warnings.append(
                f"{low_vol} rows with volume < {min_vol:,}. "
                f"Review if this is a market holiday or thin-trading day."
            )

        # ── Check 6: Large date gaps (calendar heuristic) ────────────────────
        dates_sorted = sorted(df["date"].tolist())
        if len(dates_sorted) >= 2:
            gaps = [
                (dates_sorted[i], dates_sorted[i + 1],
                 (dates_sorted[i + 1] - dates_sorted[i]).days)
                for i in range(len(dates_sorted) - 1)
                if (dates_sorted[i + 1] - dates_sorted[i]).days > max_gap_days
            ]
            if gaps:
                gap_summary = [(str(g[0]), str(g[1]), g[2]) for g in gaps[:3]]
                warnings.append(
                    f"Date gaps > {max_gap_days} calendar days detected: {gap_summary}. "
                    f"HEURISTIC (calendar days, not trading days): gaps from long "
                    f"holiday weekends or NYSE holiday clusters may trigger this "
                    f"warning without indicating missing data. Verify manually "
                    f"against NYSE trading calendar before acting."
                )

        status = "warning" if warnings else "ok"
        report[ticker] = {
            "status": status,
            "rows": len(df),
            "date_range": (str(df["date"].min()), str(df["date"].max())),
            "warnings": warnings,
        }

        if warnings:
            for w in warnings:
                prefect_log.warning(f"[{ticker}] ⚠ {w}")
                file_log.warning(f"[{ticker}] {w}")
        else:
            ok_msg = (
                f"[{ticker}] Validation OK — "
                f"{len(df)} rows | {df['date'].min()} → {df['date'].max()}"
            )
            prefect_log.info(ok_msg)
            file_log.info(ok_msg)

    # ── Macro data validation ──────────────────────────────────────────────────
    macro_warnings: List[str] = []
    # fetch_macro_data always returns a pd.DataFrame (never None) per FIX-6 contract.
    if not macro_data.empty:
        null_pct = macro_data.isna().mean() * 100.0
        for col, pct in null_pct.items():
            if pct > macro_null_thr:
                w = (
                    f"FRED column '{col}' has {pct:.1f}% NaN "
                    f"(threshold: {macro_null_thr:.0f}%). "
                    f"Check FRED data availability for this date range."
                )
                macro_warnings.append(w)
                prefect_log.warning(f"MACRO ⚠ {w}")
                file_log.warning(w)
    else:
        macro_warnings.append("macro_data is empty — no FRED data fetched.")
        prefect_log.warning("MACRO ⚠ macro_data is empty.")

    report["__macro__"] = {
        "status": "warning" if macro_warnings else "ok",
        "warnings": macro_warnings,
    }

    return report


# ─────────────────────────────────────────────────────────────────────────────
# Statistical tests (pure function — no side effects, no DB)
# ─────────────────────────────────────────────────────────────────────────────

def compute_statistical_tests(
    series: pd.Series,
    series_name: str = "log_return",
) -> dict:
    """
    Calcula tests estadísticos sobre una serie temporal financiera.

    Tests implementados:
      1. ADF  — Augmented Dickey-Fuller (estacionariedad). H0: raíz unitaria.
               p < 0.05 → rechazamos H0 → serie ES estacionaria.
               Ref: Dickey & Fuller (1979).
      2. KPSS — Kwiatkowski-Phillips-Schmidt-Shin (estacionariedad). H0: estacionaria.
               p < 0.05 → rechazamos H0 → serie NO estacionaria.
               statsmodels trunca p-values al rango [0.01, 0.10], lo que puede
               producir empates en los extremos; interpretación correcta igual.
               Ref: Kwiatkowski et al. (1992).
      3. Jarque-Bera — normalidad. H0: distribución normal.
               En retornos financieros se espera rechazar H0 (fat tails).
               Ref: Jarque & Bera (1980).
      4. Outliers — Z-score con umbral |z| > 3.5 (conservador para series financieras).
      5. Estadísticos descriptivos: media, std, skewness, kurtosis (exceso).

    Args:
        series: pd.Series con índice cualquiera. NaN se eliminan antes de calcular.
        series_name: nombre descriptivo incluido en la respuesta.

    Returns:
        dict con claves: series_name, n_observations, descriptive, adf, kpss,
        stationarity_conclusion, jarque_bera, outliers.

    Raises:
        ValueError: si la serie tiene menos de 30 observaciones tras eliminar NaN.
    """
    from statsmodels.tsa.stattools import adfuller, kpss as kpss_test
    from scipy import stats as scipy_stats

    series = series.dropna()
    n = len(series)
    if n < 30:
        raise ValueError(f"Serie demasiado corta ({n} obs). Mínimo 30.")

    values = series.values.astype(float)
    mean = float(values.mean())
    std = float(values.std(ddof=1))

    # ── Descriptivos ──────────────────────────────────────────────────────────
    descriptive = {
        "mean":             mean,
        "std":              std,
        "skewness":         float(scipy_stats.skew(values)),
        "kurtosis_excess":  float(scipy_stats.kurtosis(values, fisher=True)),
        "min":              float(values.min()),
        "max":              float(values.max()),
    }

    # ── ADF ───────────────────────────────────────────────────────────────────
    adf_stat, adf_p, _, _, _, _ = adfuller(values, autolag="AIC")
    adf_stationary = bool(adf_p < 0.05)
    adf_result = {
        "statistic":      float(adf_stat),
        "p_value":        float(adf_p),
        "is_stationary":  adf_stationary,
        "interpretation": (
            "Estacionaria (p<0.05, rechazamos raíz unitaria)"
            if adf_stationary
            else "No estacionaria (p≥0.05, no rechazamos raíz unitaria)"
        ),
    }

    # ── KPSS ──────────────────────────────────────────────────────────────────
    kpss_stat, kpss_p, _, _ = kpss_test(values, regression="c", nlags="auto")
    # H0 de KPSS es estacionariedad → p < 0.05 rechaza H0 → NO estacionaria
    kpss_stationary = bool(kpss_p >= 0.05)
    kpss_result = {
        "statistic":      float(kpss_stat),
        "p_value":        float(kpss_p),
        "is_stationary":  kpss_stationary,
        "interpretation": (
            "Estacionaria (p≥0.05, no rechazamos H0 KPSS)"
            if kpss_stationary
            else "No estacionaria (p<0.05, rechazamos H0 KPSS)"
        ),
    }

    # ── Conclusión conjunta ───────────────────────────────────────────────────
    if adf_stationary and kpss_stationary:
        conclusion = "Estacionaria (ADF+KPSS coinciden)"
    elif not adf_stationary and not kpss_stationary:
        conclusion = "No estacionaria (ADF+KPSS coinciden)"
    else:
        conclusion = "Contradictorio — revisar manualmente"

    # ── Jarque-Bera ───────────────────────────────────────────────────────────
    jb_stat, jb_p = scipy_stats.jarque_bera(values)
    jb_normal = bool(jb_p >= 0.05)
    jarque_bera_result = {
        "statistic":      float(jb_stat),
        "p_value":        float(jb_p),
        "is_normal":      jb_normal,
        "interpretation": (
            "Distribución normal (p≥0.05, no rechazamos H0)"
            if jb_normal
            else "No normal — fat tails o asimetría (p<0.05, rechazamos H0)"
        ),
    }

    # ── Outliers Z-score ─────────────────────────────────────────────────────
    z_scores = (values - mean) / std if std > 0 else values * 0
    outlier_mask = abs(z_scores) > 3.5

    if hasattr(series.index, "strftime"):
        dates = [d.strftime("%Y-%m-%d") for d in series.index[outlier_mask]]
    else:
        dates = [str(i) for i in series.index[outlier_mask]]

    outlier_values = [float(v) for v in values[outlier_mask]]
    n_outliers = int(outlier_mask.sum())

    outliers_result = {
        "method":       "z-score |z|>3.5",
        "n_outliers":   n_outliers,
        "pct_outliers": round(n_outliers / n * 100, 4),
        "dates":        dates,
        "values":       outlier_values,
    }

    return {
        "series_name":            series_name,
        "n_observations":         n,
        "descriptive":            descriptive,
        "adf":                    adf_result,
        "kpss":                   kpss_result,
        "stationarity_conclusion": conclusion,
        "jarque_bera":            jarque_bera_result,
        "outliers":               outliers_result,
    }
