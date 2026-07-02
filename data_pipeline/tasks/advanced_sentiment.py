"""
data_pipeline/tasks/advanced_sentiment.py
==========================================
Features de sentimiento macro avanzados con respaldo académico.

FEATURE 1 — Economic Policy Uncertainty Index (EPU)
  Fuente: Baker, S., Bloom, N., & Davis, S. (2016).
          "Measuring Economic Policy Uncertainty."
          Quarterly Journal of Economics, 131(4), 1593-1636.
          Datos: https://www.policyuncertainty.com/us_monthly.html

  Metodología EPU (Baker et al., 2016):
    El índice EPU de EE.UU. agrega tres componentes:
    1. Frecuencia de artículos de prensa sobre incertidumbre de política
       económica (términos: "uncertain*", "economic", "policy").
    2. Número de disposiciones del código fiscal federal pendientes de expirar.
    3. Desacuerdo entre previsores macroeconómicos del Philadelphia Fed
       (dispersión en gasto público y CPI).
    El índice compuesto se normaliza a 100 para el período 1985-2009.

  Implementación en el pipeline:
    - Descarga el Excel mensual directamente de policyuncertainty.com.
    - Extrae la columna "Three_Component_Index" (o "News_Based_Policy_Unc_Index"
      como fallback si la columna principal no está disponible).
    - Normaliza con z-score histórico completo (no rolling) para que el nivel
      de incertidumbre sea comparable entre décadas: los 400+ de la crisis
      COVID son >3σ, los 90-120 de períodos tranquilos quedan cerca de 0.
    - Forward-fill de mensual a diario para alinear con market_features.

FEATURE 2 — Fear & Greed Proxy (índice propio, NO el de CNN)
  AVISO: Este es un proxy construido con datos de mercado públicos.
         NO es el índice CNN Fear & Greed oficial (CNN no tiene API pública).
         Se documenta explícitamente como "proxy propio" para honestidad
         académica en el TFG.

  Componentes (peso 0.25 cada uno):
    C1 — VIX invertido:        (100 - vix_level) / 100
         VIX alto (miedo)   → C1 bajo → contribuye a "fear"
         VIX bajo (calma)   → C1 alto → contribuye a "greed"

    C2 — Momentum normalizado: (tanh(mom_21d / rolling_std_63d(mom_21d)) + 1) / 2
         La división por std normaliza la magnitud entre períodos.
         tanh mapea a (-1, 1); sumando 1 y dividiendo entre 2 se lleva a (0, 1).
         Momentum positivo → C2 > 0.5 → "greed".

    C3 — VIX relativo invertido: (2 - vix_ratio_6m) / 2
         vix_ratio_6m = VIX / media_126d(VIX). > 1 → VIX sobre su media.
         La fórmula normaliza: ratio=1 → C3=0.5; ratio=2 → C3=0; ratio=0 → C3=1.

    C4 — Régimen alcista:       is_bull_regime (0.0 o 1.0)
         Mercado sobre SMA200 → C4=1 → "greed".

  Resultado: 0.25 * (C1 + C2 + C3 + C4), recortado a [0, 1].
    Rango teórico: depende de los inputs, clamp garantiza [0, 1].
    ~ 0   → pánico extremo (VIX muy alto, momentum negativo, bear market)
    ~ 0.5 → neutral
    ~ 1   → avaricia extrema (VIX muy bajo, momentum fuerte, bull market)

  Referencia bibliográfica para contextualizar en el TFG:
    Baker, M. & Wurgler, J. (2007). Investor Sentiment in the Stock Market.
    Journal of Economic Perspectives, 21(2), 129-151.
    (Fundamentos teóricos de los índices de sentimiento en finanzas.)
"""

from __future__ import annotations

import io
import logging
from datetime import date
from typing import Dict, Optional

import numpy as np
import pandas as pd
import requests
from prefect import task

logger = logging.getLogger(__name__)

# ─── Constantes ───────────────────────────────────────────────────────────────

# URL del Excel mensual de EPU de EE.UU. (Baker, Bloom & Davis, 2016)
EPU_EXCEL_URL: str = (
    "https://www.policyuncertainty.com/media/US_Policy_Uncertainty_Data.xlsx"
)

# Nombre de la columna EPU en el Excel (columna principal del índice compuesto)
_EPU_COL_PRIMARY   = "Three_Component_Index"
_EPU_COL_FALLBACK  = "News_Based_Policy_Unc_Index"

# Timeout de descarga del Excel en segundos
_EPU_DOWNLOAD_TIMEOUT = 60

# Ventana de rolling std para normalizar momentum en fear_greed_proxy
_FG_MOM_STD_WINDOW = 63

# Constante pequeña para evitar división por cero en std_mom
_FG_STD_EPSILON = 1e-8


# =============================================================================
# Helper: descarga y parseo del Excel EPU
# =============================================================================

def _download_epu_excel() -> Optional[pd.DataFrame]:
    """
    Descarga el Excel de EPU de policyuncertainty.com y lo parsea.

    Returns
    -------
    pd.DataFrame or None
        DataFrame con columnas ['Year', 'Month', 'epu_raw'] donde epu_raw
        es el valor crudo del índice EPU. None si la descarga o parseo falla.
    """
    try:
        resp = requests.get(EPU_EXCEL_URL, timeout=_EPU_DOWNLOAD_TIMEOUT)
        resp.raise_for_status()
        raw_bytes = resp.content
    except requests.RequestException as exc:
        logger.warning("EPU: descarga fallida (%s). epu_normalized será NULL.", exc)
        return None

    try:
        df = pd.read_excel(io.BytesIO(raw_bytes), engine="openpyxl")
    except Exception as exc:
        logger.warning("EPU: error al parsear Excel (%s). epu_normalized será NULL.", exc)
        return None

    # Normalizar nombres de columna: strip espacios, lower
    df.columns = [str(c).strip() for c in df.columns]

    # Intentar columna principal, luego fallback
    epu_col = None
    if _EPU_COL_PRIMARY in df.columns:
        epu_col = _EPU_COL_PRIMARY
    else:
        for col in df.columns:
            if "three" in col.lower() or "component" in col.lower():
                epu_col = col
                break
    if epu_col is None and _EPU_COL_FALLBACK in df.columns:
        epu_col = _EPU_COL_FALLBACK
    if epu_col is None:
        # Último recurso: buscar la primera columna numérica que no sea Year/Month
        for col in df.columns:
            if col.lower() not in ("year", "month") and pd.api.types.is_numeric_dtype(df[col]):
                epu_col = col
                logger.warning("EPU: columna '%s' usada como fallback.", col)
                break

    if epu_col is None:
        logger.warning(
            "EPU: no se encontró columna de índice. Columnas disponibles: %s",
            list(df.columns),
        )
        return None

    # Validar presencia de Year y Month
    year_col  = next((c for c in df.columns if c.lower() == "year"), None)
    month_col = next((c for c in df.columns if c.lower() == "month"), None)
    if year_col is None or month_col is None:
        logger.warning("EPU: columnas Year/Month no encontradas.")
        return None

    out = df[[year_col, month_col, epu_col]].copy()
    out.columns = ["Year", "Month", "epu_raw"]
    out = out.dropna(subset=["Year", "Month", "epu_raw"])
    out["Year"]    = out["Year"].astype(int)
    out["Month"]   = out["Month"].astype(int)
    out["epu_raw"] = pd.to_numeric(out["epu_raw"], errors="coerce")
    out = out.dropna(subset=["epu_raw"])

    logger.info(
        "EPU: Excel descargado — %d observaciones mensuales (%d-%d).",
        len(out), out["Year"].min(), out["Year"].max(),
    )
    return out


# =============================================================================
# Tarea Prefect: fetch_epu_data
# =============================================================================

@task(
    name="fetch_epu_data",
    retries=2,
    retry_delay_seconds=120,
    description="Descarga EPU mensual de policyuncertainty.com y normaliza con z-score.",
)
def fetch_epu_data() -> pd.DataFrame:
    """
    Descarga, normaliza y re-indexa el índice EPU de EE.UU. a frecuencia diaria.

    El índice EPU de Baker, Bloom & Davis (2016) mide la incertidumbre sobre
    la política económica a partir de cobertura de prensa, disposiciones fiscales
    pendientes y desacuerdo entre previsores. Se descarga el Excel mensual oficial
    de https://www.policyuncertainty.com/media/US_Policy_Uncertainty_Data.xlsx.

    Normalización
    -------------
    Se aplica z-score expanding (causal, sin lookahead):
        epu_normalized_t = (EPU_t - mean(EPU_1..EPU_t)) / std(EPU_1..EPU_t)

    La normalización expanding garantiza que el valor en t solo usa historia ≤ t,
    eliminando el sesgo de lookahead (PIT-01). La serie EPU arranca ~1985, por lo
    que al llegar a 2000 ya hay ~180 meses de warm-up y la media/std son estables.

    PIT-02 fix: shift de publicación
    ---------------------------------
    El EPU del mes M se publica a principios de M+1. Antes de este fix,
    el valor EPU_{M} se asignaba a los días del mes M, introduciendo
    lookahead de hasta 30 días. El fix desplaza el índice +1 mes antes
    del forward-fill: EPU_{M-1} queda asignado a los días del mes M.
    Cobertura 2000+: intacta (la serie comienza ~1985).

    Returns
    -------
    pd.DataFrame
        Una columna: ``epu_normalized`` (float). Índice ``DatetimeIndex``
        con nombre ``"date"``. Vacío si la descarga falla.
    """
    try:
        epu_raw = _download_epu_excel()

        if epu_raw is None or epu_raw.empty:
            return pd.DataFrame(columns=["epu_normalized"])

        # Construir DatetimeIndex mensual (primer día de cada mes)
        epu_raw["date"] = pd.to_datetime(
            epu_raw["Year"].astype(str) + "-" + epu_raw["Month"].astype(str).str.zfill(2) + "-01"
        )

        epu_monthly = epu_raw.set_index("date")["epu_raw"].sort_index()

        # Z-score expanding (causal, sin lookahead): cada mes t usa solo historia ≤ t.
        # La serie EPU arranca ~1985, así que al llegar a 2000 ya tiene ~180 obs de
        # warm-up y la media/std expanding son estables.
        exp_mean = epu_monthly.expanding(min_periods=1).mean()
        exp_std  = epu_monthly.expanding(min_periods=2).std()
        valid_std = exp_std.where(exp_std > 0, np.nan)
        epu_norm = (epu_monthly - exp_mean) / valid_std
        # NaN de los 1-2 primeros meses (sin std) se deja como NaN — no se sustituye
        # por 0.0, que sería un neutro artificial en un período sin datos suficientes.

        # PIT-02 fix: desplazar la serie 1 mes adelante antes del forward-fill.
        # El EPU del mes M se publica a principios de M+1 y no está disponible durante M.
        # Al adelantar el índice un mes, el valor EPU_{M-1} queda asignado a los días
        # del mes M → corrección de lookahead de hasta 30 días.
        # Impacto en cobertura 2000+: ninguno (EPU comienza ~1985; el shift de 1 mes
        # deja diciembre 1999 como primer valor disponible para enero 2000).
        epu_norm.index = epu_norm.index + pd.DateOffset(months=1)

        # Forward-fill a frecuencia diaria: reindex al rango completo de días
        full_daily_idx = pd.date_range(
            start=epu_norm.index.min(),
            end=date.today(),
            freq="D",
        )
        epu_daily = epu_norm.reindex(full_daily_idx).ffill()
        epu_daily.name = "epu_normalized"
        epu_daily.index.name = "date"

        not_null = int(epu_daily.notna().sum())
        logger.info(
            "EPU: expanding z-score (PIT-01 + PIT-02 lag fix) | "
            "%d obs diarias (ffill desde mensual, shift +1 mes).",
            not_null,
        )

        return epu_daily.to_frame()

    except Exception as exc:
        logger.warning(
            "[EPU] Fallo best-effort: %s. Devolviendo DataFrame vacío.",
            exc,
        )
        return pd.DataFrame(columns=["epu_normalized"])


# =============================================================================
# Tarea Prefect: merge_epu_into_featured
# =============================================================================

@task(
    name="merge_epu_into_featured",
    retries=1,
    retry_delay_seconds=30,
    description="Combina epu_normalized con el dict de features por ticker.",
)
def merge_epu_into_featured(
    featured_data: Dict[str, pd.DataFrame],
    epu_data: pd.DataFrame,
) -> Dict[str, pd.DataFrame]:
    """
    Hace LEFT JOIN de epu_normalized sobre cada DataFrame de featured_data.

    Si epu_data está vacío (fetch fallido), añade la columna con NULL sin
    alterar el resto del DataFrame. La función degrada graciosamente.

    Parameters
    ----------
    featured_data:
        Diccionario {ticker: DataFrame} con DatetimeIndex.
    epu_data:
        Salida de fetch_epu_data(). Columna epu_normalized, DatetimeIndex.

    Returns
    -------
    Dict[str, pd.DataFrame]
        Mismo diccionario con columna epu_normalized añadida en cada ticker.
    """
    result = dict(featured_data)

    for ticker, df in featured_data.items():
        if df.empty:
            result[ticker] = df
            continue

        df_copy = df.copy()
        if not isinstance(df_copy.index, pd.DatetimeIndex):
            df_copy.index = pd.DatetimeIndex(df_copy.index)

        if not epu_data.empty and "epu_normalized" in epu_data.columns:
            merged = df_copy.join(epu_data[["epu_normalized"]], how="left")
        else:
            merged = df_copy.copy()
            merged["epu_normalized"] = np.nan

        result[ticker] = merged
        logger.info(
            "[%s] epu_normalized: %d non-null / %d filas.",
            ticker,
            int(merged["epu_normalized"].notna().sum()),
            len(merged),
        )

    return result


# =============================================================================
# Tarea Prefect: compute_fear_greed_proxy
# =============================================================================

@task(
    name="compute_fear_greed_proxy",
    retries=1,
    retry_delay_seconds=30,
    description="Calcula el proxy Fear & Greed [0,1] a partir de VIX, momentum y régimen.",
)
def compute_fear_greed_proxy(
    featured_data: Dict[str, pd.DataFrame],
) -> Dict[str, pd.DataFrame]:
    """
    Calcula el índice Fear & Greed proxy para cada ticker en featured_data.

    AVISO: Este es un proxy propio, NO el índice CNN Fear & Greed oficial.
    Se construye a partir de cuatro componentes de mercado de dominio público,
    todos ya calculados en pasos anteriores del pipeline.

    Componentes y pesos (0.25 cada uno)
    ------------------------------------
    C1 — VIX invertido:
        (100 - vix_level) / 100
        VIX alto → C1 bajo → miedo. Ejemplo: VIX=20 → C1=0.80, VIX=40 → C1=0.60.

    C2 — Momentum 21d normalizado por su volatilidad histórica:
        (tanh(momentum_21d / rolling_std_63d(momentum_21d)) + 1) / 2
        - La división por std_63d normaliza la magnitud (dimensionless).
        - tanh mapea a (-1, 1): momentum fuerte positivo → C2 ≈ 1 (greed).
        - Sumando 1 y dividiendo entre 2: escala a (0, 1).

    C3 — VIX relativo al promedio semestral, invertido:
        (2 - vix_ratio_6m) / 2
        vix_ratio_6m = VIX / media_126d(VIX).
        ratio=1.0 (VIX en su media) → C3=0.50 (neutral)
        ratio=0.5 (VIX muy bajo)    → C3=0.75 (greed)
        ratio=2.0 (VIX el doble)    → C3=0.00 (fear)

    C4 — Régimen alcista:
        is_bull_regime (0.0 o 1.0)
        adj_close > SMA200 → C4=1.0 → contribuye a greed.

    Resultado:
        fear_greed_proxy = clip(0.25 * (C1 + C2 + C3 + C4), 0.0, 1.0)

    La fila es NULL si alguno de {vix_level, vix_ratio_6m, momentum_21d,
    is_bull_regime} es NULL en esa fecha.

    Precondiciones
    --------------
    Debe ejecutarse DESPUÉS de:
      - merge_sentiment()          → vix_close
      - compute_vix_features()     → vix_level, vix_ratio_6m
      - generate_features()        → momentum_21d
      - features.py (PART C)       → is_bull_regime

    Parameters
    ----------
    featured_data:
        Diccionario {ticker: DataFrame} con las columnas requeridas.

    Returns
    -------
    Dict[str, pd.DataFrame]
        Mismo diccionario con columna fear_greed_proxy añadida.
    """
    _REQUIRED = ["vix_level", "vix_ratio_6m", "momentum_21d", "is_bull_regime"]
    result = dict(featured_data)

    for ticker, df in featured_data.items():
        if df.empty:
            result[ticker] = df
            continue

        df_copy = df.copy()

        # Verificar columnas requeridas
        missing = [c for c in _REQUIRED if c not in df_copy.columns]
        if missing:
            logger.warning(
                "[%s] fear_greed_proxy: columnas ausentes %s — será NULL.",
                ticker, missing,
            )
            df_copy["fear_greed_proxy"] = np.nan
            result[ticker] = df_copy
            continue

        vix  = df_copy["vix_level"].astype(float)
        r6m  = df_copy["vix_ratio_6m"].astype(float)
        mom  = df_copy["momentum_21d"].astype(float)
        bull = df_copy["is_bull_regime"].astype(float)

        # C1: VIX invertido
        c1 = (100.0 - vix) / 100.0

        # C2: Momentum normalizado
        std_mom = mom.rolling(_FG_MOM_STD_WINDOW, min_periods=max(1, _FG_MOM_STD_WINDOW // 2)).std()
        std_mom = std_mom.replace(0.0, _FG_STD_EPSILON)  # evitar div/0
        c2 = (np.tanh(mom / std_mom) + 1.0) / 2.0

        # C3: VIX relativo invertido
        c3 = (2.0 - r6m) / 2.0

        # C4: Régimen alcista (0 o 1)
        c4 = bull

        # Suma ponderada → clip a [0, 1]
        proxy_raw = 0.25 * (c1 + c2 + c3 + c4)
        proxy = proxy_raw.clip(0.0, 1.0)

        # NULL donde algún input requerido es NULL
        any_null = vix.isna() | r6m.isna() | mom.isna() | bull.isna()
        proxy = proxy.where(~any_null, np.nan)

        df_copy["fear_greed_proxy"] = proxy
        result[ticker] = df_copy

        not_null = int(proxy.notna().sum())
        logger.info(
            "[%s] fear_greed_proxy: %d non-null | mean=%.3f, min=%.3f, max=%.3f.",
            ticker, not_null,
            float(proxy.mean()) if not_null > 0 else float("nan"),
            float(proxy.min())  if not_null > 0 else float("nan"),
            float(proxy.max())  if not_null > 0 else float("nan"),
        )

    return result
