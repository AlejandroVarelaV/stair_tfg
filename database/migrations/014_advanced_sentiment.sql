-- ─────────────────────────────────────────────────────────────────────────────
-- 014_advanced_sentiment.sql — Features de sentimiento macro avanzados.
--
-- Añade dos columnas a market_features para capturar incertidumbre de
-- política económica y el estado emocional del mercado de forma cuantitativa.
--
-- FEATURE 1 — epu_normalized (Economic Policy Uncertainty Index)
--   Fuente: Baker, Bloom & Davis (2016). "Measuring Economic Policy
--           Uncertainty." Quarterly Journal of Economics 131(4): 1593-1636.
--           Datos: https://www.policyuncertainty.com/us_monthly.html
--   Cálculo: z-score histórico del índice EPU mensual de EEUU.
--             epu_normalized = (EPU - media_histórica) / std_histórica
--   Periodicidad: mensual → forward-fill a diario.
--   NULL: durante los primeros meses hasta calcular el z-score, y cuando
--         la descarga del Excel de policyuncertainty.com falla.
--   Interpretación: >0 = incertidumbre sobre media histórica (bajista);
--                   <0 = certidumbre relativa (alcista).
--
-- FEATURE 2 — fear_greed_proxy (Índice de Miedo/Codicia — proxy propio)
--   AVISO: Este es un proxy construido con componentes de mercado públicos.
--          NO es el CNN Fear & Greed Index oficial (CNN no tiene API pública).
--          Diseñado para el TFG como aproximación reproducible y auditada.
--   Fórmula (pesos iguales, 0.25 cada componente):
--     component_1 = (100 - vix_level) / 100          [VIX invertido]
--     component_2 = (tanh(mom_21d / rolling_std_63d(mom_21d)) + 1) / 2 [momentum]
--     component_3 = (2 - vix_ratio_6m) / 2           [VIX relativo invertido]
--     component_4 = is_bull_regime                    [régimen alcista]
--     fear_greed_proxy = clip(0.25 * sum(components), 0, 1)
--   Rango: [0, 1] donde 0=pánico extremo, 1=avaricia extrema.
--   NULL cuando algún componente requerido es NULL.
-- ─────────────────────────────────────────────────────────────────────────────

BEGIN;

ALTER TABLE market_features
    ADD COLUMN IF NOT EXISTS epu_normalized   DOUBLE PRECISION DEFAULT NULL,
    ADD COLUMN IF NOT EXISTS fear_greed_proxy DOUBLE PRECISION DEFAULT NULL;

COMMENT ON COLUMN market_features.epu_normalized IS
    'Z-score histórico del índice EPU mensual de EEUU (Baker, Bloom & Davis, 2016). '
    'Forward-filled de mensual a diario. NULL si la descarga falla o sin historial.';

COMMENT ON COLUMN market_features.fear_greed_proxy IS
    'Proxy propio del índice Fear & Greed [0,1]. NO es el índice CNN oficial. '
    'Combina VIX invertido, momentum normalizado, VIX relativo e is_bull_regime '
    'con pesos iguales (0.25 cada uno). Recortado a [0,1].';

CREATE INDEX IF NOT EXISTS idx_mf_epu
    ON market_features (ticker, date)
    WHERE epu_normalized IS NOT NULL;

COMMIT;
