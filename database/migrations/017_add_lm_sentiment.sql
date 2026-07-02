-- ─────────────────────────────────────────────────────────────────────────────
-- 017_add_lm_sentiment.sql — Features de sentimiento léxico Loughran-McDonald
--
-- Añade tres columnas a market_features derivadas del léxico financiero de
-- Loughran & McDonald (2011), aplicadas sobre las noticias de news_sentiment_raw.
--
-- Justificación académica
-- -----------------------
-- Los léxicos genéricos (Harvard General Inquirer) malclasifican ~73% de las
-- palabras en textos financieros. El léxico LM, construido sobre 10-Ks de la SEC,
-- es la referencia estándar en NLP financiero cuantitativo.
--
-- Referencia:
--   Loughran, T., & McDonald, B. (2011). When Is a Liability Not a Liability?
--   Textual Analysis, Dictionaries, and 10-Ks.
--   The Journal of Finance, 66(1), 35–65.
--   https://doi.org/10.1111/j.1540-6261.2010.01625.x
--
-- FEATURE 1 — news_lm_pos_ratio
--   Fracción de palabras positivas según el léxico LM en las noticias del
--   día anterior (causalidad garantizada: noticias de T → feature de T+1).
--   Rango: [0, 1]. NULL si no hay noticias ese día.
--
-- FEATURE 2 — news_lm_neg_ratio
--   Fracción de palabras negativas según el léxico LM en las noticias del
--   día anterior. Rango: [0, 1]. NULL si no hay noticias ese día.
--
-- FEATURE 3 — news_lm_polarity
--   Polaridad neta: (pos - neg) / (pos + neg + ε) ∈ [-1, 1].
--   ε = 1e-8 evita división por cero cuando pos=neg=0.
--   Diferencia clave respecto a news_sentiment_score: las features LM se
--   calculan directamente sobre el texto (palabras), mientras que
--   news_sentiment_score viene del modelo NLP de AlphaVantage (caja negra).
--
-- Reversión
-- ---------
-- Para revertir esta migración:
--   ALTER TABLE market_features
--     DROP COLUMN IF EXISTS news_lm_pos_ratio,
--     DROP COLUMN IF EXISTS news_lm_neg_ratio,
--     DROP COLUMN IF EXISTS news_lm_polarity;
-- ─────────────────────────────────────────────────────────────────────────────

BEGIN;

ALTER TABLE market_features
    ADD COLUMN IF NOT EXISTS news_lm_pos_ratio  DOUBLE PRECISION DEFAULT NULL,
    ADD COLUMN IF NOT EXISTS news_lm_neg_ratio  DOUBLE PRECISION DEFAULT NULL,
    ADD COLUMN IF NOT EXISTS news_lm_polarity   DOUBLE PRECISION DEFAULT NULL;

COMMENT ON COLUMN market_features.news_lm_pos_ratio IS
    'Fracción de palabras positivas según el léxico Loughran-McDonald (2011) '
    'en las noticias del día anterior (news_sentiment_raw). '
    'Rango [0, 1]. NULL si no hay noticias ese día. '
    'Complementaria (no sustitutiva) de news_sentiment_score (AlphaVantage).';

COMMENT ON COLUMN market_features.news_lm_neg_ratio IS
    'Fracción de palabras negativas según el léxico Loughran-McDonald (2011) '
    'en las noticias del día anterior (news_sentiment_raw). '
    'Rango [0, 1]. NULL si no hay noticias ese día.';

COMMENT ON COLUMN market_features.news_lm_polarity IS
    'Polaridad LM: (pos - neg) / (pos + neg + 1e-8) ∈ [-1, 1]. '
    'Calculada sobre las noticias del día anterior. '
    'NULL si no hay noticias ese día. '
    'Ref: Loughran & McDonald (2011), Journal of Finance, 66(1), 35–65.';

CREATE INDEX IF NOT EXISTS idx_mf_lm_sentiment
    ON market_features (ticker, date)
    WHERE news_lm_polarity IS NOT NULL;

COMMIT;
