-- =============================================================================
-- Migration 003: Sentiment Analysis Columns & Tables
-- Project: Plataforma de Análisis Financiero
-- =============================================================================
-- Adds VIX and news sentiment signals to market_features, and creates the
-- raw news sentiment storage table used by the AlphaVantage ingestion pipeline.
-- =============================================================================


-- -----------------------------------------------------------------------------
-- PASO 1: Añadir columnas de sentimiento a market_features
-- -----------------------------------------------------------------------------

ALTER TABLE market_features
    ADD COLUMN IF NOT EXISTS vix_close             NUMERIC(8,2),
    ADD COLUMN IF NOT EXISTS vix_sentiment         NUMERIC(6,4),
    ADD COLUMN IF NOT EXISTS news_sentiment_score  NUMERIC(6,4),
    ADD COLUMN IF NOT EXISTS news_article_count    SMALLINT;

-- vix_close: valor de cierre diario del VIX (puntos)
COMMENT ON COLUMN market_features.vix_close IS
    'Valor de cierre diario del VIX (puntos).';

-- vix_sentiment: VIX normalizado en [-3, +3]. Negativo = miedo.
-- Fórmula: -(vix_close - rolling_mean_252d) / rolling_std_252d
COMMENT ON COLUMN market_features.vix_sentiment IS
    'VIX normalizado en [-3, +3]. Negativo indica miedo elevado. '
    'Fórmula: -(vix_close - rolling_mean_252d) / rolling_std_252d '
    '(ventana de 252 días hábiles, equivalente a 1 año).';

-- news_sentiment_score: media ponderada por relevance_score de noticias
-- AlphaVantage del día T-1. Rango [-1, +1]. NULL si no hay noticias ese día.
COMMENT ON COLUMN market_features.news_sentiment_score IS
    'Media ponderada por relevance_score de las noticias AlphaVantage '
    'del día T-1. Rango [-1, +1]. NULL si no hay artículos ese día.';

-- news_article_count: número de artículos usados en el agregado
COMMENT ON COLUMN market_features.news_article_count IS
    'Número de artículos de noticias utilizados para calcular '
    'news_sentiment_score en ese día.';


-- -----------------------------------------------------------------------------
-- PASO 2: Tabla de almacenamiento de sentimiento raw de noticias
-- -----------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS news_sentiment_raw (
    id               BIGSERIAL    PRIMARY KEY,

    -- Ticker mencionado literalmente en el artículo (p. ej. "AAPL")
    ticker_mentioned VARCHAR(20)  NOT NULL,

    -- Ticker de mercado normalizado contra el que se agrega (p. ej. "SPY")
    market_ticker    VARCHAR(20)  NOT NULL,

    published_at     TIMESTAMPTZ  NOT NULL,
    title            TEXT,
    url              TEXT,

    -- Score de sentimiento del artículo en rango [-1, +1]
    sentiment_score  NUMERIC(6,4) NOT NULL,

    -- Peso de relevancia del artículo para market_ticker, rango [0, 1]
    relevance_score  NUMERIC(6,4) NOT NULL,

    -- Fuente del feed de noticias (por defecto AlphaVantage)
    source           VARCHAR(50)  NOT NULL DEFAULT 'alphavantage',

    -- Timestamp de ingesta en el pipeline
    fetched_at       TIMESTAMPTZ  NOT NULL DEFAULT NOW(),

    -- Evita duplicados: un artículo no puede repetirse para el mismo ticker
    CONSTRAINT nsr_ticker_url_uk UNIQUE (market_ticker, url)
);

COMMENT ON TABLE news_sentiment_raw IS
    'Almacenamiento raw de señales de sentimiento de noticias por artículo. '
    'Fuente principal: AlphaVantage News Sentiment API. '
    'Los agregados diarios se calculan en el pipeline y se escriben '
    'en market_features.news_sentiment_score.';

-- Índice principal de consulta: buscar noticias de un ticker en un rango de fechas
CREATE INDEX IF NOT EXISTS idx_nsr_market_ticker_date
    ON news_sentiment_raw (market_ticker, published_at DESC);

-- Índice para monitorización de ingesta: artículos ya procesados por ticker
CREATE INDEX IF NOT EXISTS idx_nsr_status
    ON news_sentiment_raw (market_ticker, fetched_at DESC)
    WHERE sentiment_score IS NOT NULL;
