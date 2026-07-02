-- =============================================================================
-- Migración 028: caché de briefings diarios generados por LLM
--
-- Propósito: evitar llamar a Groq en cada request. El endpoint /data/briefing
--   busca primero la fila de (hoy, ticker, locale); si existe la sirve
--   directamente. Si no, llama a Groq, guarda aquí y devuelve.
--
-- Keying por fecha: cubre "una vez al día" y coincide con la frecuencia del
--   pipeline de ingestión (batch diario). Cuando el pipeline automatizado
--   pre-genere el briefing, solo necesita INSERT aquí; el endpoint leerá.
--
-- Campos:
--   content          → texto generado por el LLM (llama-3.3-70b-versatile)
--   sentiment_summary→ positive/neutral/negative (de /news avg_score)
--   highlights       → JSONB: array de hasta 3 titulares clave
--   generated_at     → timestamp UTC de la llamada a Groq
-- =============================================================================

BEGIN;

CREATE TABLE IF NOT EXISTS public.daily_briefing (
    briefing_date     DATE                     NOT NULL,
    ticker            VARCHAR(20)              NOT NULL,
    locale            VARCHAR(5)               NOT NULL DEFAULT 'es',
    content           TEXT                     NOT NULL,
    sentiment_summary VARCHAR(20)              NOT NULL,
    highlights        JSONB                    NOT NULL DEFAULT '[]',
    generated_at      TIMESTAMPTZ              NOT NULL DEFAULT NOW(),

    PRIMARY KEY (briefing_date, ticker, locale)
);

COMMENT ON TABLE public.daily_briefing IS
    'Caché de briefings de mercado generados por LLM (Groq). '
    'Una fila por (fecha, ticker, locale). '
    'El endpoint /data/briefing inserta aquí la primera vez al día '
    'y sirve la fila cacheada en las siguientes llamadas. '
    'El pipeline automatizado puede pre-rellenar esta tabla.';

COMMENT ON COLUMN public.daily_briefing.content IS
    'Texto del briefing generado por llama-3.3-70b-versatile via Groq API.';

COMMENT ON COLUMN public.daily_briefing.highlights IS
    'Array JSON de hasta 3 titulares de noticias usados como highlights.';

COMMIT;

-- =============================================================================
-- ROLLBACK
-- =============================================================================
-- DROP TABLE IF EXISTS public.daily_briefing;
