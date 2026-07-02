-- ─────────────────────────────────────────────────────────────────────────────
-- 030_sp500_constituents.sql
-- DDL exacto derivado de: psql market_data -c "\d sp500_constituents"
-- La tabla existía en market_data sin migración rastreable (creada manualmente).
-- ─────────────────────────────────────────────────────────────────────────────
BEGIN;

CREATE TABLE IF NOT EXISTS public.sp500_constituents (
    symbol      VARCHAR(20)               NOT NULL,
    name        VARCHAR(200),
    weight      NUMERIC(10, 6),
    rank        SMALLINT,
    updated_at  TIMESTAMP WITH TIME ZONE  NOT NULL DEFAULT now(),
    CONSTRAINT sp500_constituents_pkey PRIMARY KEY (symbol)
);

CREATE INDEX IF NOT EXISTS idx_sp500_constituents_rank
    ON public.sp500_constituents (rank);

COMMIT;
