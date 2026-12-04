-- =============================================================================
-- 046_endpoint_quota.sql
-- Cuota diaria por usuario y endpoint. Protege POST /backtest/run y POST
-- /analysis/backtest-summary (ver api/quota_db.py, api/routers/backtest.py,
-- api/routers/analysis.py): ambos son endpoints costosos -- inferencia ML
-- completa o una llamada de pago a la API de Groq -- solo protegidos hasta
-- ahora por autenticación, sin límite de repeticiones.
--
-- Una fila por (user_id, endpoint, quota_date), con un contador que se
-- incrementa atómicamente vía INSERT ... ON CONFLICT DO UPDATE ... WHERE
-- count < limit RETURNING count (ver api/quota_db.py::reserve) -- nunca un
-- SELECT-then-UPDATE, que sería vulnerable a una carrera TOCTOU entre dos
-- peticiones concurrentes del mismo usuario.
--
-- quota_date es la fecha UTC calculada en Python (datetime.now(timezone.
-- utc).date()), no CURRENT_DATE de Postgres -- el corte de medianoche debe
-- ser el mismo con independencia del TZ de la sesión/servidor.
-- =============================================================================
BEGIN;

CREATE TABLE IF NOT EXISTS public.endpoint_quota (
    user_id    BIGINT  NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    endpoint   TEXT    NOT NULL,
    quota_date DATE    NOT NULL,
    count      INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, endpoint, quota_date)
);

-- Purga por antigüedad (api/quota_db.py::reserve borra, en la misma
-- transacción que cada reserva, las filas de más de 7 días).
CREATE INDEX IF NOT EXISTS idx_endpoint_quota_quota_date
    ON public.endpoint_quota (quota_date);

COMMENT ON TABLE public.endpoint_quota IS
    'Contador de usos diarios por usuario y endpoint (POST /backtest/run, '
    'POST /analysis/backtest-summary). Reserva atómica vía INSERT ... ON '
    'CONFLICT DO UPDATE ... WHERE count < limit RETURNING count -- sin fila '
    'devuelta significa cuota agotada (ver api/quota_db.py::reserve). Se '
    'purga sola: cada reserva borra, en la misma transacción, las filas de '
    'más de 7 días.';

COMMENT ON COLUMN public.endpoint_quota.endpoint IS
    'Identificador lógico del endpoint protegido, no la ruta HTTP literal '
    '-- p.ej. ''backtest_run'', ''ai_analysis''. Permite añadir cuotas para '
    'endpoints nuevos sin migración adicional.';

COMMENT ON COLUMN public.endpoint_quota.quota_date IS
    'Fecha UTC del día de la cuota, calculada en Python con datetime.now('
    'timezone.utc).date() -- nunca CURRENT_DATE de Postgres, para que el '
    'reinicio de cuota a medianoche sea independiente del TZ de la sesión.';

COMMIT;

-- =============================================================================
-- ROLLBACK
-- =============================================================================
-- BEGIN;
-- DROP TABLE IF EXISTS public.endpoint_quota;
-- COMMIT;
