-- =============================================================================
-- 045_login_attempts.sql
-- Freno de fuerza bruta en POST /login. Desde el commit 2e1e505, un intento
-- contra un email que no existe paga el mismo bcrypt (via verify_password_dummy)
-- que uno contra una cuenta real -- necesario para cerrar el oraculo de
-- temporizacion, pero tambien significa que un diccionario de emails puede
-- agotar CPU sin acertar ni una contrasena. Esta tabla cuenta los fallos.
--
-- A diferencia de password_reset_codes y email_verification_codes, NO cuelga
-- de users por FK: hay que contar intentos contra emails que pueden no
-- existir. Si solo se contaran los de cuentas reales, el freno no se
-- aplicaria a la mitad de los ataques y -- peor -- el hecho de que se
-- aplicara seria en si mismo la senal de que la cuenta existe. La clave es
-- el email hasheado (email_hash, ver api/auth/security.py:
-- hash_login_attempt_email), nunca la direccion en claro de alguien que
-- puede no estar registrado.
--
-- Las defensas viven en api/auth/security.py (LOGIN_MAX_FAILURES,
-- LOGIN_FAILURE_WINDOW_MINUTES) y api/routers/auth.py (orden de
-- comprobaciones dentro de login()); esta tabla solo persiste el estado que
-- esas defensas necesitan. Una fila por fallo, como hace
-- email_verification_codes con los codigos emitidos -- no una fila por
-- email con contador incrementado, para poder calcular un Retry-After real
-- a partir del fallo mas antiguo vivo en la ventana.
-- =============================================================================
BEGIN;

CREATE TABLE IF NOT EXISTS public.login_attempts (
    id           BIGSERIAL     PRIMARY KEY,
    email_hash   TEXT          NOT NULL,
    attempted_at TIMESTAMPTZ   NOT NULL DEFAULT now()
);

-- Consulta del contador (fallos de un email_hash dentro de la ventana) y
-- del fallo mas antiguo vivo (para el Retry-After) -- ver
-- api/auth/login_attempts_db.py.
CREATE INDEX IF NOT EXISTS idx_login_attempts_email_hash_attempted_at
    ON public.login_attempts (email_hash, attempted_at);

-- Purga por antiguedad (mas de 24h), disparada en la misma transaccion que
-- cada insercion de fallo -- NO por numero de filas, que dejaria al propio
-- atacante decidir cuando se dispara la limpieza y le permitiria usarla
-- para borrar justo los contadores que le estorban. Este indice es el que
-- usa esa purga.
CREATE INDEX IF NOT EXISTS idx_login_attempts_attempted_at
    ON public.login_attempts (attempted_at);

COMMENT ON TABLE public.login_attempts IS
    'Fallos de POST /login, uno por fila, indexados por email_hash -- no por '
    'user_id, porque hay que frenar tambien los intentos contra emails que '
    'no existen (ver docstring de arriba y de api/routers/auth.py). Se purga '
    'sola: cada insercion borra, en la misma transaccion, las filas de mas '
    'de 24h (ver api/auth/login_attempts_db.py:record_failure).';

COMMENT ON COLUMN public.login_attempts.email_hash IS
    'HMAC-SHA256 del email en minusculas con PASSWORD_RESET_PEPPER y '
    'separacion de dominio "login_attempt:{email}" (ver '
    'api/auth/security.py:hash_login_attempt_email) -- nunca el email en '
    'claro de alguien que puede no estar registrado. Determinista a '
    'proposito: el contador busca por igualdad de email_hash.';

COMMENT ON COLUMN public.login_attempts.attempted_at IS
    'Momento del fallo. El contador de la ventana filtra por esta columna '
    '(LOGIN_FAILURE_WINDOW_MINUTES, api/auth/security.py) y el Retry-After '
    'del 429 se calcula a partir del valor minimo dentro de esa ventana.';

COMMIT;

-- =============================================================================
-- ROLLBACK
-- =============================================================================
-- BEGIN;
-- DROP TABLE IF EXISTS public.login_attempts;
-- COMMIT;
