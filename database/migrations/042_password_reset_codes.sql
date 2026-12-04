-- =============================================================================
-- 042_password_reset_codes.sql
-- Recuperacion de contrasena por codigo numerico de 6 digitos enviado por
-- email (NO por enlace: el proveedor de correo transaccional reescribe toda
-- URL para pasar por su propio redirector, lo que dejaria el token de
-- recuperacion almacenado en un tercero -- verificado empiricamente).
--
-- Un codigo de 6 digitos son solo 10^6 posibilidades, forzable por fuerza
-- bruta online si no se limita. Las defensas viven en api/auth/security.py y
-- api/routers/auth.py (contador de intentos, un solo codigo vivo por
-- usuario, HMAC-SHA256 con pepper de servidor, limite de emision por hora);
-- esta tabla solo persiste el estado que esas defensas necesitan.
-- =============================================================================
BEGIN;

CREATE TABLE IF NOT EXISTS public.password_reset_codes (
    id             BIGSERIAL     PRIMARY KEY,
    user_id        BIGINT        NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    code_hash      TEXT          NOT NULL,
    issued_at      TIMESTAMPTZ   NOT NULL DEFAULT now(),
    expires_at     TIMESTAMPTZ   NOT NULL,
    used_at        TIMESTAMPTZ   NULL,
    invalidated_at TIMESTAMPTZ   NULL,
    attempts       SMALLINT      NOT NULL DEFAULT 0
);

-- El codigo vivo de un usuario (para el lookup en /password-reset/confirm y
-- para invalidar el anterior al emitir uno nuevo). No hay UNIQUE global sobre
-- code_hash -- ver comentario de la columna mas abajo -- asi que el lookup es
-- siempre por user_id, nunca por hash solo.
CREATE INDEX IF NOT EXISTS idx_password_reset_codes_user_alive
    ON public.password_reset_codes (user_id)
    WHERE used_at IS NULL AND invalidated_at IS NULL;

-- Borrado periodico de filas caducadas (mantenimiento, no lo usa el flujo
-- normal de peticion/confirmacion).
CREATE INDEX IF NOT EXISTS idx_password_reset_codes_expires_at
    ON public.password_reset_codes (expires_at);

COMMENT ON TABLE public.password_reset_codes IS
    'Codigos numericos de 6 digitos para recuperar contrasena por email. El '
    'codigo en claro nunca se persiste ni se loguea, solo su HMAC (ver '
    'code_hash). Un usuario tiene como mucho un codigo vivo a la vez: emitir '
    'uno nuevo invalida los anteriores (invalidated_at).';

COMMENT ON COLUMN public.password_reset_codes.code_hash IS
    'HMAC-SHA256 del codigo con un pepper de servidor (PASSWORD_RESET_PEPPER, '
    'ver api/auth/security.py), NO sha256 pelado -- un codigo de 6 digitos '
    'son solo 10^6 combinaciones, y sha256 sin pepper se rompe generando el '
    'millon de hashes fuera de la base de datos. A diferencia de '
    'refresh_tokens.token_hash, esta columna NO lleva UNIQUE: dos usuarios '
    'distintos pueden recibir el mismo codigo de 6 digitos por pura '
    'colision, y un UNIQUE global haria fallar la insercion del segundo. El '
    'lookup es siempre por user_id (ver el indice parcial de arriba), nunca '
    'por hash solo.';

COMMENT ON COLUMN public.password_reset_codes.used_at IS
    'Se rellena cuando el codigo se consume con exito en /password-reset/'
    'confirm. Un codigo usado no vuelve a ser valido aunque no haya expirado.';

COMMENT ON COLUMN public.password_reset_codes.invalidated_at IS
    'Se rellena cuando el codigo deja de ser el vivo sin haber sido usado: '
    'porque se emitio uno nuevo para el mismo usuario, o porque se agotaron '
    'los intentos permitidos (ver attempts).';

COMMENT ON COLUMN public.password_reset_codes.attempts IS
    'Intentos fallidos de verificacion contra este codigo. Al llegar al '
    'maximo (ver PASSWORD_RESET_MAX_ATTEMPTS en api/auth/security.py) el '
    'codigo se invalida, cerrando la ventana de fuerza bruta online.';

COMMIT;

-- =============================================================================
-- ROLLBACK
-- =============================================================================
-- BEGIN;
-- DROP TABLE IF EXISTS public.password_reset_codes;
-- COMMIT;
