-- =============================================================================
-- 043_email_verification_codes.sql
-- Verificacion de email por codigo numerico de 6 digitos enviado por email
-- (NO por enlace: el proveedor de correo transaccional reescribe toda URL
-- para pasar por su propio redirector, lo que dejaria el token de
-- verificacion almacenado en un tercero -- ver 042_password_reset_codes.sql,
-- mismo motivo, mismo proveedor).
--
-- La cuenta se crea SIN verificar (users.is_verified default false, migracion
-- 031) y el registro no cambia en esta migracion: is_verified pasa a true
-- solo al confirmar este codigo. Sin backfill -- las cuentas existentes se
-- quedan is_verified=false a proposito, hasta que pasen por el flujo real.
--
-- Un codigo de 6 digitos son solo 10^6 posibilidades, forzable por fuerza
-- bruta online si no se limita. Las defensas viven en api/auth/security.py y
-- api/routers/auth.py (contador de intentos, un solo codigo vivo por
-- usuario, HMAC-SHA256 con pepper de servidor, limite de emision por hora);
-- esta tabla solo persiste el estado que esas defensas necesitan. Misma
-- estructura que password_reset_codes -- ver esa migracion para el
-- razonamiento completo de cada columna.
-- =============================================================================
BEGIN;

CREATE TABLE IF NOT EXISTS public.email_verification_codes (
    id             BIGSERIAL     PRIMARY KEY,
    user_id        BIGINT        NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    code_hash      TEXT          NOT NULL,
    issued_at      TIMESTAMPTZ   NOT NULL DEFAULT now(),
    expires_at     TIMESTAMPTZ   NOT NULL,
    used_at        TIMESTAMPTZ   NULL,
    invalidated_at TIMESTAMPTZ   NULL,
    attempts       SMALLINT      NOT NULL DEFAULT 0
);

-- El codigo vivo de un usuario (para el lookup en /verify-email/confirm y
-- para invalidar el anterior al emitir uno nuevo). No hay UNIQUE global sobre
-- code_hash -- ver comentario de la columna mas abajo -- asi que el lookup es
-- siempre por user_id, nunca por hash solo.
CREATE INDEX IF NOT EXISTS idx_email_verification_codes_user_alive
    ON public.email_verification_codes (user_id)
    WHERE used_at IS NULL AND invalidated_at IS NULL;

-- Borrado periodico de filas caducadas (mantenimiento, no lo usa el flujo
-- normal de peticion/confirmacion).
CREATE INDEX IF NOT EXISTS idx_email_verification_codes_expires_at
    ON public.email_verification_codes (expires_at);

COMMENT ON TABLE public.email_verification_codes IS
    'Codigos numericos de 6 digitos para verificar la direccion de email tras '
    'el registro. El codigo en claro nunca se persiste ni se loguea, solo su '
    'HMAC (ver code_hash). Un usuario tiene como mucho un codigo vivo a la '
    'vez: emitir uno nuevo invalida los anteriores (invalidated_at). Al '
    'confirmarse con exito, users.is_verified pasa a true en la misma '
    'transaccion que mark_used (ver api/routers/auth.py).';

COMMENT ON COLUMN public.email_verification_codes.code_hash IS
    'HMAC-SHA256 del codigo con un pepper de servidor (PASSWORD_RESET_PEPPER, '
    'reutilizado -- ver api/auth/security.py:hash_verification_code -- con '
    'separacion de dominio por prefijo para que un hash de verificacion '
    'nunca coincida con uno de reset del mismo usuario), NO sha256 pelado -- '
    'un codigo de 6 digitos son solo 10^6 combinaciones, y sha256 sin pepper '
    'se rompe generando el millon de hashes fuera de la base de datos. A '
    'diferencia de refresh_tokens.token_hash, esta columna NO lleva UNIQUE: '
    'dos usuarios distintos pueden recibir el mismo codigo de 6 digitos por '
    'pura colision, y un UNIQUE global haria fallar la insercion del '
    'segundo. El lookup es siempre por user_id (ver el indice parcial de '
    'arriba), nunca por hash solo.';

COMMENT ON COLUMN public.email_verification_codes.used_at IS
    'Se rellena cuando el codigo se consume con exito en /verify-email/'
    'confirm. Un codigo usado no vuelve a ser valido aunque no haya expirado.';

COMMENT ON COLUMN public.email_verification_codes.invalidated_at IS
    'Se rellena cuando el codigo deja de ser el vivo sin haber sido usado: '
    'porque se emitio uno nuevo para el mismo usuario, o porque se agotaron '
    'los intentos permitidos (ver attempts).';

COMMENT ON COLUMN public.email_verification_codes.attempts IS
    'Intentos fallidos de verificacion contra este codigo. Al llegar al '
    'maximo (ver EMAIL_VERIFICATION_MAX_ATTEMPTS en api/auth/security.py) el '
    'codigo se invalida, cerrando la ventana de fuerza bruta online.';

COMMIT;

-- =============================================================================
-- ROLLBACK
-- =============================================================================
-- BEGIN;
-- DROP TABLE IF EXISTS public.email_verification_codes;
-- COMMIT;
