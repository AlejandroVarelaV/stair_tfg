-- ─────────────────────────────────────────────────────────────────────────────
-- 038_refresh_tokens.sql
-- Refresh token rotativo en cookie httpOnly. El access token sigue siendo un
-- JWT stateless en memoria del cliente (ver api/auth/security.py); el refresh
-- es opaco (un string aleatorio, no un JWT) y se persiste aqui para poder
-- REVOCARLO -- hoy "cerrar sesion" solo olvida el token en el cliente, no
-- invalida nada en el servidor.
--
-- ROTACION Y REUSO:
--   Cada vez que se usa un refresh token para pedir un access token nuevo,
--   el token usado se marca revoked_at + replaced_by apuntando al nuevo, y
--   se emite un token nuevo en la MISMA family_id. Si alguien presenta un
--   token que ya tiene replaced_by (o revoked_at) puesto, es senal de que el
--   token fue robado y reutilizado -- se revoca la family_id entera, no solo
--   ese token, porque no se puede distinguir cual de las dos partes (usuario
--   legitimo o atacante) es la que esta reutilizando.
-- ─────────────────────────────────────────────────────────────────────────────
BEGIN;

CREATE TABLE IF NOT EXISTS public.refresh_tokens (
    id            BIGSERIAL     PRIMARY KEY,
    user_id       BIGINT        NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token_hash    TEXT          NOT NULL UNIQUE,
    family_id     UUID          NOT NULL,
    issued_at     TIMESTAMPTZ   NOT NULL DEFAULT now(),
    expires_at    TIMESTAMPTZ   NOT NULL,
    revoked_at    TIMESTAMPTZ   NULL,
    replaced_by   BIGINT        NULL REFERENCES public.refresh_tokens(id) ON DELETE SET NULL,
    user_agent    TEXT          NULL,
    ip            INET          NULL
);

-- Sesiones vivas de un usuario (para listarlas o revocarlas todas).
CREATE INDEX IF NOT EXISTS idx_refresh_tokens_user_alive
    ON public.refresh_tokens (user_id)
    WHERE revoked_at IS NULL;

-- Revocar toda la cadena de rotaciones de una sesion de una sola vez.
CREATE INDEX IF NOT EXISTS idx_refresh_tokens_family
    ON public.refresh_tokens (family_id);

-- El UNIQUE de token_hash ya crea su propio indice btree; no se duplica.

COMMENT ON TABLE public.refresh_tokens IS
    'Refresh tokens opacos y persistidos para poder revocarlos server-side. '
    'El access token (JWT) sigue siendo stateless; esta tabla solo cubre el '
    'refresh, que viaja en cookie httpOnly.';

COMMENT ON COLUMN public.refresh_tokens.token_hash IS
    'HASH del token, nunca el token en claro: si alguien lee la BD no puede '
    'suplantar a nadie con el valor de esta columna. El lookup en login/ '
    'refresh es por hash exacto del token recibido en la cookie.';

COMMENT ON COLUMN public.refresh_tokens.family_id IS
    'Agrupa la cadena de rotaciones de una misma sesion. Si se detecta reuso '
    'de un token ya rotado (senal de robo), se revoca la family_id entera, '
    'no solo el token individual reutilizado.';

COMMENT ON COLUMN public.refresh_tokens.replaced_by IS
    'Auto-FK: al rotar un token, el token viejo apunta aqui al nuevo que lo '
    'sustituyo. Permite reconstruir la cadena de rotacion y detectar reuso '
    '(presentar un token que ya tiene replaced_by poblado).';

COMMIT;

-- =============================================================================
-- ROLLBACK
-- =============================================================================
-- BEGIN;
-- DROP TABLE IF EXISTS public.refresh_tokens;
-- COMMIT;
