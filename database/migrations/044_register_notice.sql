-- =============================================================================
-- 044_register_notice.sql
-- POST /register responde ahora siempre igual (202, cuerpo fijo) exista o no
-- el email -- ver api/routers/auth.py::register. Cuando el email ya existe,
-- se manda un aviso de pre-secuestro de cuenta al titular real (alguien
-- registro esa direccion antes que el, sin verificarla, y la victima podria
-- verificar sin querer la cuenta del atacante si pidiera un codigo desde
-- /verificar sin haber sido avisada antes).
--
-- Esta columna es el freno contra el bombardeo de buzon: sin ella, cualquiera
-- podria llenar la bandeja de otra persona repitiendo el formulario de
-- registro con su email. Nullable, sin backfill -- las cuentas existentes
-- no han recibido nunca este aviso.
-- =============================================================================
BEGIN;

ALTER TABLE public.users
    ADD COLUMN IF NOT EXISTS last_register_notice_at TIMESTAMPTZ NULL;

COMMENT ON COLUMN public.users.last_register_notice_at IS
    'Ultima vez que se envio el aviso de "ya existe una cuenta con este '
    'email" al intentar registrar un email ya existente (ver '
    'api/routers/auth.py::register). El aviso solo se reenvia si esta '
    'columna es NULL o tiene mas de una hora (api/auth/db.py::'
    'claim_register_notice_slot) -- evita que repetir el formulario de '
    'registro contra el mismo email sirva para bombardear el buzon de su '
    'titular.';

COMMIT;

-- =============================================================================
-- ROLLBACK
-- =============================================================================
-- BEGIN;
-- ALTER TABLE public.users DROP COLUMN IF EXISTS last_register_notice_at;
-- COMMIT;
