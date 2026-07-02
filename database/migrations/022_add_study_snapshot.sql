-- migration 022_add_study_snapshot.sql
-- Añade n_trials_study_at_start a optuna_jobs para distinguir
-- "trials de esta sesión" de "trials acumulados del estudio".
--
-- Motivación:
--   Optuna persiste estudios entre sesiones (load_if_exists=True).
--   Sin esta columna, cuando un usuario relanza un estudio que ya tiene
--   50 trials, la barra de progreso mostraría "63/50" (63 acumulados vs
--   50 solicitados), lo que es confuso y técnicamente incorrecto.
--
--   Con esta columna:
--     n_trials_this_session  = n_trials_done - n_trials_study_at_start
--     n_trials_study_current = n_trials_done
--   La barra muestra "13/50 (esta sesión)" y "63 total acumulados".

ALTER TABLE public.optuna_jobs
ADD COLUMN IF NOT EXISTS n_trials_study_at_start INTEGER NOT NULL DEFAULT 0;

COMMENT ON COLUMN public.optuna_jobs.n_trials_study_at_start IS
    'Número de trials que tenía el estudio cuando arrancó este job. '
    'Permite calcular n_trials_this_session = n_trials_done - n_trials_study_at_start. '
    'Añadido en migración 022 (Prompt D.1).';
