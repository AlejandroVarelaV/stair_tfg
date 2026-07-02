-- migration 019_create_optuna_schema.sql
-- Crea el schema dedicado para la persistencia de estudios Optuna.
--
-- Las tablas internas de Optuna (studies, trials, trial_params, etc.) son
-- autogeneradas por optuna.storages.RDBStorage la primera vez que se conecta.
-- Esta migración solo crea el schema y garantiza los permisos correctos.
--
-- Estrategia de persistencia: Opción A (schema separado en market_data).
-- Un DROP SCHEMA optuna_studies CASCADE limpia todos los estudios sin afectar
-- los datos de mercado del schema public.

CREATE SCHEMA IF NOT EXISTS optuna_studies;

COMMENT ON SCHEMA optuna_studies IS
    'Persistencia de estudios Optuna (Sharpe optimization). '
    'Tablas internas auto-creadas por optuna.storages.RDBStorage. '
    'Creado en migración 019 (Prompt D).';
