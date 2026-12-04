-- ─────────────────────────────────────────────────────────────────────────────
-- 036_dsr_inputs.sql
-- Persiste los 6 inputs agregados que definen el Deflated Sharpe Ratio
-- (deflated_sharpe_ratio / dsr_from_annualized, ver metrics_sharpe.py) de
-- cada model_run que tiene optuna_dsr no NULL. Objetivo: auditabilidad y
-- recomputación — poder reproducir model_runs.optuna_dsr a partir de los
-- inputs guardados aquí, sin depender de los retornos crudos por-trial
-- (no se persisten, solo los 6 agregados).
--
-- Los 6 inputs son exactamente los parámetros de dsr_from_annualized()
-- (horizon y periods_per_year no se guardan aparte: se derivan de
-- model_runs.granularity + model_runs.horizon):
--   sr_obs_annualized, sr_std_across_trials_annualized, skewness,
--   kurtosis, t_obs, n_trials.
--
-- Dos pipelines calculan DSR y ambos escriben aquí:
--   - hpo.py (optimize_hyperparams, dentro de training.py)            → source='hpo'
--   - run_optuna_study.py (job 'optimize') heredado por retrain caso B
--     (_handle_retrain_from_optimize en run_job_worker.py)            → source='optimize_job'
-- Caso B trae los inputs de la OPTIMIZACIÓN, no del fit final — de ahí
-- source_optimize_job_id para trazar el job de origen.
--
-- Caso A (retrain manual, sin DSR) y cualquier model_run sin DSR no
-- generan fila aquí (no hay DSR que auditar).
-- ─────────────────────────────────────────────────────────────────────────────
BEGIN;

CREATE TABLE public.dsr_inputs (
    id                                BIGSERIAL PRIMARY KEY,
    model_run_id                      BIGINT NOT NULL
                                       REFERENCES public.model_runs(id) ON DELETE CASCADE,
    sr_obs_annualized                 DOUBLE PRECISION NOT NULL,
    sr_std_across_trials_annualized   DOUBLE PRECISION NOT NULL,
    skewness                          DOUBLE PRECISION NOT NULL,
    kurtosis                          DOUBLE PRECISION NOT NULL,
    t_obs                             INTEGER NOT NULL,
    n_trials                          INTEGER NOT NULL,
    source                            VARCHAR(20) NOT NULL
                                       CHECK (source IN ('hpo', 'optimize_job')),
    source_optimize_job_id             BIGINT
                                       REFERENCES public.jobs(id) ON DELETE SET NULL,
    created_at                        TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT dsr_inputs_model_run_id_uk UNIQUE (model_run_id)
);

COMMENT ON TABLE public.dsr_inputs IS
    'Inputs agregados (6) que definen el DSR de un model_run, para '
    'auditabilidad y recomputación vía dsr_from_annualized(). '
    'Una fila por model_run (UNIQUE), solo si optuna_dsr no es NULL. '
    'source=''hpo'' (hpo.py) | ''optimize_job'' (caso B, retrain heredado).';

COMMENT ON COLUMN public.dsr_inputs.source IS
    '''hpo'': inputs calculados dentro del propio entrenamiento (hpo.py). '
    '''optimize_job'': inputs heredados de un job ''optimize'' previo '
    '(retrain caso B) — ver source_optimize_job_id.';

COMMENT ON COLUMN public.dsr_inputs.source_optimize_job_id IS
    'FK al job ''optimize'' (jobs) del que se heredaron estos inputs. '
    'Solo poblado cuando source=''optimize_job''; NULL para source=''hpo''.';

CREATE INDEX idx_dsr_inputs_source_optimize_job_id
    ON public.dsr_inputs(source_optimize_job_id)
    WHERE source_optimize_job_id IS NOT NULL;

COMMIT;

-- =============================================================================
-- ROLLBACK
-- =============================================================================
-- BEGIN;
-- DROP TABLE IF EXISTS public.dsr_inputs;
-- COMMIT;
