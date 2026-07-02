-- ─────────────────────────────────────────────────────────────────────────────
-- 009_shap.sql — SHAP feature importance per walk-forward fold.
-- ─────────────────────────────────────────────────────────────────────────────

BEGIN;

CREATE TABLE IF NOT EXISTS model_shap_importance (
    id              BIGSERIAL       PRIMARY KEY,

    -- FK to model_runs (nullable: best-effort, run may not be recorded)
    model_run_id    BIGINT          REFERENCES model_runs(id) ON DELETE SET NULL,

    ticker          VARCHAR(20)     NOT NULL,
    model_name      VARCHAR(64)     NOT NULL,
    task_type       VARCHAR(32)     NOT NULL,

    -- Walk-forward fold index (1-based)
    fold_index      SMALLINT        NOT NULL,

    -- Feature name and its mean absolute SHAP value in this fold
    feature_name    VARCHAR(128)    NOT NULL,
    mean_abs_shap   NUMERIC(18, 10) NOT NULL,

    -- Rank within the fold (1 = most important)
    rank_in_fold    SMALLINT        NOT NULL,

    created_at      TIMESTAMPTZ     NOT NULL DEFAULT NOW(),

    CONSTRAINT shap_rank_positive CHECK (rank_in_fold >= 1),
    CONSTRAINT shap_mean_nonneg   CHECK (mean_abs_shap >= 0)
);

CREATE INDEX IF NOT EXISTS idx_shap_ticker_model
    ON model_shap_importance (ticker, model_name);

CREATE INDEX IF NOT EXISTS idx_shap_model_run
    ON model_shap_importance (model_run_id);

COMMIT;
