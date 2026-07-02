-- ─────────────────────────────────────────────────────────────────────────────
-- 011_stacking.sql — Métricas de diversidad del stacking ensemble.
--
-- Almacena tres métricas específicas del modelo stacking_clf en model_runs:
--
--   oof_rf_xgb_correlation : Correlación de Pearson entre las predicciones OOF
--     del RF y del XGBoost. < 0.5 indica buena diversidad; > 0.8 indica que
--     los modelos base son redundantes.
--
--   meta_coef_rf  : Coeficiente de oof_rf en el meta-modelo LogisticRegression.
--   meta_coef_xgb : Coeficiente de oof_xgb en el meta-modelo.
--     Un coeficiente negativo para xgb es un hallazgo interesante: el
--     meta-modelo penaliza al XGBoost cuando RF y XGB divergen.
--
-- NULL para todos los modelos distintos de stacking_clf.
-- ─────────────────────────────────────────────────────────────────────────────

BEGIN;

ALTER TABLE model_runs
    ADD COLUMN IF NOT EXISTS oof_rf_xgb_correlation NUMERIC(8, 4),
    ADD COLUMN IF NOT EXISTS meta_coef_rf            NUMERIC(12, 8),
    ADD COLUMN IF NOT EXISTS meta_coef_xgb           NUMERIC(12, 8);

COMMENT ON COLUMN model_runs.oof_rf_xgb_correlation IS
    'Correlación de Pearson entre predicciones OOF de RF y XGBoost. '
    'Rango [-1, 1]. Solo para stacking_clf.';

COMMENT ON COLUMN model_runs.meta_coef_rf IS
    'Coeficiente de oof_rf en el meta-modelo LogisticRegression del stacking. '
    'Solo para stacking_clf.';

COMMENT ON COLUMN model_runs.meta_coef_xgb IS
    'Coeficiente de oof_xgb en el meta-modelo LogisticRegression del stacking. '
    'Negativo = el meta-modelo penaliza XGB cuando diverge de RF. '
    'Solo para stacking_clf.';

COMMIT;
