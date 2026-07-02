-- =============================================================================
-- Migración 029: reescalado de oos_sharpe para granularidades weekly/monthly
--
-- Contexto
-- --------
-- Los 80 slots desplegados se entrenaron el 2026-06-09/10, antes del fix de
-- anualización (commit 227df99, 2026-06-11). _evaluate_fold usaba el default
-- annualization_factor=252 para todas las granularidades. El factor correcto
-- depende de la granularidad:
--
--   daily   → 252  (ya correcto, sin cambio)
--   weekly  →  52
--   monthly →  12
--
-- Transformación (exacta, no aproximación)
-- ----------------------------------------
-- El error es un escalar multiplicativo uniforme sobre todos los folds del
-- walk-forward, preservado por la media ponderada de _consolidate_fold_metrics.
-- Por tanto:
--
--   oos_sharpe_correcto = oos_sharpe_bd × √(factor_correcto / 252)
--
--   weekly:  × √(52/252)  ≈ 0.4545
--   monthly: × √(12/252)  ≈ 0.2182
--
-- Scope
-- -----
-- Todas las filas weekly/monthly, no solo is_deployed=TRUE:
--   - weekly:  60 filas (30 con oos_sharpe NOT NULL; 30 NULL permanecen NULL)
--   - monthly: 53 filas (20 con oos_sharpe NOT NULL; 33 NULL permanecen NULL)
-- Total efectivo: 50 filas reescaladas.
--
-- Métricas no afectadas: oos_mae, oos_rmse, oos_r2, oos_accuracy, oos_f1,
-- oos_roc_auc, oos_mcc, oos_brier_score* — no son anualziadas.
--
-- Flags de degeneración (is_degenerate, low_signal, is_calibrated): no
-- dependen de oos_sharpe — se derivan de la distribución de predicciones
-- del modelo. No requieren re-cómputo tras esta migración.
--
-- Validación esperada post-migración (baseline_mean)
-- ---------------------------------------------------
--   weekly  h=1  : 1.6199 → 0.736
--   weekly  h=5  : 1.7238 → 0.783
--   weekly  h=21 : 2.1679 → 0.985
--   monthly h=1  : 3.8254 → 0.835
--   monthly h=5  : 4.6531 → 1.015
--
-- ADVERTENCIA: NO idempotente — doble ejecución re-escala dos veces.
-- El DO-block que sigue actúa como self-guard. Ejecutar únicamente a través
-- del framework de migraciones (run-once); nunca repetir a mano.
-- =============================================================================

DO $$
BEGIN
    -- Centinela: baseline_mean weekly h=1 tiene oos_sharpe ≈ 1.62 (inflado)
    -- o ≈ 0.74 (correcto). El umbral 1.2 es seguro: imposible de alcanzar
    -- con el factor correcto (√(52/252) × cualquier run ≤ 1.2 implica que
    -- el run pre-migración era ≥ 2.64, lo que nunca ocurre para baseline_mean).
    IF EXISTS (
        SELECT 1 FROM model_runs
        WHERE granularity = 'weekly'
          AND model_name  = 'baseline_mean'
          AND horizon     = 1
          AND oos_sharpe  > 1.2
    ) THEN
        UPDATE model_runs
        SET oos_sharpe = oos_sharpe * sqrt(52.0 / 252.0)
        WHERE granularity = 'weekly';

        UPDATE model_runs
        SET oos_sharpe = oos_sharpe * sqrt(12.0 / 252.0)
        WHERE granularity = 'monthly';

        RAISE NOTICE 'Migración 029 aplicada: oos_sharpe reescalado para weekly y monthly.';
    ELSE
        RAISE NOTICE 'Migración 029: centinela no activo (ya aplicada o sin datos). Sin cambios.';
    END IF;
END $$;

-- =============================================================================
-- ROLLBACK (inverso exacto — solo si la migración fue aplicada y el centinela
-- detecta la situación correcta, i.e. baseline_mean weekly h=1 < 1.2)
-- =============================================================================
-- DO $$
-- BEGIN
--     IF EXISTS (
--         SELECT 1 FROM model_runs
--         WHERE granularity = 'weekly'
--           AND model_name  = 'baseline_mean'
--           AND horizon     = 1
--           AND oos_sharpe  < 1.2
--           AND oos_sharpe  IS NOT NULL
--     ) THEN
--         UPDATE model_runs
--         SET oos_sharpe = oos_sharpe * sqrt(252.0 / 52.0)
--         WHERE granularity = 'weekly';
--
--         UPDATE model_runs
--         SET oos_sharpe = oos_sharpe * sqrt(252.0 / 12.0)
--         WHERE granularity = 'monthly';
--
--         RAISE NOTICE 'Rollback 029 aplicado.';
--     ELSE
--         RAISE NOTICE 'Rollback 029: condición no activa. Sin cambios.';
--     END IF;
-- END $$;
