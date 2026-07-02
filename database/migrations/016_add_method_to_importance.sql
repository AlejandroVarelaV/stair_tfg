-- Migración 016: añadir columna method a model_shap_importance
-- Fecha: 2026-05
-- Motivo: la tabla aloja ahora SHAP, permutation_importance y otros métodos
--         de explicabilidad. El campo method indica cómo se computó cada fila.
-- Compatibilidad: registros existentes reciben default 'shap' (eran todos SHAP).

ALTER TABLE model_shap_importance
  ADD COLUMN IF NOT EXISTS method VARCHAR(40) NOT NULL DEFAULT 'shap';

CREATE INDEX IF NOT EXISTS idx_msi_method
  ON model_shap_importance (model_name, method);
