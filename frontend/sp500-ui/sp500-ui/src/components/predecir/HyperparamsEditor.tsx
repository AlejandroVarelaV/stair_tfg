"use client";

import { useState } from "react";
import { useTranslations } from "next-intl";
import { useStudyBestParams } from "@/lib/api/hooks/useOptimization";

const OPTUNA_MODELS = new Set(["xgboost", "xgboost_clf", "random_forest", "random_forest_clf"]);

interface Props {
  modelName:    string;
  defaultParams: Record<string, unknown>;
  currentParams: Record<string, unknown>;
  onChange:     (next: Record<string, unknown>) => void;
  // Optional context for Optuna lookup
  granularity?: string;
  horizon?:     number;
}

export function HyperparamsEditor({
  modelName,
  defaultParams,
  currentParams,
  onChange,
  granularity = "daily",
  horizon = 1,
}: Props) {
  const t = useTranslations("predecir.pieces.model");
  const tDefs = useTranslations("hyperparamDefs");

  const taskType = modelName.endsWith("_clf") ? "classification" : "regression";
  const isOptunaSupportedModel = OPTUNA_MODELS.has(modelName);

  const [optunaActive, setOptunaActive] = useState(false);

  const bestParamsQ = useStudyBestParams({
    modelName,
    granularity,
    horizon,
    taskType,
    enabled: isOptunaSupportedModel,
  });

  const hasOptuna = !bestParamsQ.isLoading && bestParamsQ.data != null;
  const optunaParams = bestParamsQ.data?.params ?? {};
  const optunaSharpe = bestParamsQ.data?.best_value;
  const optunaTrials = bestParamsQ.data?.n_trials;

  function handleField(key: string, value: unknown) {
    onChange({ ...currentParams, [key]: value });
  }

  function reset() {
    onChange({ ...defaultParams });
  }

  function handleOptunaToggle(checked: boolean) {
    setOptunaActive(checked);
    if (checked && hasOptuna) {
      // Merge Optuna best_params into currentParams (keep only keys that exist in defaultParams)
      const merged: Record<string, unknown> = { ...currentParams };
      for (const k of Object.keys(defaultParams)) {
        if (k in optunaParams) merged[k] = optunaParams[k];
      }
      onChange(merged);
    }
  }

  return (
    <div className="border-t border-[var(--border)] pt-3 mt-1 space-y-2">
      <div className="flex justify-between items-baseline">
        <p className="text-[11px] uppercase tracking-widest text-[var(--text-muted)] font-display font-semibold">
          {t("hyperparams")}
        </p>
        <button
          onClick={reset}
          className="text-xs text-[var(--accent)] hover:underline"
        >
          {t("resetDefaults")}
        </button>
      </div>

      {/* Optuna toggle — only for tree models */}
      {isOptunaSupportedModel && (
        <div
          className="rounded-md border p-2 space-y-1"
          style={{ borderColor: "var(--border)", background: "var(--bg-card)" }}
        >
          <label className="flex items-center gap-2 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={optunaActive && hasOptuna}
              disabled={!hasOptuna}
              onChange={(e) => handleOptunaToggle(e.target.checked)}
              className="accent-[var(--accent)]"
            />
            <span className="text-xs font-semibold" style={{ color: "var(--text-primary)" }}>
              Cargar hiperparámetros optimizados por Optuna
            </span>
          </label>

          {bestParamsQ.isLoading && (
            <p className="text-[10px]" style={{ color: "var(--text-muted)" }}>
              Buscando estudio…
            </p>
          )}
          {hasOptuna && (
            <p className="text-[10px]" style={{ color: "#10b981" }}>
              Sharpe estudio: {optunaSharpe?.toFixed(4)} · {optunaTrials} trials
            </p>
          )}
          {!hasOptuna && !bestParamsQ.isLoading && (
            <p className="text-[10px]" style={{ color: "var(--text-muted)" }}>
              Sin estudio Optuna para este modelo. Lánzalo desde{" "}
              <code className="font-mono text-[9px]">/modelos/{modelName}</code>.
            </p>
          )}
        </div>
      )}

      {/* Param inputs */}
      <div className="space-y-2 max-h-64 overflow-y-auto pr-1">
        {Object.entries(defaultParams).map(([key, defaultValue]) => {
          const v = currentParams[key] ?? defaultValue;
          const type = typeof defaultValue;
          const optunaVal = optunaParams[key];
          const showOptunaHint = optunaActive && hasOptuna && key in optunaParams;

          let label: string = key;
          let desc: string | null = null;
          try { label = tDefs(`${modelName}.${key}.label`); } catch { /* raw key */ }
          try { desc  = tDefs(`${modelName}.${key}.desc`);  } catch { /* no desc */ }

          return (
            <div key={key} className="space-y-0.5 text-xs">
              <div className="flex items-center gap-2">
                <label
                  className="font-mono text-[var(--text-muted)] flex-1 truncate"
                  title={key}
                >
                  {label}
                  {showOptunaHint && (
                    <span className="ml-1.5 text-[9px]" style={{ color: "#10b981" }}>
                      (Optuna: {typeof optunaVal === "number" && !Number.isInteger(optunaVal)
                        ? Number(optunaVal).toPrecision(3)
                        : String(optunaVal)})
                    </span>
                  )}
                </label>
                {type === "boolean" ? (
                  <input
                    type="checkbox"
                    checked={!!v}
                    onChange={(e) => handleField(key, e.target.checked)}
                    className="accent-[var(--accent)]"
                  />
                ) : type === "number" ? (
                  <input
                    type="number"
                    step="any"
                    value={typeof v === "number" ? v : ""}
                    onChange={(e) => {
                      const n = e.target.value === "" ? null : Number(e.target.value);
                      handleField(key, n);
                    }}
                    className="w-28 rounded bg-[var(--bg-input)] border border-[var(--border)] px-2 py-1 font-mono text-[var(--text-primary)]"
                  />
                ) : (
                  <input
                    type="text"
                    value={v == null ? "" : String(v)}
                    onChange={(e) => handleField(key, e.target.value)}
                    className="w-28 rounded bg-[var(--bg-input)] border border-[var(--border)] px-2 py-1 font-mono text-[var(--text-primary)]"
                  />
                )}
              </div>
              {desc && (
                <p className="text-[10px] text-[var(--text-muted)] italic leading-tight mt-0.5">
                  {desc}
                </p>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

HyperparamsEditor.displayName = "HyperparamsEditor";
