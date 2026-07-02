"use client";

import { useEffect, type ReactNode } from "react";
import { useTranslations } from "next-intl";
import { Brain, ChevronDown, ChevronRight } from "lucide-react";
import { PipelinePiece } from "./PipelinePiece";
import { LupaTooltip } from "@/components/common";
import { HyperparamsEditor } from "./HyperparamsEditor";
import { useModelsList, useModelsPerformance } from "@/lib/api/hooks";
import { useMemo } from "react";

const FAMILIES = [
  "baseline_mean",
  "ridge",
  "lasso",
  "random_forest",
  "xgboost",
  "lstm",
  "gru",
  "random_forest_clf",
  "xgboost_clf",
  "stacking_clf",
];

function isClassifier(name: string): boolean {
  return name.endsWith("_clf");
}

interface Props {
  modelName:   string;
  taskType:    "regression" | "classification";
  nSplits:     number;
  params:      Record<string, unknown>;
  expertMode:  boolean;
  granularity?: "daily" | "weekly" | "monthly";
  horizon?:    number;
  mode:        "predict" | "train";
  onChange: (patch: {
    modelName?: string;
    taskType?: "regression" | "classification";
    nSplits?: number;
    params?: Record<string, unknown>;
    expertMode?: boolean;
    defaultParams?: Record<string, unknown>;
  }) => void;
}

export function ModelPiece({
  modelName,
  taskType,
  nSplits,
  params,
  expertMode,
  granularity = "daily",
  horizon = 1,
  mode,
  onChange,
}: Props) {
  const t = useTranslations("predecir.pieces.model");
  const tFamilies = useTranslations("modelos.families");
  const tLupa = useTranslations("lupa.predecir");

  const list = useModelsList();
  const meta = list.data?.models.find((m) => m.name === modelName);

  // Sharpe OOS for model selector labels — same (granularity, horizon) as the selected slot.
  // Only {1, 5, 21} have deployed models; any other horizon keeps sharpeMap empty (safety net).
  const VALID_PERF_HORIZONS: ReadonlyArray<1 | 5 | 21> = [1, 5, 21];
  const safeHorizon = (VALID_PERF_HORIZONS as ReadonlyArray<number>).includes(horizon)
    ? (horizon as 1 | 5 | 21)
    : undefined;

  const { data: perfData } = useModelsPerformance({ granularity, horizon: safeHorizon });
  const sharpeMap = useMemo(() => {
    const map = new Map<string, string>();
    if (safeHorizon == null || !perfData?.models) return map;
    for (const item of perfData.models) {
      const s = item.oos_metrics?.sharpe_ratio_oos;
      if (s != null) map.set(item.model_name, ` · ${s.toFixed(2)}`);
    }
    return map;
  }, [perfData, safeHorizon]);

  useEffect(() => {
    if (meta?.default_params) {
      onChange({
        params: { ...meta.default_params },
        defaultParams: { ...meta.default_params },
      });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modelName]);

  return (
    <PipelinePiece
      title={t("title")}
      subtitle={t("subtitle")}
      icon={<Brain size={18} />}
      accent="model"
    >
      <Field label={t("family")} explanation={tLupa("family")}>
        <select
          value={modelName}
          onChange={(e) => onChange({ modelName: e.target.value })}
          className="w-full rounded-md bg-[var(--bg-input)] border border-[var(--border)] px-3 py-2 text-sm text-[var(--text-primary)]"
        >
          {FAMILIES.map((n) => (
            <option key={n} value={n} disabled={isClassifier(n)}>
              {tFamilies(n as Parameters<typeof tFamilies>[0])}
              {isClassifier(n) ? " (clasificación — próximamente)" : sharpeMap.get(n) ?? ""}
            </option>
          ))}
        </select>
      </Field>

      {mode !== "predict" && (
        <Field label={t("nSplits")} explanation={tLupa("nSplits")}>
          <input
            type="number"
            min={1}
            max={20}
            value={nSplits}
            onChange={(e) =>
              onChange({
                nSplits: Math.max(
                  1,
                  Math.min(20, Number(e.target.value) || 1)
                ),
              })
            }
            className="w-full rounded-md bg-[var(--bg-input)] border border-[var(--border)] px-3 py-2 text-sm font-mono text-[var(--text-primary)]"
          />
        </Field>
      )}

      {mode !== "predict" && (
        <button
          onClick={() => onChange({ expertMode: !expertMode })}
          className="flex items-center gap-1.5 text-xs text-[var(--accent)] font-display font-semibold uppercase tracking-wider mt-2 self-start"
          aria-expanded={expertMode}
        >
          {expertMode ? (
            <ChevronDown size={14} />
          ) : (
            <ChevronRight size={14} />
          )}
          {t("expertMode")}
        </button>
      )}

      {mode !== "predict" && expertMode && meta && (
        <HyperparamsEditor
          modelName={modelName}
          defaultParams={meta.default_params}
          currentParams={params}
          onChange={(next) => onChange({ params: next })}
          granularity={granularity}
          horizon={horizon}
        />
      )}
    </PipelinePiece>
  );
}

function Field({
  label,
  explanation,
  children,
}: {
  label: string;
  explanation: string;
  children: ReactNode;
}) {
  return (
    <LupaTooltip explanation={explanation}>
      <div>
        <label className="block text-[11px] uppercase tracking-widest text-[var(--text-muted)] mb-1.5 font-display font-semibold">
          {label}
        </label>
        {children}
      </div>
    </LupaTooltip>
  );
}
