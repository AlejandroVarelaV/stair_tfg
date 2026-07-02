"use client";

import { useState, useEffect } from "react";
import { useTranslations } from "next-intl";
import { Card, Button, LupaTooltip } from "@/components/common";
import { Save, AlertTriangle } from "lucide-react";
import { ForwardChart } from "./ForwardChart";
import { SaveModelDialog } from "./SaveModelDialog";
import { useForwardPrediction } from "@/lib/api/hooks";
import type { PipelineState } from "@/app/[locale]/(app)/predecir/page";
import type { RetrainStatusResponse } from "@/lib/api/types";
import type { ReactNode } from "react";

interface Props {
  state: PipelineState;
  status: RetrainStatusResponse;
}

const FORWARD_PRESETS = [1, 5, 21, 63, 100] as const;
const FORWARD_WARN_THRESHOLD = 63;

function getHorizonLabel(
  horizon: number,
  t: ReturnType<typeof useTranslations<"predecir.results">>,
): string {
  if (horizon === 1) return t("horizonLabels.h1");
  if (horizon === 5) return t("horizonLabels.h5");
  if (horizon === 21) return t("horizonLabels.h21");
  return t("horizonLabels.other", { n: horizon });
}

export function PredictionResults({ state, status }: Props) {
  const t = useTranslations("predecir.results");
  const tLupa = useTranslations("lupa.predecir.results");

  const maxForwardSteps = state.horizon >= 21 ? 1 : 63;

  const [forwardSteps, setForwardSteps] = useState<number>(() =>
    state.horizon >= 21 ? 1 : 21,
  );
  const [showSaveDialog, setShowSaveDialog] = useState(false);

  useEffect(() => {
    setForwardSteps((prev) => (prev > maxForwardSteps ? 1 : prev));
  }, [maxForwardSteps]);

  const result = status.result ?? {};
  const dirAcc =
    typeof result.directional_acc === "number" ? result.directional_acc : null;
  const oosMetrics = ((result.oos_metrics ?? {}) as Record<string, number>);

  const forward = useForwardPrediction({
    ticker: state.ticker,
    model_name: state.modelName,
    granularity: state.granularity,
    horizon: state.horizon,
    n_steps: forwardSteps,
  });

  const isLowReliability = forwardSteps >= FORWARD_WARN_THRESHOLD;

  return (
    <section className="space-y-6">
      <header className="flex flex-wrap items-baseline justify-between gap-3">
        <h2 className="font-display text-2xl font-bold text-[var(--text-primary)]">
          {t("title")}
          <span className="ml-2 text-base font-normal text-[var(--text-muted)]">
            · h={state.horizon} · {getHorizonLabel(state.horizon, t)}
          </span>
        </h2>
        <Button
          variant="outline"
          size="md"
          leftIcon={<Save size={16} />}
          onClick={() => setShowSaveDialog(true)}
        >
          {t("saveForSimulation")}
        </Button>
      </header>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <Metric
          label={t("dirAcc")}
          value={
            dirAcc != null ? `${(dirAcc * 100).toFixed(1)}%` : "—"
          }
          color={
            dirAcc != null && dirAcc > 0.5
              ? "var(--success, #22c55e)"
              : "var(--text-primary)"
          }
          explanation={tLupa("dirAcc")}
        />
        <Metric
          label="MAE"
          value={oosMetrics.mae?.toFixed(5) ?? "—"}
          explanation={tLupa("mae")}
        />
        <Metric
          label="RMSE"
          value={oosMetrics.rmse?.toFixed(5) ?? "—"}
          explanation={tLupa("rmse")}
        />
        <Metric
          label="R²"
          value={oosMetrics.r2?.toFixed(4) ?? "—"}
          explanation={tLupa("r2")}
        />
      </div>

      <Card padding="md" className="space-y-3">
        <div className="flex flex-wrap items-baseline justify-between gap-3">
          <p className="text-xs uppercase tracking-widest text-[var(--text-muted)] font-display font-semibold">
            {t("forwardLabel", { n: forwardSteps })}
          </p>
          <div className="flex flex-wrap gap-1.5">
            {FORWARD_PRESETS.filter((p) => p <= maxForwardSteps).map((p) => (
              <button
                key={p}
                onClick={() => setForwardSteps(p)}
                className={`px-2.5 py-1 rounded text-xs font-display font-semibold transition-colors ${
                  forwardSteps === p
                    ? "bg-[var(--accent)] text-[#080c10]"
                    : "border border-[var(--border)] text-[var(--text-primary)]/75 hover:border-[var(--accent)]"
                }`}
              >
                {p}d
              </button>
            ))}
          </div>
        </div>
        <input
          type="range"
          min={1}
          max={maxForwardSteps}
          step={1}
          value={forwardSteps}
          onChange={(e) => setForwardSteps(Number(e.target.value))}
          className="w-full"
          aria-label={t("forwardSliderAria")}
        />
        {maxForwardSteps === 1 && (
          <div
            className="flex items-start gap-2 p-2.5 rounded-md text-sm"
            style={{
              background: "rgba(245,158,11,0.12)",
              borderLeft: "3px solid #f59e0b",
            }}
            role="note"
          >
            <AlertTriangle
              size={16}
              className="shrink-0 mt-0.5"
              style={{ color: "#f59e0b" }}
            />
            <span className="text-[var(--text-primary)]">
              {t("forwardLimitedNote")}
            </span>
          </div>
        )}
        {isLowReliability && (
          <LupaTooltip explanation={tLupa("lowReliability")} refKey="marcellino">
            <div
              className="flex items-start gap-2 p-2.5 rounded-md text-sm"
              style={{
                background: "rgba(245,158,11,0.12)",
                borderLeft: "3px solid #f59e0b",
              }}
              role="status"
            >
              <AlertTriangle
                size={16}
                className="shrink-0 mt-0.5"
                style={{ color: "#f59e0b" }}
              />
              <span className="text-[var(--text-primary)]">
                {t("lowReliabilityWarning")}
              </span>
            </div>
          </LupaTooltip>
        )}
      </Card>

      <ForwardChart
        forwardData={forward.data ?? null}
        isLoading={forward.isLoading}
        isError={forward.isError}
      />

      {showSaveDialog && (
        <SaveModelDialog
          state={state}
          status={status}
          onClose={() => setShowSaveDialog(false)}
        />
      )}
    </section>
  );
}

function Metric({
  label,
  value,
  color,
  explanation,
}: {
  label: string;
  value: string;
  color?: string;
  explanation: string;
}) {
  return (
    <LupaTooltip explanation={explanation}>
      <Card padding="md">
        <p className="text-[11px] uppercase tracking-widest text-[var(--text-muted)] mb-1 font-display font-semibold">
          {label}
        </p>
        <p
          className="font-mono text-2xl font-semibold"
          style={{ color: color ?? "var(--text-primary)" }}
        >
          {value}
        </p>
      </Card>
    </LupaTooltip>
  );
}
