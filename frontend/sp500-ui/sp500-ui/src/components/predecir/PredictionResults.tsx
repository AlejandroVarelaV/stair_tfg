"use client";

import { useState } from "react";
import { useTranslations } from "next-intl";
import { Button } from "@/components/common";
import { Save } from "lucide-react";
import { ForwardChart } from "./ForwardChart";
import { SaveModelDialog } from "./SaveModelDialog";
import { MetricTile } from "./MetricTile";
import { useForwardPrediction } from "@/lib/api/hooks";
import type { PipelineState } from "@/app/[locale]/(app)/predecir/page";
import type { RetrainStatusResponse } from "@/lib/api/types";

interface Props {
  state: PipelineState;
  status: RetrainStatusResponse;
}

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
  const tLupaMetrics = useTranslations("lupa.modelos.metrics");

  const [showSaveDialog, setShowSaveDialog] = useState(false);

  const result = status.result ?? {};
  const dirAcc =
    typeof result.directional_acc === "number" ? result.directional_acc : null;
  const oosMetrics = ((result.oos_metrics ?? {}) as Record<string, number>);

  // Un solo paso: el modelo predice UN punto a su horizonte (ver PredictResults).
  const forward = useForwardPrediction({
    ticker: state.ticker,
    model_name: state.modelName,
    granularity: state.granularity,
    horizon: state.horizon,
    n_steps: 1,
  });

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
        <MetricTile
          label={t("dirAcc")}
          value={
            dirAcc != null ? `${(dirAcc * 100).toFixed(1)}%` : "—"
          }
          color={
            dirAcc != null && dirAcc > 0.5
              ? "var(--success, #22c55e)"
              : "var(--text-primary)"
          }
          explanation={
            state.horizon === 21
              ? `${tLupa("dirAcc")} ${tLupaMetrics("longHorizonWarning")}`
              : tLupa("dirAcc")
          }
        />
        <MetricTile
          label="MAE"
          value={oosMetrics.mae?.toFixed(5) ?? "—"}
          explanation={tLupa("mae")}
        />
        <MetricTile
          label="RMSE"
          value={oosMetrics.rmse?.toFixed(5) ?? "—"}
          explanation={tLupa("rmse")}
        />
        <MetricTile
          label="R²"
          value={oosMetrics.r2?.toFixed(4) ?? "—"}
          explanation={tLupa("r2")}
        />
      </div>

      <ForwardChart
        forwardData={forward.data ?? null}
        isLoading={forward.isLoading}
        isError={forward.isError}
        rmse={typeof oosMetrics.rmse === "number" ? oosMetrics.rmse : null}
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
