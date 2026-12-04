"use client";

import { useTranslations } from "next-intl";
import { Card } from "@/components/common";
import { AlertTriangle, Clock } from "lucide-react";
import { ForwardChart } from "./ForwardChart";
import { ModelHorizonSelector } from "./ModelHorizonSelector";
import { MetricTile } from "./MetricTile";
import { useForwardPrediction } from "@/lib/api/hooks";
import type { PipelineState } from "@/app/[locale]/(app)/predecir/page";
import type { ModelPerformanceItem } from "@/lib/api/types";

interface Props {
  state: PipelineState;
  perfItem: ModelPerformanceItem | undefined;
  onHorizonChange: (horizon: 1 | 5 | 21) => void;
}

export function PredictResults({ state, perfItem, onHorizonChange }: Props) {
  const t = useTranslations("predecir.predict");
  const tLupa = useTranslations("lupa.predecir.results");
  const tLupaMetrics = useTranslations("lupa.modelos.metrics");

  // Siempre un solo paso: cada modelo predice UN punto a su propio horizonte.
  // Iterar un modelo h=1 con features congeladas daría una recta, no una
  // predicción; para otro plazo se cambia de modelo con el selector.
  const forward = useForwardPrediction({
    ticker: state.ticker,
    model_name: state.modelName,
    granularity: state.granularity,
    horizon: state.horizon,
    n_steps: 1,
  });

  const dirAcc =
    typeof perfItem?.directional_acc === "number"
      ? perfItem.directional_acc
      : null;
  const oos = perfItem?.oos_metrics;
  const rmse = typeof oos?.rmse === "number" ? oos.rmse : null;
  // null/ausente → "—": un Sharpe 0 sería un dato, no la falta de él.
  const sharpe =
    typeof oos?.sharpe_ratio_oos === "number" ? oos.sharpe_ratio_oos : null;

  // is_degenerate prevalece: un modelo degenerado no necesita además el aviso
  // de señal débil (mismo criterio que ModelSelector).
  const flagWarning = perfItem?.is_degenerate
    ? t("degenerateWarning")
    : perfItem?.low_signal
      ? t("lowSignalWarning")
      : null;

  return (
    <section className="space-y-6">
      <header className="flex flex-wrap items-baseline justify-between gap-3">
        <h2 className="font-display text-2xl font-bold text-[var(--text-primary)]">
          {t("title")}
          <span className="ml-2 text-base font-normal text-[var(--text-muted)]">
            · h={state.horizon}
          </span>
        </h2>
        {perfItem && (
          <span className="flex items-center gap-1.5 text-xs text-[var(--text-muted)]">
            <Clock size={12} aria-hidden="true" />
            {t("trainedAt", {
              date: new Date(perfItem.trained_at).toLocaleDateString(),
            })}
          </span>
        )}
      </header>

      {flagWarning && (
        <div
          className="flex items-start gap-2 p-3 rounded-md text-sm"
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
            aria-hidden="true"
          />
          <span className="text-[var(--text-primary)]">{flagWarning}</span>
        </div>
      )}

      {/* Sharpe OOS es la métrica titular: primera y a ancho completo en móvil
          (1 + 2×2), una sola fila de cinco desde lg. */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-4">
        <MetricTile
          className="col-span-2 lg:col-span-1"
          label={t("sharpeOos")}
          value={sharpe != null ? sharpe.toFixed(2) : "—"}
          explanation={tLupa("sharpe")}
        />
        <MetricTile
          label={t("dirAcc")}
          value={dirAcc != null ? `${(dirAcc * 100).toFixed(1)}%` : "—"}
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
          value={typeof oos?.mae === "number" ? oos.mae.toFixed(5) : "—"}
          explanation={tLupa("mae")}
        />
        <MetricTile
          label="RMSE"
          value={rmse != null ? rmse.toFixed(5) : "—"}
          explanation={tLupa("rmse")}
        />
        <MetricTile
          label="R²"
          value={typeof oos?.r2 === "number" ? oos.r2.toFixed(4) : "—"}
          explanation={tLupa("r2")}
        />
      </div>

      <Card padding="md" className="max-w-sm">
        <ModelHorizonSelector
          granularity={state.granularity}
          horizon={state.horizon}
          onChange={onHorizonChange}
        />
      </Card>

      <ForwardChart
        forwardData={forward.data ?? null}
        isLoading={forward.isLoading}
        isError={forward.isError}
        rmse={rmse}
      />
    </section>
  );
}

PredictResults.displayName = "PredictResults";
