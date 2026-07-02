"use client";

import { useState, useEffect } from "react";
import { useTranslations, useLocale } from "next-intl";
import { AlertCircle } from "lucide-react";
import { BacktestSetupForm } from "./BacktestSetupForm";
import { BacktestEquityChart } from "./BacktestEquityChart";
import { BacktestDrawdownChart } from "./BacktestDrawdownChart";
import { BacktestMetricsCard } from "./BacktestMetricsCard";
import { BacktestTaxCard } from "./BacktestTaxCard";
import { BacktestAIAnalysis } from "./BacktestAIAnalysis";
import { EmptyState } from "@/components/common/EmptyState";
import { useBacktestRun } from "@/lib/api/hooks";
import { STRATEGIES } from "@/lib/constants/backtest";
import type { BacktestRequest, BacktestResponse } from "@/lib/api/types";
import { CostsBreakdownBadge } from "@/components/BrokerCostSelector";

// ─── sessionStorage helpers (safe in SSR / private-mode) ─────────────────────

const RESULT_KEY = "backtest_last_result";

function safeGet<T>(key: string): T | null {
  try { return JSON.parse(sessionStorage.getItem(key) ?? "null") as T; }
  catch { return null; }
}
function safeSet(key: string, value: unknown): void {
  try { sessionStorage.setItem(key, JSON.stringify(value)); }
  catch { /* quota exceeded or SSR — ignore */ }
}

// ─────────────────────────────────────────────────────────────────────────────

interface RunResult {
  primary: BacktestResponse;
  strategyLabel: string;
  strategyName: string;
  modelName?: string | null;
  horizon?: number | null;
  /** Separate benchmark run (optional — not performed in the current UI). */
  benchmark?: BacktestResponse;
}

export function BacktestPanel() {
  const t = useTranslations("simulacion");
  const locale = useLocale();
  const { run, isLoading, error } = useBacktestRun();
  // Restore last result from sessionStorage so it survives locale/theme changes.
  const [result, setResult] = useState<RunResult | null>(
    () => safeGet<RunResult>(RESULT_KEY),
  );

  // Persist result every time it changes.
  useEffect(() => {
    safeSet(RESULT_KEY, result);
  }, [result]);

  async function handleSubmit(params: BacktestRequest) {
    const strategyLabel =
      STRATEGIES.find((s) => s.value === params.strategy_name)?.label ??
      params.strategy_name;

    // Si la estrategia ya es buy_and_hold, solo una llamada;
    // en otro caso lanzamos en paralelo para tener benchmark real.
    let primary: BacktestResponse;

    if (params.strategy_name === "buy_and_hold") {
      primary = await run(params);
    } else {
      [primary] = await Promise.all([
        run(params),
        // El benchmark se calcula desde benchmark_value en la curve principal
        // El backend ya incluye benchmark_value en cada punto, no necesitamos
        // una segunda llamada separada.
        Promise.resolve(null),
      ]);
    }

    setResult({
      primary,
      strategyLabel,
      strategyName: params.strategy_name,
      modelName:    params.model_name ?? null,
      horizon:      params.horizon    ?? null,
    });
  }

  const hasResult = result !== null;

  return (
    <div className="flex flex-col lg:flex-row gap-6 lg:gap-8 items-start">
      {/* Columna izquierda: formulario */}
      <div className="w-full lg:w-[380px] shrink-0">
        <BacktestSetupForm onSubmit={handleSubmit} isLoading={isLoading} />
      </div>

      {/* Columna derecha: resultados */}
      <div className="flex-1 min-w-0 space-y-5">
        {/* Error de red */}
        {error && (
          <div className="flex items-start gap-3 px-4 py-3 rounded-md bg-red-500/10 border border-red-500/30 text-red-400">
            <AlertCircle size={16} className="mt-0.5 shrink-0" />
            <p className="text-sm font-ui">{t("error")}: {error}</p>
          </div>
        )}

        {/* Estado vacío */}
        {!hasResult && !isLoading && !error && (
          <EmptyState
            title={t("emptyTitle")}
            description={t("emptyDescription")}
            imageSrc="/illustrations/icarus-builder.png"
          />
        )}

        {/* Skeleton de carga */}
        {isLoading && (
          <div className="space-y-4 animate-pulse">
            <div className="h-[320px] rounded-md bg-[var(--bg-card)] border border-[var(--border)]" />
            <div className="h-[180px] rounded-md bg-[var(--bg-card)] border border-[var(--border)]" />
            <div className="h-32 rounded-md bg-[var(--bg-card)] border border-[var(--border)]" />
            <div className="h-24 rounded-md bg-[var(--bg-card)] border border-[var(--border)]" />
          </div>
        )}

        {/* Resultados */}
        {hasResult && !isLoading && result && (
          <>
            <BacktestEquityChart
              curve={result.primary.equity_curve}
              strategyLabel={result.strategyLabel}
              contributionEvents={result.primary.contribution_events ?? undefined}
            />
            <BacktestDrawdownChart curve={result.primary.equity_curve} />
            <BacktestMetricsCard
              metrics={result.primary.metrics}
              totalContributedEur={result.primary.total_contributed_eur}
              totalWithdrawnEur={result.primary.total_withdrawn_eur}
              taxFromWithdrawals={result.primary.tax_impact_from_withdrawals_eur}
              twr={result.primary.twr ?? null}
              mwr={result.primary.mwr ?? null}
              benchmarkTwr={result.benchmark?.twr ?? null}
              benchmarkMwr={result.benchmark?.mwr ?? null}
              hasBenchmarkContributions={(result.primary.contribution_events?.length ?? 0) > 0}
            />
            <BacktestTaxCard data={result.primary} />
            {result.primary.costs_breakdown && (
              <CostsBreakdownBadge
                commissionEur={result.primary.costs_breakdown.commission_total_eur}
                slippageEur={result.primary.costs_breakdown.slippage_total_eur}
                totalEur={result.primary.costs_breakdown.total_eur}
                asPct={result.primary.costs_breakdown.as_pct_of_capital}
              />
            )}
            <BacktestAIAnalysis
              result={result.primary}
              strategyName={result.strategyName}
              modelName={result.modelName}
              horizon={result.horizon}
              locale={locale}
            />
          </>
        )}
      </div>
    </div>
  );
}

BacktestPanel.displayName = "BacktestPanel";
