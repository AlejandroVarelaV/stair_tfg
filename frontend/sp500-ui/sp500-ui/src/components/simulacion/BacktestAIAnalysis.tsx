"use client";

import { useState } from "react";
import { useTranslations } from "next-intl";
import { Sparkles, RefreshCw, AlertCircle, Bot } from "lucide-react";
import { analyzeBacktest } from "@/lib/api/hooks";
import type { BacktestResponse } from "@/lib/api/types";

interface Props {
  result: BacktestResponse;
  strategyName: string;
  modelName?: string | null;
  horizon?: number | null;
  locale?: string;
}

export function BacktestAIAnalysis({
  result,
  strategyName,
  modelName,
  horizon,
  locale = "es",
}: Props) {
  const t = useTranslations("simulacion.aiAnalysis");
  const [isLoading, setIsLoading]     = useState(false);
  const [error, setError]             = useState<string | null>(null);
  const [summary, setSummary]         = useState<string | null>(null);
  const [hasAnalyzed, setHasAnalyzed] = useState(false);

  async function handleAnalyze() {
    setIsLoading(true);
    setError(null);

    // Compute benchmark total return from equity curve
    const curve = result.equity_curve;
    let benchmarkTotalReturn: number | null = null;
    if (curve.length >= 2) {
      const bFirst = curve[0].benchmark_value;
      const bLast  = curve[curve.length - 1].benchmark_value;
      if (bFirst > 0) benchmarkTotalReturn = (bLast - bFirst) / bFirst;
    }

    try {
      const res = await analyzeBacktest({
        locale,
        strategy_name:               strategyName,
        model_name:                  modelName ?? null,
        horizon:                     horizon   ?? null,
        // equity_curve[0].portfolio_value is the initial capital invested
        initial_capital:             curve[0]?.portfolio_value ?? 0,
        start_date:                  curve[0]?.date ?? "",
        end_date:                    curve[curve.length - 1]?.date ?? "",
        tax_regime:                  result.tax_regime,
        cagr:                        result.metrics.annualized_return,
        sharpe:                      result.metrics.sharpe_ratio,
        max_drawdown:                result.metrics.max_drawdown,
        total_return:                result.metrics.total_return,
        n_trades:                    result.metrics.n_trades,
        benchmark_total_return:      benchmarkTotalReturn,
        benchmark_cagr:              null,
        benchmark_sharpe:            null,
        twr:                         result.twr ?? null,
        mwr:                         result.mwr ?? null,
        total_contributed:           (result.total_contributed_eur ?? 0) > 0
                                       ? result.total_contributed_eur
                                       : null,
        total_withdrawn:             (result.total_withdrawn_eur ?? 0) > 0
                                       ? result.total_withdrawn_eur
                                       : null,
        tax_impact_from_withdrawals: (result.tax_impact_from_withdrawals_eur ?? 0) > 0
                                       ? result.tax_impact_from_withdrawals_eur
                                       : null,
      });
      setSummary(res.summary);
      setHasAnalyzed(true);
    } catch (err: unknown) {
      const msg =
        err instanceof Error ? err.message : t("error");
      setError(msg);
    } finally {
      setIsLoading(false);
    }
  }

  return (
    <div className="space-y-3">
      {/* Botón principal */}
      <button
        onClick={handleAnalyze}
        disabled={isLoading}
        className={[
          "flex items-center gap-2 px-4 py-2 rounded-md text-sm font-ui font-semibold",
          "border border-[var(--accent)] text-[var(--accent)]",
          "hover:bg-[var(--accent)]/10 active:bg-[var(--accent)]/20",
          "disabled:opacity-50 disabled:cursor-not-allowed",
          "transition-colors duration-150",
        ].join(" ")}
      >
        {isLoading ? (
          <RefreshCw size={15} className="animate-spin" />
        ) : (
          <Sparkles size={15} />
        )}
        {isLoading
          ? t("analyzing")
          : hasAnalyzed
          ? t("regenerateButton")
          : t("analyzeButton")}
      </button>

      {/* Error */}
      {error && !isLoading && (
        <div className="flex items-start gap-2 px-3 py-2 rounded-md bg-red-500/10 border border-red-500/30 text-red-400 text-sm font-ui">
          <AlertCircle size={14} className="mt-0.5 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Resultado */}
      {summary && !isLoading && (
        <div
          className="rounded-md border-l-2 px-4 py-3 space-y-2"
          style={{
            background:   "var(--bg-card)",
            borderColor:  "var(--accent)",
            borderWidth:  "0 0 0 2px",
            borderStyle:  "solid",
          }}
        >
          {/* Cabecera */}
          <div className="flex items-center gap-1.5">
            <Bot size={13} style={{ color: "var(--accent)" }} />
            <p
              className="text-xs font-ui font-semibold uppercase tracking-wider"
              style={{ color: "var(--accent)" }}
            >
              {t("title")}
            </p>
          </div>

          {/* Texto del análisis */}
          <p className="text-sm font-ui text-[var(--text-primary)] leading-relaxed whitespace-pre-wrap">
            {summary}
          </p>

          {/* Footer */}
          <p className="text-[10px] font-ui text-[var(--text-muted)] italic">
            {t("footer")}
          </p>
        </div>
      )}
    </div>
  );
}

BacktestAIAnalysis.displayName = "BacktestAIAnalysis";
