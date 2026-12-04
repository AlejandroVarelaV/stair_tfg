"use client";

import { useTranslations } from "next-intl";
import { clsx } from "clsx";
import { Card } from "@/components/common/Card";
import { LupaTooltip } from "@/components/common/LupaTooltip";
import type { BacktestMetrics } from "@/lib/api/types";
import { headlineReturn } from "@/lib/utils/headline-return";

interface Props {
  metrics: BacktestMetrics;
  /** Total injected via contributions (EUR), shown when > 0. */
  totalContributedEur?: number;
  /** Total withdrawn (EUR), shown when > 0. */
  totalWithdrawnEur?: number;
  /** Tax due specifically from withdrawal gains (EUR). */
  taxFromWithdrawals?: number;
  /** Time-Weighted Return from the engine (null = no contribution events). */
  twr?: number | null;
  /** Money-Weighted Return / TIR from the engine (null = no contribution events). */
  mwr?: number | null;
  /** Benchmark TWR (if a separate benchmark run was performed). */
  benchmarkTwr?: number | null;
  /** Benchmark MWR (if a separate benchmark run was performed). */
  benchmarkMwr?: number | null;
  /**
   * True when the benchmark B&H run received the same contribution schedule.
   * Shows a small "(con mismas aportaciones)" note below the benchmark badge.
   */
  hasBenchmarkContributions?: boolean;
  /** Resultado de ejemplo precalculado (anónimos): muestra el distintivo "ejemplo". */
  isDemo?: boolean;
}

function pct(value: number, decimals = 2): string {
  return (value * 100).toFixed(decimals) + "%";
}

function formatEur(value: number): string {
  return value.toLocaleString("es-ES", { maximumFractionDigits: 0 }) + " €";
}

const METRIC_REFS: Record<string, string> = {
  sharpe:      "sharpe",
  maxDrawdown: "drawdown",
  alpha:       "emh",
};

export function BacktestMetricsCard({
  metrics,
  totalContributedEur,
  totalWithdrawnEur,
  taxFromWithdrawals,
  twr,
  mwr,
  benchmarkTwr,
  benchmarkMwr,
  hasBenchmarkContributions = false,
  isDemo = false,
}: Props) {
  const t = useTranslations("simulacion.metrics");

  const alpha = metrics.alpha;
  // null cuando el benchmark B&H no pudo calcularse — sin base de
  // comparación no hay "bate/pierde" que mostrar, solo el placeholder.
  const hasAlpha = alpha != null;

  // Con aportaciones la cifra titular es el MWR (TIR); la anualizada sobre
  // lo aportado baja a línea secundaria dentro de la misma celda.
  const headline = headlineReturn({
    metrics,
    total_contributed_eur: totalContributedEur,
    mwr,
  });

  const items = [
    {
      key: "totalReturn",
      label: t("totalReturn"),
      value: pct(metrics.total_return),
      tooltip: null,
    },
    {
      key: "annualizedReturn",
      label: headline.isMwr ? t("mwrHeadline") : t("annualizedReturn"),
      value: pct(headline.value),
      secondary: headline.isMwr
        ? `${t("annualizedOnContributed")}: ${pct(metrics.annualized_return)}`
        : null,
      tooltip: null,
    },
    {
      key: "sharpe",
      label: t("sharpe"),
      value: metrics.sharpe_ratio.toFixed(4),
      tooltip: t("sharpeTooltip"),
    },
    {
      key: "maxDrawdown",
      label: t("maxDrawdown"),
      value: pct(Math.abs(metrics.max_drawdown)),
      negative: true,
      tooltip: t("drawdownTooltip"),
    },
    {
      key: "alpha",
      label: t("alpha"),
      value: hasAlpha ? pct(alpha) : "—",
      positive: hasAlpha && alpha > 0,
      negative: hasAlpha && alpha < 0,
      tooltip: t("alphaTooltip"),
    },
    {
      key: "nTrades",
      label: t("nTrades"),
      value: String(metrics.n_trades),
      tooltip: null,
    },
  ] as const;

  return (
    <Card padding="md" className="space-y-4">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <p className="text-xs font-ui font-semibold text-[var(--text-muted)] uppercase tracking-wider">
            {t("title")}
          </p>
          {isDemo && (
            <span className="text-[10px] font-ui font-semibold uppercase tracking-wider px-2 py-0.5 rounded-full bg-blue-500/15 text-blue-400">
              {t("demoBadge")}
            </span>
          )}
        </div>
        {/* Badge alpha + nota benchmark con aportaciones — sin badge si no
            hay benchmark_return/alpha con el que comparar (ver hasAlpha). */}
        <div className="flex flex-col items-end gap-0.5">
          {hasAlpha && (
            <span
              className={clsx(
                "text-xs font-ui font-semibold px-2 py-0.5 rounded-full",
                alpha > 0
                  ? "bg-emerald-500/15 text-emerald-400"
                  : alpha < 0
                  ? "bg-red-500/15 text-red-400"
                  : "bg-[var(--bg-card)] text-[var(--text-muted)]"
              )}
            >
              {alpha > 0 ? t("beatsBenchmark") : alpha < 0 ? t("losesBenchmark") : t("matchesBenchmark")}
            </span>
          )}
          {hasBenchmarkContributions && (
            <span className="text-[10px] font-ui text-[var(--text-muted)] italic">
              {t("benchmarkContributionsNote")}
            </span>
          )}
        </div>
      </div>

      <dl className="grid grid-cols-2 gap-3">
        {items.map((item) => {
          const cell = (
            <div
              key={item.key}
              className="rounded-md bg-[var(--bg-base)] border border-[var(--border)] px-3 py-2.5 space-y-0.5"
            >
              <dt
                className={clsx(
                  "text-xs font-ui text-[var(--text-muted)]",
                  "secondary" in item && item.secondary ? "leading-snug" : "truncate"
                )}
              >
                {item.label}
              </dt>
              <dd
                className={clsx(
                  "text-lg font-display font-bold",
                  "negative" in item && item.negative && !("positive" in item && item.positive)
                    ? "text-red-400"
                    : "positive" in item && item.positive
                    ? "text-emerald-400"
                    : "text-[var(--text-primary)]"
                )}
              >
                {item.value}
              </dd>
              {"secondary" in item && item.secondary && (
                <dd className="text-[11px] font-ui text-[var(--text-muted)]">{item.secondary}</dd>
              )}
            </div>
          );

          return item.tooltip ? (
            <LupaTooltip key={item.key} explanation={item.tooltip} refKey={METRIC_REFS[item.key]}>
              {cell}
            </LupaTooltip>
          ) : (
            cell
          );
        })}
      </dl>

      {/* Rentabilidad ajustada — solo cuando TWR o MWR son no nulos */}
      {(twr != null || mwr != null) && (
        <div className="border-t border-[var(--border)] pt-3 space-y-2">
          <p className="text-xs font-ui font-semibold text-[var(--text-muted)] uppercase tracking-wider">
            {t("adjustedReturnsTitle")}
          </p>
          <div className="grid grid-cols-1 gap-2">

            {/* TWR */}
            {twr != null && (
              <LupaTooltip explanation="Time-Weighted Return: mide la rentabilidad del gestor eliminando el efecto del timing de las aportaciones. Permite comparar estrategias independientemente de cuándo se invirtió el capital.">
                <div className="flex items-center justify-between rounded-md bg-[var(--bg-base)] border border-[var(--border)] px-3 py-2">
                  <span className="text-xs font-ui text-[var(--text-muted)]">{t("twrLabel")}</span>
                  <div className="flex items-center gap-2">
                    <span
                      className={clsx(
                        "text-sm font-display font-bold",
                        twr > 0 ? "text-emerald-400" : twr < 0 ? "text-red-400" : "text-[var(--text-primary)]"
                      )}
                    >
                      {twr > 0 ? "+" : ""}{(twr * 100).toFixed(2)}%
                    </span>
                    {benchmarkTwr != null && (
                      <span className="text-xs font-ui text-[var(--text-muted)]">
                        ({benchmarkTwr > 0 ? "+" : ""}{(benchmarkTwr * 100).toFixed(2)}% {t("benchmarkLabel")})
                      </span>
                    )}
                  </div>
                </div>
              </LupaTooltip>
            )}

            {/* MWR */}
            {mwr != null && (
              <LupaTooltip explanation="Money-Weighted Return o TIR: refleja la rentabilidad real del inversor, ponderada por el capital invertido en cada momento. Sensible al timing de las aportaciones.">
                <div className="flex items-center justify-between rounded-md bg-[var(--bg-base)] border border-[var(--border)] px-3 py-2">
                  <span className="text-xs font-ui text-[var(--text-muted)]">{t("mwrLabel")}</span>
                  <div className="flex items-center gap-2">
                    <span
                      className={clsx(
                        "text-sm font-display font-bold",
                        mwr > 0 ? "text-emerald-400" : mwr < 0 ? "text-red-400" : "text-[var(--text-primary)]"
                      )}
                    >
                      {mwr > 0 ? "+" : ""}{(mwr * 100).toFixed(2)}%
                    </span>
                    {benchmarkMwr != null && (
                      <span className="text-xs font-ui text-[var(--text-muted)]">
                        ({benchmarkMwr > 0 ? "+" : ""}{(benchmarkMwr * 100).toFixed(2)}% {t("benchmarkLabel")})
                      </span>
                    )}
                  </div>
                </div>
              </LupaTooltip>
            )}

          </div>
        </div>
      )}

      {/* Aportaciones / retiradas — solo se muestran si hubo movimientos */}
      {((totalContributedEur ?? 0) > 0 || (totalWithdrawnEur ?? 0) > 0) && (
        <div className="border-t border-[var(--border)] pt-3 space-y-2">
          <p className="text-xs font-ui font-semibold text-[var(--text-muted)] uppercase tracking-wider">
            {t("capitalFlowsTitle")}
          </p>
          <div className="grid grid-cols-1 gap-1.5 text-xs font-ui">
            {(totalContributedEur ?? 0) > 0 && (
              <div className="flex items-center justify-between">
                <span className="text-[var(--text-muted)]">{t("totalContributed")}</span>
                <span className="font-semibold text-emerald-400">
                  +{formatEur(totalContributedEur!)}
                </span>
              </div>
            )}
            {(totalWithdrawnEur ?? 0) > 0 && (
              <div className="flex items-center justify-between">
                <span className="text-[var(--text-muted)]">{t("totalWithdrawn")}</span>
                <span className="font-semibold text-red-400">
                  −{formatEur(totalWithdrawnEur!)}
                </span>
              </div>
            )}
            {(taxFromWithdrawals ?? 0) > 0 && (
              <div className="flex items-center justify-between">
                <span className="text-[var(--text-muted)]">{t("taxFromWithdrawals")}</span>
                <span className="font-semibold text-amber-400">
                  {formatEur(taxFromWithdrawals!)}
                </span>
              </div>
            )}
          </div>
        </div>
      )}
    </Card>
  );
}

BacktestMetricsCard.displayName = "BacktestMetricsCard";
