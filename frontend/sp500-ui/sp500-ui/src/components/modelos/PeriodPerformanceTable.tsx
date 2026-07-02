"use client";

import { useMemo, useState } from "react";
import { useTranslations } from "next-intl";
import { Card, LupaTooltip, Skeleton, ErrorState } from "@/components/common";
import type { PeriodPerformance } from "@/lib/api/types";

interface Props {
  periods: PeriodPerformance[];
  taskType: "regression" | "classification";
  isLoading: boolean;
  isError: boolean;
  onRetry?: () => void;
}

type PeriodFilter = "regime" | "annual";

export function PeriodPerformanceTable({
  periods,
  taskType,
  isLoading,
  isError,
  onRetry,
}: Props) {
  const t      = useTranslations("modelos.byPeriod");
  const tLabel = useTranslations("modelos.byPeriod.labels");
  const tLupa  = useTranslations("lupa.modelos");

  const [filter, setFilter] = useState<PeriodFilter>("regime");

  const filtered = useMemo(() => {
    const list = periods.filter((p) => p.period_type === filter);
    if (filter === "annual") {
      return [...list].sort((a, b) => a.period_label.localeCompare(b.period_label));
    }
    return [...list].sort((a, b) => a.period_start.localeCompare(b.period_start));
  }, [periods, filter]);

  const bestPeriodLabel = useMemo(() => {
    if (filtered.length === 0) return null;
    return filtered.reduce<{ label: string; acc: number } | null>((acc, p) => {
      const v = p.directional_accuracy;
      if (v === null) return acc;
      if (!acc || v > acc.acc) return { label: p.period_label, acc: v };
      return acc;
    }, null)?.label ?? null;
  }, [filtered]);

  if (isError) {
    return (
      <ErrorState
        title={t("error.title")}
        description={t("error.description")}
        onRetry={onRetry}
      />
    );
  }

  if (isLoading) {
    return <Skeleton variant="rect" height={380} />;
  }

  if (periods.length === 0) {
    return (
      <Card padding="md">
        <p className="text-sm text-[var(--text-muted)]">{t("empty")}</p>
      </Card>
    );
  }

  const isClf            = taskType === "classification";
  const secondaryHeader  = isClf ? "AUC-ROC" : "MAE";
  const secondaryLupa    = isClf ? tLupa("metrics.roc_auc") : tLupa("metrics.mae");

  return (
    <Card padding="md">
      {/* Toggle filtro */}
      <div className="flex items-center justify-between mb-4 flex-wrap gap-3">
        <p className="text-xs uppercase tracking-widest text-[var(--text-muted)] font-display font-semibold">
          {t("subtitle", { count: filtered.length })}
        </p>
        <div
          role="group"
          className="inline-flex rounded-md overflow-hidden border border-[var(--border)]"
        >
          <button
            onClick={() => setFilter("regime")}
            aria-pressed={filter === "regime"}
            className={`px-3 py-1 text-xs font-display font-semibold transition-colors ${
              filter === "regime"
                ? "bg-[var(--accent)] text-[#080c10]"
                : "text-[var(--text-primary)] opacity-70 hover:opacity-100 hover:bg-[var(--bg-card-hover)]"
            }`}
          >
            {t("filter.regime")}
          </button>
          <button
            onClick={() => setFilter("annual")}
            aria-pressed={filter === "annual"}
            className={`px-3 py-1 text-xs font-display font-semibold transition-colors ${
              filter === "annual"
                ? "bg-[var(--accent)] text-[#080c10]"
                : "text-[var(--text-primary)] opacity-70 hover:opacity-100 hover:bg-[var(--bg-card-hover)]"
            }`}
          >
            {t("filter.annual")}
          </button>
        </div>
      </div>

      {/* Tabla */}
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-[var(--border)]">
              <th className="text-left px-3 py-2 font-display font-semibold text-[var(--text-muted)] text-xs uppercase tracking-widest">
                {t("col.period")}
              </th>
              <th className="text-left px-3 py-2 font-display font-semibold text-[var(--text-muted)] text-xs uppercase tracking-widest hidden md:table-cell">
                {t("col.range")}
              </th>
              <th className="text-right px-3 py-2 font-display font-semibold text-[var(--text-muted)] text-xs uppercase tracking-widest">
                <LupaTooltip explanation={tLupa("metrics.directionalAcc")}>
                  <span>{t("col.dirAcc")}</span>
                </LupaTooltip>
              </th>
              <th className="text-right px-3 py-2 font-display font-semibold text-[var(--text-muted)] text-xs uppercase tracking-widest">
                <LupaTooltip explanation={secondaryLupa}>
                  <span>{secondaryHeader}</span>
                </LupaTooltip>
              </th>
              <th className="text-right px-3 py-2 font-display font-semibold text-[var(--text-muted)] text-xs uppercase tracking-widest">
                {t("col.nPreds")}
              </th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((p) => (
              <PeriodRow
                key={p.period_label}
                period={p}
                isBest={p.period_label === bestPeriodLabel}
                isClf={isClf}
                bestTooltip={t("bestForModel")}
                periodLabel={tLabel(p.period_label)}
              />
            ))}
          </tbody>
        </table>
      </div>

      <p className="text-[11px] text-[var(--text-muted)] mt-3 italic">
        {t(`note.${filter}`)}
      </p>
    </Card>
  );
}

function PeriodRow({
  period,
  isBest,
  isClf,
  bestTooltip,
  periodLabel,
}: {
  period: PeriodPerformance;
  isBest: boolean;
  isClf: boolean;
  bestTooltip: string;
  periodLabel: string;
}) {
  const dirAcc = period.directional_accuracy;
  const dirAccColor =
    dirAcc === null
      ? "var(--text-muted)"
      : dirAcc >= 0.55
      ? "var(--success, #10b981)"
      : dirAcc < 0.45
      ? "var(--danger, #f87171)"
      : "var(--text-primary)";

  const secondaryValue = isClf
    ? period.auc_roc !== null
      ? (period.auc_roc * 100).toFixed(2) + "%"
      : "—"
    : period.mae !== null
    ? period.mae.toFixed(4)
    : "—";

  const row = (
    <tr
      className="border-b border-[var(--border)] last:border-b-0 transition-colors hover:bg-[var(--bg-card-hover)]"
      style={isBest ? { background: "rgba(16, 185, 129, 0.06)" } : undefined}
    >
      <td className="px-3 py-2 text-[var(--text-primary)]">
        <span>{periodLabel}</span>
        {isBest && (
          <span
            className="ml-2 text-[9px] uppercase tracking-widest font-bold align-middle"
            style={{ color: "var(--accent)" }}
          >
            ★
          </span>
        )}
      </td>
      <td className="px-3 py-2 font-mono text-[11px] text-[var(--text-muted)] hidden md:table-cell">
        {period.period_start} → {period.period_end}
      </td>
      <td className="px-3 py-2 text-right font-mono font-semibold" style={{ color: dirAccColor }}>
        {dirAcc !== null ? (dirAcc * 100).toFixed(2) + "%" : "—"}
      </td>
      <td className="px-3 py-2 text-right font-mono text-[var(--text-primary)]">
        {secondaryValue}
      </td>
      <td className="px-3 py-2 text-right font-mono text-[var(--text-muted)]">
        {period.n_predictions}
      </td>
    </tr>
  );

  if (isBest) {
    return <LupaTooltip explanation={bestTooltip}>{row}</LupaTooltip>;
  }

  return row;
}

PeriodPerformanceTable.displayName = "PeriodPerformanceTable";
