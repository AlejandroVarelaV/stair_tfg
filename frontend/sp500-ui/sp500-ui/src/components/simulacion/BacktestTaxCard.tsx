"use client";

import { useState } from "react";
import { useTranslations } from "next-intl";
import { ChevronDown, ChevronUp } from "lucide-react";
import { Card } from "@/components/common/Card";
import type { BacktestResponse } from "@/lib/api/types";

type TaxProps = Pick<
  BacktestResponse,
  | "tax_regime"
  | "tax_due_eur"
  | "net_gain_before_tax"
  | "net_gain_after_tax"
  | "effective_tax_rate"
  | "tax_breakdown"
>;

interface Props {
  data: TaxProps;
}

function formatEur(value: number): string {
  return value.toLocaleString("es-ES", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }) + " €";
}

function formatPct(value: number): string {
  return (value * 100).toFixed(2) + "%";
}

export function BacktestTaxCard({ data }: Props) {
  const t = useTranslations("simulacion.tax");
  const [open, setOpen] = useState(data.tax_due_eur > 0);

  return (
    <Card padding="none" className="overflow-hidden">
      {/* Header colapsable */}
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="w-full flex items-center justify-between px-5 py-3.5 text-left hover:bg-[var(--bg-card-hover)] transition-colors"
      >
        <span className="text-xs font-ui font-semibold text-[var(--text-muted)] uppercase tracking-wider">
          {t("title")}
        </span>
        {open ? <ChevronUp size={14} className="text-[var(--text-muted)]" /> : <ChevronDown size={14} className="text-[var(--text-muted)]" />}
      </button>

      {open && (
        <div className="px-5 pb-5 pt-1 space-y-4 border-t border-[var(--border)]">
          {/* Resumen */}
          <dl className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
            <div className="rounded-md bg-[var(--bg-base)] border border-[var(--border)] px-3 py-2.5 space-y-0.5">
              <dt className="text-xs font-ui text-[var(--text-muted)]">{t("regime")}</dt>
              <dd className="text-sm font-ui font-semibold text-[var(--text-primary)] truncate">{data.tax_regime}</dd>
            </div>
            <div className="rounded-md bg-[var(--bg-base)] border border-[var(--border)] px-3 py-2.5 space-y-0.5">
              <dt className="text-xs font-ui text-[var(--text-muted)]">{t("grossGain")}</dt>
              <dd className="text-sm font-display font-bold text-[var(--text-primary)]">{formatEur(data.net_gain_before_tax)}</dd>
            </div>
            <div className="rounded-md bg-[var(--bg-base)] border border-[var(--border)] px-3 py-2.5 space-y-0.5">
              <dt className="text-xs font-ui text-[var(--text-muted)]">{t("taxDue")}</dt>
              <dd className="text-sm font-display font-bold text-red-400">{formatEur(data.tax_due_eur)}</dd>
            </div>
            <div className="rounded-md bg-[var(--bg-base)] border border-[var(--border)] px-3 py-2.5 space-y-0.5">
              <dt className="text-xs font-ui text-[var(--text-muted)]">{t("netGain")}</dt>
              <dd className="text-sm font-display font-bold text-emerald-400">{formatEur(data.net_gain_after_tax)}</dd>
            </div>
          </dl>

          {/* Aviso de cálculo simplificado — el motor no modela ejercicios
              anuales ni compensación de pérdidas (ver backend/tax). */}
          <p className="text-xs font-ui text-amber-400 leading-relaxed">
            {t("simplifiedNote")}
          </p>

          {/* Tipo efectivo */}
          <p className="text-xs font-ui text-[var(--text-muted)]">
            {t("effectiveRate")}: <span className="text-[var(--text-primary)] font-semibold">{formatPct(data.effective_tax_rate)}</span>
          </p>

          {/* Tabla de tramos */}
          {data.tax_breakdown.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full text-xs font-ui">
                <thead>
                  <tr className="border-b border-[var(--border)] text-[var(--text-muted)]">
                    <th className="text-left py-1.5 pr-3 font-semibold">{t("col.bracket")}</th>
                    <th className="text-right py-1.5 pr-3 font-semibold">{t("col.base")}</th>
                    <th className="text-right py-1.5 pr-3 font-semibold">{t("col.rate")}</th>
                    <th className="text-right py-1.5 font-semibold">{t("col.tax")}</th>
                  </tr>
                </thead>
                <tbody>
                  {data.tax_breakdown.map((row, i) => (
                    <tr key={i} className="border-b border-[var(--border)] last:border-0">
                      <td className="py-1.5 pr-3 text-[var(--text-primary)]">{row.bracket}</td>
                      <td className="py-1.5 pr-3 text-right text-[var(--text-primary)] font-mono">{formatEur(row.base)}</td>
                      <td className="py-1.5 pr-3 text-right text-[var(--text-muted)] font-mono">{formatPct(row.rate)}</td>
                      <td className="py-1.5 text-right text-red-400 font-mono">{formatEur(row.tax)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {/* Nota legal */}
          <p className="text-[10px] font-ui text-[var(--text-muted)] italic leading-relaxed">
            {t("legalNote")}
          </p>
        </div>
      )}
    </Card>
  );
}

BacktestTaxCard.displayName = "BacktestTaxCard";
