"use client";

import { useTranslations } from "next-intl";
import { Database } from "lucide-react";
import { PipelinePiece } from "./PipelinePiece";
import { LupaTooltip } from "@/components/common";
import { MARKETS } from "@/lib/markets";
import { validHorizons } from "@/lib/utils/valid-horizons";
import { ModelHorizonSelector } from "./ModelHorizonSelector";
import type { ReactNode } from "react";

interface Props {
  ticker: string;
  granularity: "daily" | "weekly" | "monthly";
  horizon: number;
  onChange: (patch: {
    ticker?: string;
    granularity?: "daily" | "weekly" | "monthly";
    horizon?: number;
  }) => void;
}

export function DataPiece({ ticker, granularity, horizon, onChange }: Props) {
  const t = useTranslations("predecir.pieces.data");
  const tLupa = useTranslations("lupa.predecir");

  function handleGranularityChange(g: "daily" | "weekly" | "monthly") {
    const vh = validHorizons(g);
    const maxH = Math.max(...vh) as 1 | 5 | 21;
    onChange({ granularity: g, ...(horizon > maxH ? { horizon: maxH } : {}) });
  }

  return (
    <PipelinePiece
      title={t("title")}
      subtitle={t("subtitle")}
      icon={<Database size={18} />}
      accent="data"
    >
      <Field label={t("ticker")} explanation={tLupa("ticker")}>
        <select
          value={ticker}
          onChange={(e) => onChange({ ticker: e.target.value })}
          className="w-full rounded-md bg-[var(--bg-input)] border border-[var(--border)] px-3 py-2 text-sm text-[var(--text-primary)]"
        >
          {MARKETS.map((m) => (
            <option key={m.ticker} value={m.ticker}>
              {m.ticker} · {m.fullName}
            </option>
          ))}
        </select>
      </Field>

      <Field label={t("granularity")} explanation={tLupa("granularity")}>
        <select
          value={granularity}
          onChange={(e) => handleGranularityChange(e.target.value as "daily" | "weekly" | "monthly")}
          className="w-full rounded-md bg-[var(--bg-input)] border border-[var(--border)] px-3 py-2 text-sm text-[var(--text-primary)]"
        >
          <option value="daily">{t("granularityOpts.daily")}</option>
          <option value="weekly">{t("granularityOpts.weekly")}</option>
          <option value="monthly">{t("granularityOpts.monthly")}</option>
        </select>
      </Field>

      <ModelHorizonSelector
        granularity={granularity}
        horizon={horizon}
        onChange={(h) => onChange({ horizon: h })}
      />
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
