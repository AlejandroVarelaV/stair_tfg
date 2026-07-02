"use client";

import { useMemo } from "react";
import { useTranslations } from "next-intl";
import { Card, LupaTooltip } from "@/components/common";
import { SectionAnchor } from "./SectionAnchor";
import { usePrices } from "@/lib/api/hooks";
import { tradingDaysWindowISO } from "@/lib/utils/date-window";
import {
  filterByGranularity,
  SMALL_SAMPLE_THRESHOLD,
  type GranularityKey,
} from "@/lib/utils/granularity-filter";
import { AlertTriangle } from "lucide-react";
import { clsx } from "clsx";

interface Props {
  value: GranularityKey;
  onChange: (v: GranularityKey) => void;
  ticker: string;
}

const OPTIONS: { key: GranularityKey; labelKey: string }[] = [
  { key: "all", labelKey: "all" },
  { key: "mon", labelKey: "mon" },
  { key: "tue", labelKey: "tue" },
  { key: "wed", labelKey: "wed" },
  { key: "thu", labelKey: "thu" },
  { key: "fri", labelKey: "fri" },
  { key: "weekly", labelKey: "weekly" },
  { key: "monthly", labelKey: "monthly" },
  { key: "yearly", labelKey: "yearly" },
];

export function GranularityFilter({ value, onChange, ticker }: Props) {
  const t = useTranslations("datos.granularity");
  const tLupa = useTranslations("lupa.datos");

  const window5y = useMemo(() => tradingDaysWindowISO(252 * 5), []);
  const prices = usePrices({
    ticker,
    granularity: "daily",
    start: window5y.start,
    end: window5y.end,
  });

  const filteredCount = useMemo(() => {
    const bars = prices.data?.bars ?? [];
    return filterByGranularity(bars, value).length;
  }, [prices.data, value]);

  const isSmall = filteredCount > 0 && filteredCount < SMALL_SAMPLE_THRESHOLD;

  return (
    <SectionAnchor id="granularidad" title={t("title")} description={t("description")}>
      <Card padding="md">
        <div role="radiogroup" aria-label={t("title")} className="flex flex-wrap gap-2">
          {OPTIONS.map((opt) => {
            const active = value === opt.key;
            return (
              <button
                key={opt.key}
                role="radio"
                aria-checked={active}
                onClick={() => onChange(opt.key)}
                className={clsx(
                  "px-4 py-1.5 rounded-md text-sm font-display font-semibold transition-colors",
                  active
                    ? "bg-[var(--accent)] text-[#080c10]"
                    : "bg-transparent border border-[var(--border)] text-[var(--text-primary)]/75 hover:text-[var(--text-primary)] hover:border-[var(--accent)]"
                )}
              >
                {t(`opt.${opt.labelKey}`)}
              </button>
            );
          })}
        </div>

        <p className="text-sm text-[var(--text-muted)] mt-4">
          {t("recordsResult", { n: filteredCount })}
        </p>

        {isSmall && (
          <LupaTooltip explanation={tLupa("smallSample")}>
            <div
              className="flex items-start gap-3 mt-4 p-3 rounded-md"
              style={{
                background: "rgba(245,158,11,0.12)",
                borderLeft: "3px solid var(--warn)",
              }}
              role="status"
            >
              <AlertTriangle
                size={18}
                className="shrink-0 mt-0.5"
                style={{ color: "var(--warn)" }}
              />
              <p className="text-sm text-[var(--text-primary)]">
                {t("smallSampleWarning", {
                  threshold: SMALL_SAMPLE_THRESHOLD,
                  n: filteredCount,
                })}
              </p>
            </div>
          </LupaTooltip>
        )}
      </Card>
    </SectionAnchor>
  );
}
