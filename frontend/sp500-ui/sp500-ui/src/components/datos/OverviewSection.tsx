"use client";

import { useMemo, useState } from "react";
import { useTranslations } from "next-intl";
import { Card, Skeleton, ErrorState, LupaTooltip } from "@/components/common";
import { SectionAnchor } from "./SectionAnchor";
import { usePrices } from "@/lib/api/hooks";
import { todayISO, subtractDaysISO } from "@/lib/utils/date-window";
import { MARKET_DATA_MIN_DATE } from "@/lib/constants/market-data";
import { clsx } from "clsx";
import type { PriceBar } from "@/lib/api/types";

interface Props {
  ticker: string;
}

type Granularity = "daily" | "weekly" | "monthly" | "annually";

const GRANULARITIES: { key: Granularity; labelKey: string }[] = [
  { key: "daily",    labelKey: "daily"    },
  { key: "weekly",   labelKey: "weekly"   },
  { key: "monthly",  labelKey: "monthly"  },
  { key: "annually", labelKey: "annually" },
];

const PRESETS: { key: string; days: number; labelKey: string }[] = [
  { key: "1y",  days: 365,       labelKey: "1y"  },
  { key: "5y",  days: 365 * 5,   labelKey: "5y"  },
  { key: "10y", days: 365 * 10,  labelKey: "10y" },
  { key: "20y", days: 365 * 20,  labelKey: "20y" },
  { key: "max", days: 365 * 100, labelKey: "max" },
];

function clampStart(start: string): string {
  return start < MARKET_DATA_MIN_DATE ? MARKET_DATA_MIN_DATE : start;
}

function daysBetween(a: string, b: string): number {
  const da = new Date(a + "T00:00:00Z").getTime();
  const db = new Date(b + "T00:00:00Z").getTime();
  return Math.round((db - da) / 86_400_000);
}

function aggregateBars(bars: PriceBar[], granularity: Granularity): PriceBar[] {
  if (granularity === "daily") return bars;
  const groups = new Map<string, PriceBar[]>();
  for (const bar of bars) {
    const date = new Date(bar.date + "T00:00:00Z");
    let key: string;
    if (granularity === "weekly") {
      const d = new Date(date);
      d.setUTCDate(d.getUTCDate() - ((d.getUTCDay() + 6) % 7));
      key = d.toISOString().slice(0, 10);
    } else if (granularity === "monthly") {
      key = `${date.getUTCFullYear()}-${String(date.getUTCMonth() + 1).padStart(2, "0")}-01`;
    } else {
      key = `${date.getUTCFullYear()}-01-01`;
    }
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(bar);
  }
  const result: PriceBar[] = [];
  for (const [key, group] of groups) {
    if (group.length === 0) continue;
    result.push({
      date: key,
      open: group[0].open,
      high: Math.max(...group.map((b) => b.high)),
      low: Math.min(...group.map((b) => b.low)),
      close: group[group.length - 1].close,
      adj_close: group[group.length - 1].adj_close,
      volume: group.reduce((s, b) => s + (b.volume ?? 0), 0),
      log_return: group[group.length - 1].log_return,
    });
  }
  return result.sort((a, b) => a.date.localeCompare(b.date));
}

export function OverviewSection({ ticker }: Props) {
  const t = useTranslations("datos.overview");
  const tLupa = useTranslations("lupa.datos");

  const today = useMemo(() => todayISO(), []);
  const sliderMaxStart = useMemo(() => subtractDaysISO(today, 365), [today]);
  const totalDays = useMemo(
    () => daysBetween(MARKET_DATA_MIN_DATE, sliderMaxStart),
    [sliderMaxStart]
  );

  const [daysOffset, setDaysOffset] = useState<number>(totalDays);
  const [granularity, setGranularity] = useState<Granularity>("daily");

  const startDate = useMemo(() => {
    const proposedStart = subtractDaysISO(
      sliderMaxStart,
      totalDays - daysOffset + 365
    );
    return clampStart(proposedStart);
  }, [daysOffset, totalDays, sliderMaxStart]);

  function applyPreset(days: number) {
    const proposedStart = clampStart(subtractDaysISO(today, days));
    const offset = daysBetween(MARKET_DATA_MIN_DATE, proposedStart);
    setDaysOffset(Math.min(Math.max(offset, 0), totalDays));
  }

  const prices = usePrices({
    ticker,
    granularity: "daily",
    start: startDate,
    end: today,
  });

  const aggregatedBars = useMemo(() => {
    const bars = prices.data?.bars ?? [];
    const sorted = [...bars].sort((a, b) => a.date.localeCompare(b.date));
    return aggregateBars(sorted, granularity);
  }, [prices.data, granularity]);

  const summary = useMemo(() => {
    if (aggregatedBars.length < 2) return null;
    const first = aggregatedBars[0];
    const last = aggregatedBars[aggregatedBars.length - 1];
    const totalReturn = ((last.close - first.close) / first.close) * 100;
    const high = Math.max(...aggregatedBars.map((b) => b.high));
    const low = Math.min(...aggregatedBars.map((b) => b.low));
    return {
      records: aggregatedBars.length,
      from: first.date,
      to: last.date,
      lastPrice: last.close,
      totalReturn,
      high,
      low,
    };
  }, [aggregatedBars]);

  const yearsApprox = (daysBetween(startDate, today) / 365).toFixed(1);

  return (
    <SectionAnchor id="overview" title={t("title")} description={t("description")}>
      <Card padding="md" className="space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-3">
          <p className="text-xs uppercase tracking-widest text-[var(--text-muted)]">
            {t("rangeLabel", { start: startDate, end: today, years: yearsApprox })}
          </p>
          <div className="flex flex-wrap gap-2">
            {PRESETS.map((p) => (
              <button
                key={p.key}
                onClick={() => applyPreset(p.days)}
                className={clsx(
                  "px-3 py-1 rounded-md text-xs font-display font-semibold transition-colors",
                  "border border-[var(--border)] text-[var(--text-primary)]/75",
                  "hover:text-[var(--text-primary)] hover:border-[var(--accent)]"
                )}
              >
                {t(`preset.${p.labelKey}`)}
              </button>
            ))}
          </div>
        </div>

        <input
          type="range"
          min={0}
          max={totalDays}
          step={30}
          value={daysOffset}
          onChange={(e) => setDaysOffset(Number(e.target.value))}
          className="w-full"
          aria-label={t("sliderLabel")}
        />

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex justify-between text-xs text-[var(--text-muted)] font-mono gap-6">
            <span>{MARKET_DATA_MIN_DATE}</span>
            <span>{sliderMaxStart}</span>
          </div>

          {/* Granularity selector */}
          <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:gap-2">
            <span className="text-[11px] uppercase tracking-widest text-[var(--text-muted)] font-display font-semibold">
              {t("granularityLabel")}
            </span>
            <div
              role="group"
              className="inline-flex rounded-md overflow-hidden border border-[var(--border)]"
            >
              {GRANULARITIES.map((g) => {
                const active = granularity === g.key;
                return (
                  <button
                    key={g.key}
                    onClick={() => setGranularity(g.key)}
                    aria-current={active ? "true" : "false"}
                    className={clsx(
                      "px-3 py-1.5 text-xs font-display font-semibold transition-colors",
                      active
                        ? "bg-[var(--accent)] text-[#080c10]"
                        : "text-[var(--text-primary)] opacity-70 hover:opacity-100 hover:bg-[var(--bg-card-hover)]"
                    )}
                  >
                    {t(`granularity.${g.labelKey}`)}
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </Card>

      {prices.isLoading && (
        <div className="grid gap-4 md:grid-cols-3">
          {Array.from({ length: 6 }).map((_, i) => (
            <Skeleton key={i} variant="rect" height={88} />
          ))}
        </div>
      )}
      {prices.isError && (
        <ErrorState
          title={t("error.title")}
          description={t("error.description")}
          onRetry={() => prices.refetch()}
        />
      )}
      {summary && (
        <div className="grid gap-4 md:grid-cols-3">
          <Metric
            label={t("records")}
            value={String(summary.records)}
            explanation={tLupa("records")}
          />
          <Metric
            label={t("dateRange")}
            value={`${summary.from} → ${summary.to}`}
            explanation={tLupa("dateRange")}
          />
          <Metric
            label={t("frequency")}
            value={t(`granularity.${granularity}`)}
            explanation={tLupa("frequency")}
          />
          <Metric
            label={t("lastPrice")}
            value={summary.lastPrice.toFixed(2)}
            mono
            explanation={tLupa("lastPrice")}
          />
          <Metric
            label={t("totalReturn")}
            value={`${summary.totalReturn >= 0 ? "+" : ""}${summary.totalReturn.toFixed(2)}%`}
            color={summary.totalReturn >= 0 ? "var(--success)" : "var(--danger)"}
            mono
            explanation={tLupa("totalReturn")}
          />
          <Metric
            label={t("rangeHL")}
            value={`${summary.low.toFixed(2)} – ${summary.high.toFixed(2)}`}
            mono
            explanation={tLupa("rangeHL")}
          />
        </div>
      )}
    </SectionAnchor>
  );
}

function Metric({
  label,
  value,
  color,
  mono,
  explanation,
}: {
  label: string;
  value: string;
  color?: string;
  mono?: boolean;
  explanation: string;
}) {
  return (
    <LupaTooltip explanation={explanation}>
      <Card padding="md">
        <p className="text-xs uppercase tracking-widest text-[var(--text-muted)] mb-2">
          {label}
        </p>
        <p
          className={
            mono ? "font-mono text-2xl font-semibold" : "font-ui text-base font-semibold"
          }
          style={{ color: color ?? "var(--text-primary)" }}
        >
          {value}
        </p>
      </Card>
    </LupaTooltip>
  );
}
