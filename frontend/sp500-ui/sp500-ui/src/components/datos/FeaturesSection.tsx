"use client";

import { useState, useMemo } from "react";
import { useTranslations } from "next-intl";
import { Card, LupaTooltip, Skeleton, ErrorState } from "@/components/common";
import { SectionAnchor } from "./SectionAnchor";
import { ChevronRight } from "lucide-react";
import { LineChart, Line, ResponsiveContainer } from "recharts";
import {
  FEATURE_CATEGORIES,
  formatFeatureValue,
  type FeatureMeta,
} from "@/lib/feature-catalog";
import type { FeatureRow } from "@/lib/api/types";

interface Props {
  features: FeatureRow[];
  isLoading?: boolean;
  isError?: boolean;
  onRetry?: () => void;
}

export function FeaturesSection({ features, isLoading, isError, onRetry }: Props) {
  const t = useTranslations("datos.features");
  const tNames = useTranslations("datos.featureNames");
  const tLupa = useTranslations("lupa.datos.features");

  const lastDate = features.length > 0 ? features[features.length - 1].date : "";
  const [selectedDate, setSelectedDate] = useState<string>(lastDate);

  // Keep selectedDate in sync when features load
  const effectiveDate = features.find((f) => f.date === selectedDate)
    ? selectedDate
    : lastDate;

  const selectedRow = useMemo(
    () => features.find((f) => f.date === effectiveDate) ?? null,
    [features, effectiveDate]
  );

  const sparklineWindow = useMemo(() => {
    const idx = features.findIndex((f) => f.date === effectiveDate);
    if (idx === -1) return features.slice(-60);
    return features.slice(Math.max(0, idx - 59), idx + 1);
  }, [features, effectiveDate]);

  const dateOptions = useMemo(
    () => [...features].reverse().map((f) => f.date),
    [features]
  );

  return (
    <SectionAnchor id="variables" title={t("title")} description={t("description")}>
      {isLoading && <Skeleton variant="rect" height={400} />}
      {isError && (
        <ErrorState
          title={t("error.title")}
          description={t("error.description")}
          onRetry={onRetry}
        />
      )}

      {!isLoading && !isError && features.length === 0 && (
        <Card padding="md">
          <p className="text-sm text-[var(--text-muted)]">{t("empty")}</p>
        </Card>
      )}

      {!isLoading && !isError && features.length > 0 && (
        <>
          {/* Date selector */}
          <div className="flex items-center justify-end gap-2 mb-3">
            <label
              htmlFor="feature-date"
              className="text-[11px] uppercase tracking-widest text-[var(--text-muted)] font-display font-semibold"
            >
              {t("dateLabel")}
            </label>
            <select
              id="feature-date"
              value={effectiveDate}
              onChange={(e) => setSelectedDate(e.target.value)}
              className="rounded-md bg-[var(--bg-card)] border border-[var(--border)] px-3 py-1.5 text-sm font-mono text-[var(--text-primary)] w-auto"
              style={{ width: "auto", minWidth: 130 }}
            >
              {dateOptions.map((d) => (
                <option key={d} value={d}>{d}</option>
              ))}
            </select>
          </div>

          {/* Categories */}
          <div className="space-y-2">
            {FEATURE_CATEGORIES.map((category) => (
              <details
                key={category.id}
                className="group rounded-lg border border-[var(--border)] bg-[var(--bg-card)] overflow-hidden"
                open={category.id === "volatility_rolling"}
              >
                <summary className="cursor-pointer flex items-center justify-between px-4 py-3 select-none hover:bg-[var(--bg-card-hover)] transition-colors">
                  <div className="flex items-center gap-2">
                    <ChevronRight
                      size={14}
                      className="text-[var(--text-muted)] transition-transform duration-200 group-open:rotate-90"
                    />
                    <span className="text-xs uppercase tracking-widest text-[var(--text-muted)] font-display font-semibold">
                      {t(`categories.${category.id}.title`)}
                    </span>
                    <span className="text-xs text-[var(--text-muted)] font-mono">
                      ({category.features.length})
                    </span>
                  </div>
                  <p className="hidden lg:block text-xs text-[var(--text-muted)] max-w-sm text-right">
                    {t(`categories.${category.id}.description`)}
                  </p>
                </summary>

                <div className="border-t border-[var(--border)] overflow-x-auto">
                  <table className="w-full min-w-[520px]">
                    <tbody>
                      {category.features.map((meta, idx) => {
                        const rawVal = selectedRow
                          ? (selectedRow[meta.key] as number | null)
                          : null;
                        const spark = sparklineWindow.map((row) => ({
                          v: typeof row[meta.key] === "number"
                            ? (row[meta.key] as number)
                            : null,
                        }));
                        return (
                          <FeatureRow
                            key={meta.key}
                            meta={meta}
                            value={rawVal}
                            label={tNames(meta.key)}
                            explanation={tLupa(meta.key)}
                            sparkData={spark}
                            striped={idx % 2 === 1}
                          />
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </details>
            ))}
          </div>
        </>
      )}
    </SectionAnchor>
  );
}

function FeatureRow({
  meta,
  value,
  label,
  explanation,
  sparkData,
  striped,
}: {
  meta: FeatureMeta;
  value: number | null;
  label: string;
  explanation: string;
  sparkData: { v: number | null }[];
  striped: boolean;
}) {
  const isLimited = !!(meta.limitedHistory && (value == null || Number.isNaN(value as number)));
  const validData = sparkData.filter((d) => d.v != null && !Number.isNaN(d.v as number));
  const showSparkline = validData.length >= 2 && !isLimited;

  const isBool = meta.format === "bool";
  const isTrue = isBool && value != null && !Number.isNaN(value) && value >= 0.5;

  return (
    <LupaTooltip explanation={explanation}>
      <tr
        className={[
          "border-b border-[var(--border)] last:border-b-0 transition-colors",
          striped ? "bg-[var(--bg-card-hover)]/40" : "",
          "hover:bg-[var(--bg-card-hover)]",
        ].join(" ")}
      >
        {/* Key + name */}
        <td className="px-4 py-2.5 w-1/2">
          <span className="font-mono text-[10px] text-[var(--text-muted)] mr-2">
            {meta.key}
          </span>
          <span className="text-sm text-[var(--text-primary)]">{label}</span>
        </td>

        {/* Sparkline */}
        <td className="px-2 py-2.5 w-28">
          {showSparkline && (
            <ResponsiveContainer width={100} height={22}>
              <LineChart data={validData} margin={{ top: 2, right: 2, left: 2, bottom: 2 }}>
                <Line
                  type="monotone"
                  dataKey="v"
                  stroke="var(--accent)"
                  strokeWidth={1.5}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          )}
        </td>

        {/* Value */}
        <td className="px-4 py-2.5 text-right font-mono text-sm w-24">
          {isLimited ? (
            <span className="text-[var(--text-muted)] italic text-xs">hist.</span>
          ) : (
            <span
              style={{
                color: isBool
                  ? isTrue ? "var(--accent)" : "var(--text-muted)"
                  : value == null
                  ? "var(--text-muted)"
                  : "var(--text-primary)",
                fontWeight: isBool ? 600 : undefined,
              }}
            >
              {formatFeatureValue(value, meta)}
            </span>
          )}
        </td>
      </tr>
    </LupaTooltip>
  );
}
