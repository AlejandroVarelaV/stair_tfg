"use client";

import { useMemo } from "react";
import { useTranslations } from "next-intl";
import { Card, Skeleton, LupaTooltip } from "@/components/common";
import { SectionAnchor } from "./SectionAnchor";
import { useStats, useFeatures } from "@/lib/api/hooks";
import { tradingDaysWindowISO } from "@/lib/utils/date-window";
import type { FeatureRow } from "@/lib/api/types";

const FEATURE_KEYS: (keyof FeatureRow)[] = [
  "vol_5d", "vol_10d", "vol_21d", "vol_63d", "vol_126d", "vol_252d",
  "momentum_5d", "momentum_10d", "momentum_21d", "momentum_63d", "momentum_126d", "momentum_252d",
  "yield_spread_10y3m",
];

interface Props {
  ticker: string;
}

export function QualitySection({ ticker }: Props) {
  const t = useTranslations("datos.quality");
  const tLupa = useTranslations("lupa.datos.quality");

  const stats = useStats({ ticker });
  const window1y = useMemo(() => tradingDaysWindowISO(252), []);
  const features = useFeatures({ ticker, start: window1y.start, end: window1y.end });

  const nullsByFeature = useMemo(() => {
    const rows = features.data?.features ?? [];
    if (rows.length === 0) return null;
    const total = rows.length;
    return FEATURE_KEYS.map((k) => {
      const nulls = rows.filter((r) => r[k] === null || r[k] === undefined).length;
      return { key: k, nulls, pct: (nulls / total) * 100 };
    })
      .filter((r) => r.nulls > 0)
      .sort((a, b) => b.pct - a.pct);
  }, [features.data]);

  return (
    <SectionAnchor id="calidad" title={t("title")} description={t("description")}>
      <div className="grid gap-4 md:grid-cols-2">
        <LupaTooltip explanation={tLupa("nulls")}>
          <Card padding="md">
            <p className="text-xs uppercase tracking-widest text-[var(--text-muted)] mb-3">
              {t("nullsTitle")}
            </p>
            {features.isLoading && <Skeleton variant="rect" height={120} />}
            {nullsByFeature && nullsByFeature.length === 0 && (
              <p className="text-sm text-[var(--success)]">{t("nullsClean")}</p>
            )}
            {nullsByFeature && nullsByFeature.length > 0 && (
              <ul className="space-y-1.5">
                {nullsByFeature.map((n) => (
                  <li
                    key={n.key}
                    className="flex justify-between font-mono text-xs"
                  >
                    <span className="text-[var(--text-primary)]">{n.key}</span>
                    <span className="text-[var(--text-muted)]">
                      {n.nulls} ({n.pct.toFixed(1)}%)
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </Card>
        </LupaTooltip>

        <LupaTooltip explanation={tLupa("outliers")}>
          <Card padding="md">
            <p className="text-xs uppercase tracking-widest text-[var(--text-muted)] mb-3">
              {t("outliersTitle")}
            </p>
            {stats.isLoading && <Skeleton variant="rect" height={120} />}
            {stats.data && (
              <>
                <p className="font-mono text-2xl font-semibold text-[var(--text-primary)]">
                  {stats.data.outliers.n_outliers}
                </p>
                <p className="text-xs text-[var(--text-muted)] mt-1">
                  {stats.data.outliers.pct_outliers.toFixed(2)}% · {t("method")}:{" "}
                  {stats.data.outliers.method}
                </p>
                {stats.data.outliers.dates.length > 0 && (
                  <details className="mt-3">
                    <summary className="text-xs cursor-pointer text-[var(--accent)]">
                      {t("seeDates")}
                    </summary>
                    <ul className="mt-2 space-y-1 max-h-40 overflow-auto">
                      {stats.data.outliers.dates.slice(0, 30).map((d, i) => (
                        <li
                          key={d}
                          className="flex justify-between font-mono text-xs"
                        >
                          <span className="text-[var(--text-muted)]">{d}</span>
                          <span className="text-[var(--text-primary)]">
                            {stats.data!.outliers.values[i]?.toFixed(4)}
                          </span>
                        </li>
                      ))}
                    </ul>
                    {stats.data.outliers.dates.length > 30 && (
                      <p className="text-xs text-[var(--text-muted)] mt-2">
                        +{stats.data.outliers.dates.length - 30} {t("more")}
                      </p>
                    )}
                  </details>
                )}
              </>
            )}
          </Card>
        </LupaTooltip>
      </div>
    </SectionAnchor>
  );
}
