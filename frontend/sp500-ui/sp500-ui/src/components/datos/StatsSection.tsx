"use client";

import { useTranslations } from "next-intl";
import { Card, Skeleton, ErrorState, LupaTooltip } from "@/components/common";
import { SectionAnchor } from "./SectionAnchor";
import { useStats } from "@/lib/api/hooks";

interface Props {
  ticker: string;
}

export function StatsSection({ ticker }: Props) {
  const t = useTranslations("datos.stats");
  const tLupa = useTranslations("lupa.datos.stats");

  const stats = useStats({ ticker, column: "log_return" });

  return (
    <SectionAnchor id="tests" title={t("title")} description={t("description")}>
      {stats.isLoading && <Skeleton variant="rect" height={260} />}
      {stats.isError && (
        <ErrorState
          title={t("error.title")}
          description={t("error.description")}
          onRetry={() => stats.refetch()}
        />
      )}

      {stats.data && (
        <div className="space-y-5">
          <Card variant="marble" padding="md">
            <p className="text-xs uppercase tracking-widest text-[var(--text-muted)] mb-1">
              {t("conclusion")}
            </p>
            <p className="font-display text-lg text-[var(--text-primary)]">
              {stats.data.stationarity_conclusion}
            </p>
            <p className="text-xs text-[var(--text-muted)] mt-2">
              {t("series")}:{" "}
              <span className="font-mono">{stats.data.series_name}</span> ·{" "}
              {t("nObs")}:{" "}
              <span className="font-mono">{stats.data.n_observations}</span>
            </p>
          </Card>

          <div className="grid gap-4 md:grid-cols-3">
            <TestCard
              title="ADF"
              statistic={stats.data.adf.statistic}
              pValue={stats.data.adf.p_value}
              passes={stats.data.adf.is_stationary}
              passLabel={t("stationary")}
              failLabel={t("nonStationary")}
              interpretation={stats.data.adf.interpretation}
              explanation={tLupa("adf")}
              refKey="adf"
            />
            <TestCard
              title="KPSS"
              statistic={stats.data.kpss.statistic}
              pValue={stats.data.kpss.p_value}
              passes={stats.data.kpss.is_stationary}
              passLabel={t("stationary")}
              failLabel={t("nonStationary")}
              interpretation={stats.data.kpss.interpretation}
              explanation={tLupa("kpss")}
              refKey="kpss"
            />
            <TestCard
              title="Jarque-Bera"
              statistic={stats.data.jarque_bera.statistic}
              pValue={stats.data.jarque_bera.p_value}
              passes={stats.data.jarque_bera.is_normal}
              passLabel={t("normal")}
              failLabel={t("nonNormal")}
              interpretation={stats.data.jarque_bera.interpretation}
              explanation={tLupa("jb")}
              refKey="jb"
            />
          </div>

          <Card padding="md">
            <p className="text-xs uppercase tracking-widest text-[var(--text-muted)] mb-3">
              {t("descriptive")}
            </p>
            <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
              <Stat label={t("mean")} value={stats.data.descriptive.mean} explanation={tLupa("mean")} />
              <Stat label={t("std")} value={stats.data.descriptive.std} explanation={tLupa("std")} />
              <Stat label={t("min")} value={stats.data.descriptive.min} explanation={tLupa("min")} />
              <Stat label={t("max")} value={stats.data.descriptive.max} explanation={tLupa("max")} />
              <Stat label={t("skewness")} value={stats.data.descriptive.skewness} explanation={tLupa("skewness")} />
              <Stat label={t("kurtosis")} value={stats.data.descriptive.kurtosis_excess} explanation={tLupa("kurtosis")} />
            </div>
          </Card>
        </div>
      )}
    </SectionAnchor>
  );
}

function TestCard({
  title,
  statistic,
  pValue,
  passes,
  passLabel,
  failLabel,
  interpretation,
  explanation,
  refKey,
}: {
  title: string;
  statistic: number;
  pValue: number;
  passes: boolean;
  passLabel: string;
  failLabel: string;
  interpretation: string;
  explanation: string;
  refKey?: string;
}) {
  return (
    <LupaTooltip explanation={explanation} refKey={refKey}>
      <Card padding="md" className="h-full">
        <div className="flex items-baseline justify-between mb-3">
          <p className="font-display text-base font-bold text-primary">
            {title}
          </p>
          <span
            className="text-xs px-2 py-0.5 rounded-full"
            style={{
              background: passes
                ? "rgba(16,185,129,0.15)"
                : "rgba(244,63,94,0.15)",
              color: passes ? "var(--success)" : "var(--danger)",
            }}
          >
            {passes ? passLabel : failLabel}
          </span>
        </div>
        <div className="space-y-1 font-mono text-xs text-[var(--text-muted)]">
          <p>
            statistic ={" "}
            <span className="text-[var(--text-primary)]">
              {statistic.toFixed(4)}
            </span>
          </p>
          <p>
            p-value ={" "}
            <span className="text-[var(--text-primary)]">
              {pValue.toFixed(4)}
            </span>
          </p>
        </div>
        <p className="text-xs text-[var(--text-muted)] mt-3 leading-relaxed">
          {interpretation}
        </p>
      </Card>
    </LupaTooltip>
  );
}

function Stat({
  label,
  value,
  explanation,
}: {
  label: string;
  value: number;
  explanation: string;
}) {
  return (
    <LupaTooltip explanation={explanation}>
      <div>
        <p className="text-xs uppercase tracking-wider text-[var(--text-muted)] mb-1 font-display font-semibold">
          {label}
        </p>
        <p className="font-mono text-lg font-semibold text-[var(--text-primary)]">
          {value.toFixed(4)}
        </p>
      </div>
    </LupaTooltip>
  );
}
