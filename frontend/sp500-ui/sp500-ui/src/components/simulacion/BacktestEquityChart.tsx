"use client";

import { useTranslations } from "next-intl";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
} from "recharts";
import type { ContributionEvent, EquityPoint } from "@/lib/api/types";
import { LupaTooltip } from "@/components/common/LupaTooltip";

interface Props {
  curve: EquityPoint[];
  strategyLabel: string;
  contributionEvents?: ContributionEvent[];
}

function formatDate(dateStr: string): string {
  const d = new Date(dateStr);
  return d.toLocaleDateString("es-ES", { month: "short", year: "2-digit" });
}

function formatEur(value: number): string {
  return value.toLocaleString("es-ES", { maximumFractionDigits: 0 }) + " €";
}

interface CustomTooltipProps {
  active?: boolean;
  payload?: Array<{ name: string; value: number; color: string }>;
  label?: string;
  strategyLabel: string;
}

function CustomTooltip({ active, payload, label, strategyLabel }: CustomTooltipProps) {
  if (!active || !payload?.length) return null;

  const strategy = payload.find((p) => p.name === "portfolio");
  const benchmark = payload.find((p) => p.name === "benchmark");
  const diff = strategy && benchmark ? strategy.value - benchmark.value : null;

  return (
    <div
      className="px-3 py-2 rounded-md text-xs font-ui space-y-1 shadow-lg"
      style={{
        background: "var(--bg-card)",
        border: "1px solid var(--border)",
        color: "var(--text-primary)",
      }}
    >
      <p className="font-semibold text-[var(--text-muted)]">{label}</p>
      {strategy && (
        <p style={{ color: "var(--color-accent, var(--accent))" }}>
          {strategyLabel}: {formatEur(strategy.value)}
        </p>
      )}
      {benchmark && (
        <p style={{ color: "var(--text-muted)" }}>
          Benchmark: {formatEur(benchmark.value)}
        </p>
      )}
      {diff !== null && (
        <p className={diff >= 0 ? "text-emerald-400" : "text-red-400"}>
          Diferencia: {diff >= 0 ? "+" : ""}{formatEur(diff)}
        </p>
      )}
    </div>
  );
}

export function BacktestEquityChart({ curve, strategyLabel, contributionEvents }: Props) {
  const t  = useTranslations("simulacion.chart");
  const tT = useTranslations("simulacion.tooltips");

  const data = curve.map((p) => ({
    date: formatDate(p.date),
    rawDate: p.date,
    portfolio: p.portfolio_value,
    benchmark: p.benchmark_value,
  }));

  // Map contribution events to the formatted date labels used in the chart
  // Find the closest data point for each event date to get its label.
  const eventLines = (contributionEvents ?? []).map((ev) => {
    const rawTarget = ev.date;
    // Find the data index whose rawDate is closest to the event date
    let closest = data[0];
    for (const pt of data) {
      if (pt.rawDate <= rawTarget) closest = pt;
      else break;
    }
    return { label: closest.date, amount: ev.amount };
  });

  // Muestra un tick cada ~40 puntos para no saturar el eje X
  const tickIndices = new Set<number>();
  const step = Math.max(1, Math.floor(data.length / 8));
  for (let i = 0; i < data.length; i += step) tickIndices.add(i);
  tickIndices.add(data.length - 1);

  return (
    <LupaTooltip explanation={tT("equityChart")}>
    <div className="space-y-2">
      <p className="text-xs font-ui font-semibold text-[var(--text-muted)] uppercase tracking-wider">
        {t("title")}
      </p>
      <ResponsiveContainer width="100%" height={320}>
        <LineChart data={data} margin={{ top: 4, right: 30, bottom: 4, left: 8 }}>
          <CartesianGrid
            strokeDasharray="3 3"
            stroke="var(--border)"
            opacity={0.5}
          />
          <XAxis
            dataKey="date"
            tick={{ fontSize: 10, fill: "var(--text-muted)", fontFamily: "var(--font-ui)" }}
            tickLine={false}
            axisLine={{ stroke: "var(--border)" }}
            interval={step - 1}
          />
          <YAxis
            tickFormatter={(v: number) => v.toLocaleString("es-ES", { maximumFractionDigits: 0 })}
            tick={{ fontSize: 10, fill: "var(--text-muted)", fontFamily: "var(--font-ui)" }}
            tickLine={false}
            axisLine={false}
            width={72}
          />
          <Tooltip
            content={<CustomTooltip strategyLabel={strategyLabel} />}
            cursor={{ stroke: "var(--accent)", strokeWidth: 1, strokeDasharray: "4 2" }}
          />
          <Legend
            formatter={(value) => {
              if (value === "portfolio") return strategyLabel;
              // When the benchmark also received the same contributions, indicate it
              return contributionEvents && contributionEvents.length > 0
                ? t("benchmarkWithContributions")
                : t("benchmark");
            }}
            wrapperStyle={{ fontSize: 11, fontFamily: "var(--font-ui)" }}
          />
          <Line
            type="monotone"
            dataKey="portfolio"
            stroke="var(--accent)"
            strokeWidth={2}
            dot={false}
            activeDot={{ r: 3, fill: "var(--accent)" }}
          />
          <Line
            type="monotone"
            dataKey="benchmark"
            stroke="var(--text-muted)"
            strokeWidth={1.5}
            strokeDasharray="5 3"
            dot={false}
            activeDot={{ r: 3, fill: "var(--text-muted)" }}
          />
          {/* Contribution / withdrawal markers */}
          {eventLines.map((ev, i) => (
            <ReferenceLine
              key={i}
              x={ev.label}
              stroke={ev.amount >= 0 ? "#34d399" : "#f87171"}
              strokeWidth={1}
              strokeDasharray="3 3"
              opacity={0.7}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
    </LupaTooltip>
  );
}

BacktestEquityChart.displayName = "BacktestEquityChart";
