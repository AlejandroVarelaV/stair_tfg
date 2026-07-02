"use client";

import { useTranslations } from "next-intl";
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";
import type { EquityPoint } from "@/lib/api/types";
import { LupaTooltip } from "@/components/common/LupaTooltip";

interface DrawdownPoint {
  date: string;
  drawdown: number;
}

function calcDrawdown(curve: EquityPoint[]): DrawdownPoint[] {
  let peak = curve[0].portfolio_value;
  return curve.map((p) => {
    if (p.portfolio_value > peak) peak = p.portfolio_value;
    return {
      date: formatDate(p.date),
      drawdown: (p.portfolio_value - peak) / peak,
    };
  });
}

function formatDate(dateStr: string): string {
  const d = new Date(dateStr);
  return d.toLocaleDateString("es-ES", { month: "short", year: "2-digit" });
}

function formatPct(value: number): string {
  return (value * 100).toFixed(2) + "%";
}

interface CustomTooltipProps {
  active?: boolean;
  payload?: Array<{ value: number }>;
  label?: string;
}

function CustomTooltip({ active, payload, label }: CustomTooltipProps) {
  if (!active || !payload?.length) return null;
  return (
    <div
      className="px-3 py-2 rounded-md text-xs font-ui space-y-0.5 shadow-lg"
      style={{
        background: "var(--bg-card)",
        border: "1px solid var(--border)",
        color: "var(--text-primary)",
      }}
    >
      <p className="font-semibold text-[var(--text-muted)]">{label}</p>
      <p className="text-red-400">Drawdown: {formatPct(payload[0].value)}</p>
    </div>
  );
}

interface Props {
  curve: EquityPoint[];
}

export function BacktestDrawdownChart({ curve }: Props) {
  const t  = useTranslations("simulacion.chart");
  const tT = useTranslations("simulacion.tooltips");
  const data = calcDrawdown(curve);
  const step = Math.max(1, Math.floor(data.length / 6));

  return (
    <LupaTooltip explanation={tT("drawdownChart")} refKey="drawdown">
    <div className="space-y-2">
      <p className="text-xs font-ui font-semibold text-[var(--text-muted)] uppercase tracking-wider">
        {t("drawdownTitle")}
      </p>
      <ResponsiveContainer width="100%" height={180}>
        <AreaChart data={data} margin={{ top: 4, right: 30, bottom: 4, left: 8 }}>
          <defs>
            <linearGradient id="drawdownGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%"  stopColor="rgb(239 68 68)" stopOpacity={0.4} />
              <stop offset="95%" stopColor="rgb(239 68 68)" stopOpacity={0.05} />
            </linearGradient>
          </defs>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" opacity={0.5} />
          <XAxis
            dataKey="date"
            tick={{ fontSize: 10, fill: "var(--text-muted)", fontFamily: "var(--font-ui)" }}
            tickLine={false}
            axisLine={{ stroke: "var(--border)" }}
            interval={step - 1}
          />
          <YAxis
            tickFormatter={(v: number) => formatPct(v)}
            tick={{ fontSize: 10, fill: "var(--text-muted)", fontFamily: "var(--font-ui)" }}
            tickLine={false}
            axisLine={false}
            width={60}
          />
          <Tooltip content={<CustomTooltip />} cursor={{ stroke: "rgb(239 68 68)", strokeWidth: 1, strokeDasharray: "4 2" }} />
          <Area
            type="monotone"
            dataKey="drawdown"
            stroke="rgb(239 68 68)"
            strokeWidth={1.5}
            fill="url(#drawdownGrad)"
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
    </LupaTooltip>
  );
}

BacktestDrawdownChart.displayName = "BacktestDrawdownChart";
