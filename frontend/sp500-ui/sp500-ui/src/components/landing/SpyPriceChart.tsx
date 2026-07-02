"use client";

import { useMemo } from "react";
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
} from "recharts";
import { usePrices } from "@/lib/api/hooks";
import type { PriceBar } from "@/lib/api/types";

const ONE_YEAR_AGO = (() => {
  const d = new Date();
  d.setFullYear(d.getFullYear() - 1);
  return d.toISOString().slice(0, 10);
})();

const TODAY = new Date().toISOString().slice(0, 10);

interface ChartPoint {
  date: string;
  price: number;
}

function toChartPoints(bars: PriceBar[]): ChartPoint[] {
  return bars.map((b) => ({ date: b.date.slice(0, 10), price: b.adj_close }));
}

interface CustomTooltipProps {
  active?: boolean;
  payload?: { value: number }[];
  label?: string;
}

function CustomTooltip({ active, payload, label }: CustomTooltipProps) {
  if (!active || !payload?.length) return null;
  return (
    <div
      style={{
        background: "var(--card)",
        border: "1px solid var(--border)",
        borderRadius: 8,
        padding: "8px 12px",
        fontSize: 13,
      }}
    >
      <p style={{ color: "var(--muted-foreground)", marginBottom: 2 }}>
        {label}
      </p>
      <p style={{ color: "var(--primary)", fontWeight: 600 }}>
        ${payload[0].value.toFixed(2)}
      </p>
    </div>
  );
}

export function SpyPriceChart() {
  const { data, isLoading, isError } = usePrices({
    ticker: "SPY",
    start: ONE_YEAR_AGO,
    end: TODAY,
    granularity: "daily",
  });

  const points = useMemo(
    () => (data?.bars ? toChartPoints(data.bars) : []),
    [data]
  );

  const tickEvery = Math.max(1, Math.floor(points.length / 6));
  const ticks = points
    .filter((_, i) => i % tickEvery === 0)
    .map((p) => p.date);

  if (isLoading) {
    return (
      <div
        style={{
          height: 280,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          color: "var(--muted-foreground)",
          fontSize: 14,
        }}
      >
        Cargando SPY…
      </div>
    );
  }

  if (isError || !points.length) {
    return (
      <div
        style={{
          height: 280,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          color: "var(--muted-foreground)",
          fontSize: 14,
        }}
      >
        No hay datos disponibles
      </div>
    );
  }

  return (
    <div style={{ width: "100%", height: 280 }}>
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart
          data={points}
          margin={{ top: 8, right: 8, left: 0, bottom: 0 }}
        >
          <defs>
            <linearGradient id="spyGradient" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%"  stopColor="var(--accent)" stopOpacity={0.25} />
              <stop offset="95%" stopColor="var(--accent)" stopOpacity={0.01} />
            </linearGradient>
          </defs>
          <CartesianGrid
            strokeDasharray="3 3"
            stroke="var(--border)"
            vertical={false}
            opacity={0.35}
          />
          <XAxis
            dataKey="date"
            ticks={ticks}
            tick={{ fontSize: 11, fill: "var(--text-muted)" }}
            axisLine={false}
            tickLine={false}
          />
          <YAxis
            domain={["auto", "auto"]}
            tick={{ fontSize: 11, fill: "var(--text-muted)" }}
            axisLine={false}
            tickLine={false}
            width={52}
            tickFormatter={(v: number) => `$${v.toFixed(0)}`}
          />
          <Tooltip content={<CustomTooltip />} />
          <Area
            type="monotone"
            dataKey="price"
            stroke="var(--accent)"
            strokeWidth={2.5}
            fill="url(#spyGradient)"
            dot={false}
            isAnimationActive={false}
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
