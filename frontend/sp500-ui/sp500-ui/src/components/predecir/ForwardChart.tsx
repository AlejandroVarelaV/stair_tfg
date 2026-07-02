"use client";

import { useMemo } from "react";
import { useTranslations } from "next-intl";
import {
  ComposedChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from "recharts";
import { Card, Skeleton, ErrorState } from "@/components/common";
import { usePrices } from "@/lib/api/hooks";
import { tradingDaysWindowISO } from "@/lib/utils/date-window";
import type { ForwardPredictionResponse } from "@/lib/api/types";

interface Props {
  forwardData: ForwardPredictionResponse | null;
  isLoading: boolean;
  isError: boolean;
}

interface ChartPoint {
  date: string;
  historical?: number;
  forecast?: number;
}

export function ForwardChart({ forwardData, isLoading, isError }: Props) {
  const t = useTranslations("predecir.chart");

  const window60 = useMemo(() => tradingDaysWindowISO(60), []);
  const prices = usePrices({
    ticker: forwardData?.ticker ?? "SPY",
    granularity: (forwardData?.granularity ?? "daily") as
      | "daily"
      | "weekly"
      | "monthly",
    start: window60.start,
    end: window60.end,
  });

  const chartData = useMemo<ChartPoint[]>(() => {
    const bars = prices.data?.bars ?? [];
    const sortedBars = [...bars].sort((a, b) =>
      a.date.localeCompare(b.date)
    );
    const lastBar = sortedBars[sortedBars.length - 1];

    const historical: ChartPoint[] = sortedBars.map((b) => ({
      date: b.date,
      historical: b.close,
    }));

    if (!forwardData || !lastBar) return historical;

    const forecast: ChartPoint[] = [
      {
        date: lastBar.date,
        historical: lastBar.close,
        forecast: lastBar.close,
      },
      ...forwardData.steps.map((s) => ({
        date: s.target_date,
        forecast: lastBar.close * Math.exp(s.cumulative_return),
      })),
    ];

    return [...historical.slice(0, -1), ...forecast];
  }, [prices.data, forwardData]);

  if (prices.isError || isError) {
    return (
      <ErrorState
        title={t("errorTitle")}
        description={t("errorDescription")}
      />
    );
  }

  if (prices.isLoading || isLoading) {
    return <Skeleton variant="rect" height={360} />;
  }

  return (
    <Card padding="md">
      <div className="mb-3">
        <p className="text-xs uppercase tracking-widest text-[var(--text-muted)] font-display font-semibold">
          {t("title")}
        </p>
        {forwardData && forwardData.horizon > 1 && (
          <p className="text-[10px] text-[var(--text-muted)] italic mt-0.5">
            {t("horizonNote", { h: forwardData.horizon })}
          </p>
        )}
      </div>
      <div style={{ width: "100%", height: 360 }}>
        <ResponsiveContainer>
          <ComposedChart
            data={chartData}
            margin={{ top: 10, right: 20, left: 0, bottom: 0 }}
          >
            <XAxis
              dataKey="date"
              tick={{ fontSize: 10, fill: "var(--text-muted)" }}
            />
            <YAxis
              tick={{ fontSize: 10, fill: "var(--text-muted)" }}
              domain={["auto", "auto"]}
              tickFormatter={(v: number) => v.toFixed(0)}
            />
            <Tooltip
              contentStyle={{
                background: "var(--bg-card)",
                border: "1px solid var(--border)",
                fontSize: 12,
              }}
              formatter={(v: number) => v?.toFixed(2)}
            />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            <Line
              type="monotone"
              name={t("historical")}
              dataKey="historical"
              stroke="var(--accent)"
              strokeWidth={2}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              name={t("forecast")}
              dataKey="forecast"
              stroke="#f59e0b"
              strokeWidth={2}
              strokeDasharray="6 4"
              dot={{ r: 2 }}
              isAnimationActive={false}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </Card>
  );
}

ForwardChart.displayName = "ForwardChart";
