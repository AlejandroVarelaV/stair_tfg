"use client";

import { useMemo } from "react";
import { useTranslations } from "next-intl";
import {
  ComposedChart,
  Area,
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

type Granularity = "daily" | "weekly" | "monthly";

interface Props {
  forwardData: ForwardPredictionResponse | null;
  isLoading: boolean;
  isError: boolean;
  /** RMSE out-of-sample del modelo en su horizonte, en unidades de log-retorno. null = sin banda. */
  rmse: number | null;
}

interface ChartPoint {
  /** Epoch ms (UTC) — eje X numérico para que la distancia al punto refleje el horizonte real. */
  t: number;
  historical?: number;
  forecast?: number;
  point?: number;
  band1?: [number, number];
  band2?: [number, number];
}

const FORECAST_COLOR = "#f59e0b";

function isoToMs(iso: string): number {
  const [y, m, d] = iso.slice(0, 10).split("-").map(Number);
  return Date.UTC(y, m - 1, d);
}

function msToIso(ms: number): string {
  return new Date(ms).toISOString().slice(0, 10);
}

/**
 * Fecha objetivo = última barra + h periodos de la granularidad. Se calcula
 * aquí y no se usa steps[0].target_date porque el backend lo fija como
 * hoy + h días hábiles sea cual sea la granularidad (en semanal h=5 son cinco
 * semanas, no cinco días) y parte de hoy, no de la barra cuyas features usó
 * el modelo. En diaria se saltan fines de semana pero no festivos: es una
 * aproximación de a lo sumo un par de días.
 */
function addPeriods(fromMs: number, h: number, granularity: Granularity): number {
  const d = new Date(fromMs);
  if (granularity === "weekly") {
    d.setUTCDate(d.getUTCDate() + 7 * h);
  } else if (granularity === "monthly") {
    d.setUTCMonth(d.getUTCMonth() + h);
  } else {
    let left = h;
    while (left > 0) {
      d.setUTCDate(d.getUTCDate() + 1);
      const wd = d.getUTCDay();
      if (wd !== 0 && wd !== 6) left--;
    }
  }
  return d.getTime();
}

export function ForwardChart({ forwardData, isLoading, isError, rmse }: Props) {
  const t = useTranslations("predecir.chart");

  const granularity = (forwardData?.granularity ?? "daily") as Granularity;
  const window60 = useMemo(() => tradingDaysWindowISO(60), []);
  const prices = usePrices({
    ticker: forwardData?.ticker ?? "SPY",
    granularity,
    start: window60.start,
    end: window60.end,
  });

  const hasBand = rmse != null && Number.isFinite(rmse) && rmse > 0;

  const { chartData, lastDate, targetDate } = useMemo(() => {
    const bars = [...(prices.data?.bars ?? [])].sort((a, b) =>
      a.date.localeCompare(b.date),
    );
    const lastBar = bars[bars.length - 1];
    const historical: ChartPoint[] = bars.map((b) => ({
      t: isoToMs(b.date),
      historical: b.close,
    }));

    const step = forwardData?.steps[0];
    if (!forwardData || !lastBar || !step) {
      return { chartData: historical, lastDate: null, targetDate: null };
    }

    // ── De log-retorno a precio ────────────────────────────────────────
    // El modelo de horizonte h predice r̂ = log(P_{t+h} / P_t), el log-retorno
    // ACUMULADO de los próximos h periodos (target de _build_target en
    // ml_contract.py). Con n_steps=1, cumulative_return == predicted_return == r̂.
    // Deshaciendo el logaritmo desde el último cierre P_t:
    //     P̂_{t+h} = P_t · exp(r̂)
    // El RMSE OOS del mismo modelo está en las mismas unidades (log-retorno a
    // h periodos), así que la banda de ±k·RMSE se construye en el espacio log
    // y se transforma igual:
    //     [P_t · exp(r̂ − k·RMSE),  P_t · exp(r̂ + k·RMSE)]
    // En precio la banda queda asimétrica (más ancha por arriba), que es lo
    // correcto: un error simétrico en log no lo es en precio. Sumar ±k·RMSE
    // directamente al precio mezclaría unidades.
    const p0 = lastBar.close;
    const r = step.cumulative_return;
    const pHat = p0 * Math.exp(r);
    const band = (k: number): [number, number] => [
      p0 * Math.exp(r - k * (rmse as number)),
      p0 * Math.exp(r + k * (rmse as number)),
    ];

    const lastT = isoToMs(lastBar.date);
    const targetT = addPeriods(lastT, forwardData.horizon, granularity);

    // El sombreado nace con anchura cero en el último cierre (precio conocido)
    // y se abre hasta el punto predicho. Solo el extremo derecho sale del
    // modelo; el interior es interpolación visual, no una predicción por día.
    const anchor: ChartPoint = {
      t: lastT,
      historical: p0,
      forecast: p0,
      ...(hasBand ? { band1: [p0, p0], band2: [p0, p0] } : {}),
    };
    const target: ChartPoint = {
      t: targetT,
      forecast: pHat,
      point: pHat,
      ...(hasBand ? { band1: band(1), band2: band(2) } : {}),
    };

    return {
      chartData: [...historical.slice(0, -1), anchor, target],
      lastDate: lastBar.date,
      targetDate: msToIso(targetT),
    };
  }, [prices.data, forwardData, granularity, rmse, hasBand]);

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

  const fmt = (v: number | [number, number]) =>
    Array.isArray(v) ? `${v[0].toFixed(2)} – ${v[1].toFixed(2)}` : v?.toFixed(2);

  return (
    <Card padding="md">
      <div className="mb-3 space-y-0.5">
        <p className="text-xs uppercase tracking-widest text-[var(--text-muted)] font-display font-semibold">
          {t("title")}
        </p>
        {forwardData && lastDate && targetDate && (
          <p className="text-[11px] text-[var(--text-muted)]">
            {t(`pointNote.${granularity}`, {
              h: forwardData.horizon,
              from: lastDate,
              to: targetDate,
            })}
          </p>
        )}
        {forwardData && (
          <p className="text-[11px] text-[var(--text-muted)] italic">
            {hasBand ? t("bandNote") : t("noBand")}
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
              dataKey="t"
              type="number"
              scale="time"
              domain={["dataMin", "dataMax"]}
              tickFormatter={msToIso}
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
              labelFormatter={(v: number) => msToIso(v)}
              formatter={fmt}
            />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            {hasBand && (
              <Area
                name={t("band2")}
                dataKey="band2"
                stroke="none"
                fill={FORECAST_COLOR}
                fillOpacity={0.12}
                isAnimationActive={false}
              />
            )}
            {hasBand && (
              <Area
                name={t("band1")}
                dataKey="band1"
                stroke="none"
                fill={FORECAST_COLOR}
                fillOpacity={0.25}
                isAnimationActive={false}
              />
            )}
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
              type="linear"
              dataKey="forecast"
              stroke={FORECAST_COLOR}
              strokeWidth={1.5}
              strokeDasharray="6 4"
              dot={false}
              legendType="none"
              tooltipType="none"
              isAnimationActive={false}
            />
            <Line
              name={t("forecast")}
              dataKey="point"
              stroke="none"
              dot={{ r: 5, fill: FORECAST_COLOR, stroke: FORECAST_COLOR }}
              activeDot={{ r: 6 }}
              isAnimationActive={false}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </Card>
  );
}

ForwardChart.displayName = "ForwardChart";
