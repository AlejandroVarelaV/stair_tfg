"use client";

/**
 * OptunaConvergenceChart — gráfico de convergencia del optimizador bayesiano.
 *
 * Muestra dos series:
 *   - Scatter gris: valor de Sharpe de cada trial individual (null = podado).
 *   - Línea verde: mejor Sharpe acumulado hasta ese trial (monótonamente ascendente).
 *
 * Solo se renderiza con ≥3 trials (menos puntos no son interpretables).
 *
 * Referencia académica:
 *   Bergstra, J., Bardenet, R., Bengio, Y., & Kégl, B. (2011).
 *   "Algorithms for Hyper-Parameter Optimization."
 *   Advances in Neural Information Processing Systems, 24.
 */

import {
  ComposedChart,
  Scatter,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  ReferenceLine,
} from "recharts";
import type { StudyTrialItem } from "@/lib/api/types";

interface Props {
  trials:    StudyTrialItem[];
  studyName: string;
}

interface ChartPoint {
  trial:      number;
  sharpe:     number | null;
  best:       number | null;
  state:      string;
}

const GREEN  = "#10b981";
const GREY   = "#9ca3af";
const AMBER  = "#f59e0b";
const MUTED  = "var(--text-muted)";

function buildPoints(trials: StudyTrialItem[]): ChartPoint[] {
  return trials.map((t) => ({
    trial:  t.number,
    sharpe: t.value,
    best:   t.best_so_far,
    state:  t.state,
  }));
}

function CustomDot(props: {
  cx?: number; cy?: number; payload?: ChartPoint;
}) {
  const { cx, cy, payload } = props;
  if (cx == null || cy == null || payload == null) return null;
  const isPruned = payload.state === "PRUNED" || payload.sharpe == null;
  return (
    <circle
      cx={cx}
      cy={cy}
      r={3}
      fill={isPruned ? AMBER : GREY}
      fillOpacity={isPruned ? 0.6 : 0.8}
      stroke="none"
    />
  );
}

function CustomTooltip({ active, payload }: { active?: boolean; payload?: { payload: ChartPoint }[] }) {
  if (!active || !payload?.length) return null;
  const d = payload[0].payload;
  return (
    <div
      className="rounded-lg border px-3 py-2 text-xs shadow-md"
      style={{ background: "var(--bg-card)", borderColor: "var(--border)", color: "var(--text-primary)" }}
    >
      <p className="font-bold mb-1">Trial #{d.trial}</p>
      {d.state === "PRUNED" || d.sharpe == null ? (
        <p style={{ color: AMBER }}>Podado (PRUNED)</p>
      ) : (
        <p>Sharpe: <span className="font-mono">{d.sharpe.toFixed(4)}</span></p>
      )}
      {d.best != null && (
        <p style={{ color: GREEN }}>Mejor acumulado: <span className="font-mono">{d.best.toFixed(4)}</span></p>
      )}
    </div>
  );
}

export function OptunaConvergenceChart({ trials, studyName }: Props) {
  if (trials.length < 3) return null;

  const points = buildPoints(trials);
  const bestFinal = trials.findLast((t) => t.best_so_far != null)?.best_so_far ?? null;

  return (
    <div className="space-y-3">
      <ResponsiveContainer width="100%" height={220}>
        <ComposedChart data={points} margin={{ top: 8, right: 16, bottom: 8, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" opacity={0.5} />
          <XAxis
            dataKey="trial"
            type="number"
            domain={["dataMin", "dataMax"]}
            tick={{ fontSize: 10, fill: MUTED as string }}
            label={{ value: "Trial", position: "insideBottomRight", offset: -4, fontSize: 10, fill: MUTED as string }}
          />
          <YAxis
            tick={{ fontSize: 10, fill: MUTED as string }}
            label={{ value: "Sharpe OOS", angle: -90, position: "insideLeft", fontSize: 10, fill: MUTED as string }}
            width={52}
          />
          {/* Zero reference line */}
          <ReferenceLine y={0} stroke={GREY} strokeDasharray="4 2" opacity={0.5} />
          <Tooltip content={<CustomTooltip />} />
          <Legend
            iconSize={10}
            wrapperStyle={{ fontSize: "10px", color: MUTED as string }}
          />
          {/* Individual trial values as scatter */}
          <Scatter
            name="Trial individual"
            dataKey="sharpe"
            fill={GREY}
            shape={<CustomDot />}
            legendType="circle"
          />
          {/* Best-so-far monotonic line */}
          <Line
            name="Mejor acumulado"
            dataKey="best"
            type="monotone"
            stroke={GREEN}
            strokeWidth={2}
            dot={false}
            connectNulls
            legendType="line"
          />
        </ComposedChart>
      </ResponsiveContainer>

      {/* Academic footer */}
      <p className="text-[10px] leading-relaxed" style={{ color: MUTED as string }}>
        Convergencia del optimizador bayesiano TPE. La línea verde monótonamente ascendente
        representa el mejor Sharpe OOS encontrado hasta cada trial. Un aplanamiento al final indica
        convergencia; oscilación constante sugiere que más trials podrían mejorar el resultado.{" "}
        <span className="italic">
          Bergstra et al. (2011), &ldquo;Algorithms for Hyper-Parameter Optimization&rdquo;.
        </span>
      </p>
    </div>
  );
}

OptunaConvergenceChart.displayName = "OptunaConvergenceChart";
