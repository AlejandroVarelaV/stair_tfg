"use client";

import { Card, LupaTooltip } from "@/components/common";

interface Props {
  label: string;
  value: string;
  explanation: string;
  color?: string;
  className?: string;
}

/** Casilla de métrica OOS con tooltip de lupa. Compartida por PredictResults y PredictionResults. */
export function MetricTile({ label, value, explanation, color, className }: Props) {
  return (
    <LupaTooltip explanation={explanation}>
      <Card padding="md" className={className}>
        <p className="text-[11px] uppercase tracking-widest text-[var(--text-muted)] mb-1 font-display font-semibold">
          {label}
        </p>
        <p
          className="font-mono text-2xl font-semibold"
          style={{ color: color ?? "var(--text-primary)" }}
        >
          {value}
        </p>
      </Card>
    </LupaTooltip>
  );
}

MetricTile.displayName = "MetricTile";
