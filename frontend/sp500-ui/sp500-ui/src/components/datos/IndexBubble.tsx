"use client";

import { useMemo } from "react";
import { Bubble, Skeleton } from "@/components/common";
import { Sparkline } from "@/components/actualidad/Sparkline";
import { usePrices } from "@/lib/api/hooks";
import { tradingDaysWindowISO } from "@/lib/utils/date-window";

interface Props {
  ticker: string;
  displayName: string;
  size: "lg" | "xl";
  /** Señal permanente de "pulsable" — visible también en táctil, sin hover. */
  ctaLabel?: string;
}

export function IndexBubble({ ticker, displayName, size, ctaLabel }: Props) {
  const window22 = useMemo(() => tradingDaysWindowISO(22), []);
  const prices = usePrices({
    ticker,
    granularity: "daily",
    start: window22.start,
    end: window22.end,
  });

  const derived = useMemo(() => {
    const bars = prices.data?.bars ?? [];
    if (bars.length < 2) return null;
    const sorted = [...bars].sort((a, b) => a.date.localeCompare(b.date));
    const last = sorted[sorted.length - 1];
    const prev = sorted[sorted.length - 2];
    const dayChange = ((last.close - prev.close) / prev.close) * 100;
    return {
      price: last.close,
      dayChange,
      series: sorted.map((b) => b.close),
    };
  }, [prices.data]);

  const positive = (derived?.dayChange ?? 0) >= 0;
  const diameter = size === "xl" ? 380 : 300;

  return (
    <Bubble
      size={size === "xl" ? "xl" : "lg"}
      style={{ width: diameter, height: diameter }}
      className="motion-reduce:hover:translate-y-0"
    >
      <div className="relative w-full h-full flex items-center justify-center">
        {/* Sparkline al fondo */}
        {derived && (
          <div
            className="absolute inset-x-0"
            style={{ top: "55%", height: 70, opacity: 0.18, pointerEvents: "none" }}
            aria-hidden="true"
          >
            <Sparkline
              series={derived.series}
              color={positive ? "var(--success)" : "var(--danger)"}
            />
          </div>
        )}

        <div className="relative z-10 text-center px-6">
          <p className="font-display text-xs uppercase tracking-widest text-[var(--text-muted)] mb-1">
            {ticker}
          </p>
          <p className="font-display text-lg font-bold text-[var(--text-primary)] mb-3">
            {displayName}
          </p>

          {prices.isLoading && (
            <div className="space-y-1">
              <Skeleton variant="text" width="60%" className="mx-auto" />
              <Skeleton variant="text" width="40%" className="mx-auto" />
            </div>
          )}

          {derived && (
            <>
              <p
                className="font-mono font-semibold text-[var(--text-primary)]"
                style={{ fontSize: size === "xl" ? "2.6rem" : "2rem", lineHeight: 1 }}
              >
                {derived.price.toFixed(2)}
              </p>
              <p
                className="font-mono mt-1"
                style={{
                  color: positive ? "var(--success)" : "var(--danger)",
                  fontSize: size === "xl" ? "1.05rem" : "0.95rem",
                }}
              >
                {positive ? "+" : ""}
                {derived.dayChange.toFixed(2)}%
              </p>
            </>
          )}

          {prices.isError && (
            <p className="text-xs text-[var(--danger)]">—</p>
          )}

          {ctaLabel && (
            <span
              aria-hidden="true"
              className={
                "mt-4 inline-flex items-center gap-1 rounded-full border px-3 py-1 " +
                "text-[11px] font-display font-semibold uppercase tracking-wider " +
                "border-[var(--accent)] text-[var(--text-primary)] transition-colors duration-200 " +
                "group-hover:bg-[var(--accent)] group-hover:text-[#080c10]"
              }
            >
              {ctaLabel}
              <span className="transition-transform duration-200 group-hover:translate-x-0.5 motion-reduce:transform-none">
                →
              </span>
            </span>
          )}
        </div>
      </div>
    </Bubble>
  );
}

IndexBubble.displayName = "IndexBubble";
