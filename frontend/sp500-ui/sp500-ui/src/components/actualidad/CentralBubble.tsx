"use client";

import { Bubble, LupaTooltip } from "@/components/common";
import { Sparkline } from "./Sparkline";
import { useTranslations } from "next-intl";

interface CentralBubbleProps {
  ticker: string;
  price: number;
  dayChange: number;
  series: number[];
  diameter: number;
}

export function CentralBubble({
  ticker,
  price,
  dayChange,
  series,
  diameter,
}: CentralBubbleProps) {
  const t = useTranslations("actualidad");
  const tLupa = useTranslations("lupa.actualidad");
  const positive = dayChange >= 0;

  return (
    <LupaTooltip explanation={tLupa("central")}>
      <Bubble size="xl" style={{ width: diameter, height: diameter }}>
        <div className="relative w-full h-full flex items-center justify-center">
          {/* Sparkline watermark */}
          <div
            className="absolute inset-x-0"
            style={{ top: "55%", height: 80, opacity: 0.18, pointerEvents: "none" }}
            aria-hidden="true"
          >
            <Sparkline
              series={series}
              color={positive ? "var(--success)" : "var(--danger)"}
            />
          </div>

          <div className="relative z-10 text-center">
            <p className="font-display text-xs uppercase tracking-widest text-[var(--text-muted)] mb-0.5">
              {ticker}
            </p>
            <p
              className="font-mono font-semibold text-[var(--text-primary)]"
              style={{ fontSize: "2rem", lineHeight: 1 }}
            >
              {price.toFixed(2)}
            </p>
            <p
              className="font-mono text-sm mt-0.5"
              style={{ color: positive ? "var(--success)" : "var(--danger)" }}
            >
              {positive ? "+" : ""}
              {dayChange.toFixed(2)}%
            </p>
            <p className="text-[10px] text-[var(--text-muted)] mt-1 uppercase tracking-wider">
              {t("central.todayChange")}
            </p>
          </div>
        </div>
      </Bubble>
    </LupaTooltip>
  );
}

CentralBubble.displayName = "CentralBubble";
