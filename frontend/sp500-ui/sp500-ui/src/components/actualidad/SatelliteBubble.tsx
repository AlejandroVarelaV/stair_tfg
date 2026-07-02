"use client";

import { Bubble, LupaTooltip } from "@/components/common";
import { useTranslations } from "next-intl";
import { clsx } from "clsx";

interface SatelliteBubbleProps {
  label: string;
  value: string;
  subValue?: string;
  valueColor?: string;
  tooltipKey: string;
  clickable?: boolean;
  diameter: number;
}

export function SatelliteBubble({
  label,
  value,
  subValue,
  valueColor,
  tooltipKey,
  clickable,
  diameter,
}: SatelliteBubbleProps) {
  const tLupa = useTranslations("lupa.actualidad");

  return (
    <LupaTooltip explanation={tLupa(tooltipKey)}>
      <Bubble
        size="md"
        className={clsx(clickable && "cursor-pointer")}
        style={{ width: diameter, height: diameter }}
      >
        <div
          className="text-center px-2"
          style={{
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "center",
            height: "100%",
            width: "100%",
          }}
        >
          <p className="text-[9px] uppercase tracking-widest text-[var(--text-muted)] mb-1">
            {label}
          </p>
          <p
            className="font-mono font-semibold"
            style={{
              fontSize: "1rem",
              color: valueColor ?? "var(--text-primary)",
              lineHeight: 1.1,
            }}
          >
            {value}
          </p>
          {subValue && (
            <p className="text-[9px] text-[var(--text-muted)] mt-0.5">{subValue}</p>
          )}
        </div>
      </Bubble>
    </LupaTooltip>
  );
}

SatelliteBubble.displayName = "SatelliteBubble";
