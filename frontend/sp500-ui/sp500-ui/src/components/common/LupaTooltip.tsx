"use client";

import { type ReactNode } from "react";
import * as Tooltip from "@radix-ui/react-tooltip";
import { useAppStore } from "@/lib/theme/store";
import { LUPA_REFS } from "@/lib/lupaRefs";

interface LupaTooltipProps {
  explanation: string;
  refKey?: string;
  children: ReactNode;
  /** Ignora el toggle global "lupa" — para avisos funcionales que deben verse siempre (p.ej. modelo degenerado). */
  alwaysVisible?: boolean;
}

export function LupaTooltip({ explanation, refKey, children, alwaysVisible = false }: LupaTooltipProps) {
  const lupaOn = useAppStore((s) => s.lupaOn);

  if (!lupaOn && !alwaysVisible) return <>{children}</>;

  return (
    <Tooltip.Provider delayDuration={200}>
      <Tooltip.Root>
        <Tooltip.Trigger asChild>{children}</Tooltip.Trigger>
        <Tooltip.Portal>
          <Tooltip.Content
            role="tooltip"
            sideOffset={6}
            className="z-50 max-w-xs px-3 py-2 rounded-md text-xs leading-relaxed font-ui animate-in fade-in-0 zoom-in-95"
            style={{
              background: "var(--bg-card)",
              border: "1px solid var(--accent)",
              color: "var(--text-primary)",
              boxShadow: "0 4px 20px rgba(0,0,0,0.3)",
            }}
          >
            {explanation}
            {refKey && LUPA_REFS[refKey] && (
              <a
                href={LUPA_REFS[refKey].url}
                target="_blank"
                rel="noopener noreferrer"
                onClick={(e) => e.stopPropagation()}
                className="block mt-2 text-[var(--accent)] hover:underline text-[10px] font-ui"
              >
                ↗ {LUPA_REFS[refKey].short}
              </a>
            )}
            <Tooltip.Arrow
              style={{ fill: "var(--bg-card)" }}
            />
          </Tooltip.Content>
        </Tooltip.Portal>
      </Tooltip.Root>
    </Tooltip.Provider>
  );
}

LupaTooltip.displayName = "LupaTooltip";
