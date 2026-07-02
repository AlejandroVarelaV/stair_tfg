"use client";

import { type ReactNode } from "react";
import { clsx } from "clsx";

interface Props {
  title: string;
  subtitle?: string;
  icon?: ReactNode;
  accent?: "data" | "model" | "train";
  children: ReactNode;
}

const ACCENT_COLORS: Record<string, string> = {
  data: "var(--accent)",
  model: "#8b5cf6",
  train: "#f59e0b",
};

export function PipelinePiece({
  title,
  subtitle,
  icon,
  accent = "data",
  children,
}: Props) {
  const color = ACCENT_COLORS[accent];

  return (
    <article
      className={clsx(
        "relative bg-[var(--bg-card)] rounded-xl p-5 lg:p-6",
        "border-2 shadow-md transition-shadow hover:shadow-lg",
        "min-h-[260px] flex flex-col"
      )}
      style={{ borderColor: color }}
    >
      {/* Puzzle nub right */}
      <span
        className="hidden lg:block absolute top-1/2 -right-3 w-6 h-6 rounded-full pointer-events-none z-10"
        style={{
          background: "var(--bg-card)",
          border: `2px solid ${color}`,
          transform: "translateY(-50%)",
        }}
        aria-hidden="true"
      />
      {/* Puzzle nub left (half) */}
      <span
        className="hidden lg:block absolute top-1/2 -left-3 w-6 h-6 rounded-full pointer-events-none z-10"
        style={{
          background: "var(--bg-card)",
          border: `2px solid ${color}`,
          transform: "translateY(-50%)",
          clipPath: "inset(0 50% 0 0)",
        }}
        aria-hidden="true"
      />

      <header className="flex items-start gap-3 mb-4">
        {icon && (
          <span
            className="shrink-0 w-9 h-9 rounded-lg flex items-center justify-center"
            style={{ background: `${color}1a`, color }}
            aria-hidden="true"
          >
            {icon}
          </span>
        )}
        <div className="flex-1 min-w-0">
          <h3 className="font-display text-lg font-bold text-[var(--text-primary)] leading-tight">
            {title}
          </h3>
          {subtitle && (
            <p className="text-xs text-[var(--text-muted)] mt-0.5">{subtitle}</p>
          )}
        </div>
      </header>

      <div className="flex-1 flex flex-col gap-3">{children}</div>
    </article>
  );
}

PipelinePiece.displayName = "PipelinePiece";
