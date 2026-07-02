"use client";

import { type ReactNode, forwardRef } from "react";
import { clsx } from "clsx";

export type BubbleSize = "sm" | "md" | "lg" | "xl";

interface BubbleProps extends React.HTMLAttributes<HTMLDivElement> {
  size?: BubbleSize;
  children: ReactNode;
}

const sizes: Record<BubbleSize, number> = {
  sm: 100,
  md: 130,
  lg: 200,
  xl: 220,
};

export const Bubble = forwardRef<HTMLDivElement, BubbleProps>(
  ({ size = "md", className, style: styleProp, children, ...rest }, ref) => {
    const diameter = sizes[size];

    return (
      <div
        ref={ref}
        className={clsx(
          "relative rounded-full flex items-center justify-center",
          "transition-transform duration-200 hover:-translate-y-1",
          "group",
          className
        )}
        style={{
          width: styleProp?.width ?? diameter,
          height: styleProp?.height ?? diameter,
          background: `
            radial-gradient(
              circle at 32% 28%,
              rgba(255, 255, 255, 0.22) 0%,
              rgba(255, 255, 255, 0.08) 22%,
              rgba(255, 255, 255, 0.02) 50%,
              rgba(0, 0, 0, 0.18) 100%
            )
          `,
          boxShadow: `
            inset 2px 4px 14px rgba(255, 255, 255, 0.25),
            inset -4px -8px 24px rgba(0, 0, 0, 0.22),
            inset 0 0 30px var(--accent-soft),
            0 12px 40px rgba(0, 0, 0, 0.35),
            0 0 0 1px rgba(255, 255, 255, 0.08)
          `,
          backdropFilter: "blur(2px)",
          WebkitBackdropFilter: "blur(2px)",
        }}
        {...rest}
      >
        {/* Highlight superior-izquierdo — reflejo de ventana */}
        <div
          aria-hidden="true"
          className="absolute pointer-events-none rounded-full"
          style={{
            top: "8%",
            left: "18%",
            width: "38%",
            height: "28%",
            background:
              "radial-gradient(ellipse, rgba(255,255,255,0.45) 0%, rgba(255,255,255,0.1) 50%, transparent 75%)",
            filter: "blur(6px)",
          }}
        />

        {/* Reflejo pequeño inferior-derecho */}
        <div
          aria-hidden="true"
          className="absolute pointer-events-none rounded-full"
          style={{
            bottom: "14%",
            right: "20%",
            width: "18%",
            height: "12%",
            background:
              "radial-gradient(ellipse, rgba(255,255,255,0.25) 0%, transparent 70%)",
            filter: "blur(4px)",
          }}
        />

        {/* Halo de acento al hover */}
        <div
          aria-hidden="true"
          className="absolute inset-0 rounded-full opacity-0 group-hover:opacity-100 transition-opacity duration-300 pointer-events-none"
          style={{ boxShadow: "0 0 24px 4px var(--accent-soft)" }}
        />

        {/* Contenido — fuera de cualquier filtro, nítido */}
        <div
          className="relative z-10 text-center px-6"
          style={{ maxWidth: "85%" }}
        >
          {children}
        </div>
      </div>
    );
  }
);

Bubble.displayName = "Bubble";
