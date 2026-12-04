"use client";

import { type ReactNode, forwardRef, useId, useState } from "react";
import { clsx } from "clsx";
import { useReducedMotion } from "framer-motion";
import { CardPattern } from "./CardPattern";

interface PlayingCardProps extends React.HTMLAttributes<HTMLDivElement> {
  header?: ReactNode;
  body?: ReactNode;
  footer?: ReactNode;
  showBack?: boolean;
}

export const PlayingCard = forwardRef<HTMLDivElement, PlayingCardProps>(
  ({ header, body, footer, showBack = false, className, ...rest }, ref) => {
    const [hovered, setHovered] = useState(false);
    const reduceMotion = useReducedMotion();
    // useId produce algo como ":r0:" — saneamos los dos puntos para ids SVG válidos
    const reactId = useId().replace(/[:]/g, "c");

    return (
      <div
        ref={ref}
        className={clsx("relative select-none flex flex-col", className)}
        style={{ width: 240, minHeight: 320, perspective: 800 }}
        onMouseEnter={() => setHovered(true)}
        onMouseLeave={() => setHovered(false)}
        {...rest}
      >
        <div
          style={{
            width: "100%",
            flex: 1,
            minHeight: 320,
            transformStyle: "preserve-3d",
            transition: "transform 200ms ease",
            transform: hovered && !reduceMotion
              ? "rotateY(3deg) translateY(-4px)"
              : "rotateY(0deg) translateY(0px)",
          }}
        >
          {showBack ? (
            <CardBack patternId={reactId} />
          ) : (
            <CardFront
              patternId={reactId}
              header={header}
              body={body}
              footer={footer}
            />
          )}
        </div>
      </div>
    );
  }
);

PlayingCard.displayName = "PlayingCard";

function CardFront({
  patternId,
  header,
  body,
  footer,
}: {
  patternId: string;
  header?: ReactNode;
  body?: ReactNode;
  footer?: ReactNode;
}) {
  return (
    <div
      className="relative flex-1 flex flex-col rounded-[14px] overflow-hidden"
      style={{
        minHeight: 320,
        background: "rgba(245, 241, 232, 0.92)",
        border: "2px solid var(--card-frame)",
        boxShadow:
          "0 4px 20px rgba(0,0,0,0.18), inset 0 1px 0 rgba(255,255,255,0.4)",
        backdropFilter: "blur(2px)",
        WebkitBackdropFilter: "blur(2px)",
      }}
    >
      {/* Patrón atenuado en el fondo del anverso */}
      <div className="absolute inset-0 opacity-[0.10] pointer-events-none">
        <CardPattern id={patternId} />
      </div>

      {/* Marcas de esquina */}
      <CornerMark position="tl" />
      <CornerMark position="tr" />
      <CornerMark position="bl" />
      <CornerMark position="br" />

      {/* Contenido sobre papel — siempre texto oscuro */}
      <div className="relative z-10 flex flex-col flex-1">
        {header && (
          <div
            className="px-5 pt-5 pb-3 border-b shrink-0"
            style={{ borderColor: "var(--card-frame)", color: "#1a1a1a" }}
          >
            {header}
          </div>
        )}
        <div
          className="flex-1 px-5 py-4"
          style={{ color: "#1a1a1a" }}
        >
          {body}
        </div>
        {footer && (
          <div
            className="px-5 pb-5 pt-3 border-t shrink-0"
            style={{ borderColor: "var(--card-frame)", color: "#1a1a1a" }}
          >
            {footer}
          </div>
        )}
      </div>
    </div>
  );
}

function CardBack({ patternId }: { patternId: string }) {
  return (
    <div
      className="absolute inset-0 rounded-[14px] overflow-hidden"
      style={{
        background: "rgba(245, 241, 232, 0.92)",
        border: "2px solid var(--card-frame)",
        boxShadow:
          "0 4px 20px rgba(0,0,0,0.18), inset 0 1px 0 rgba(255,255,255,0.4)",
        backdropFilter: "blur(2px)",
        WebkitBackdropFilter: "blur(2px)",
      }}
    >
      {/* Patrón a tope en el reverso */}
      <CardPattern id={patternId} />

      {/* Cartucho central con monograma */}
      <div className="absolute inset-0 flex items-center justify-center">
        <div
          className="w-24 h-24 rounded-full flex items-center justify-center"
          style={{
            background: "rgba(245, 241, 232, 0.95)",
            border: "2px solid var(--card-frame)",
            boxShadow:
              "0 0 0 4px var(--card-paper), inset 0 0 0 4px var(--card-paper)",
          }}
        >
          <span
            className="font-display font-extrabold"
            style={{
              fontSize: "2.6rem",
              color: "var(--card-ink)",
              letterSpacing: "0.02em",
            }}
            aria-hidden="true"
          >
            S
          </span>
        </div>
      </div>
    </div>
  );
}

function CornerMark({
  position,
}: {
  position: "tl" | "tr" | "bl" | "br";
}) {
  const pos: Record<typeof position, React.CSSProperties> = {
    tl: { top: 10, left: 10 },
    tr: { top: 10, right: 10 },
    bl: { bottom: 10, left: 10 },
    br: { bottom: 10, right: 10 },
  };
  return (
    <div
      aria-hidden="true"
      className="absolute w-2 h-2 rotate-45 pointer-events-none"
      style={{ ...pos[position], background: "var(--card-frame)", opacity: 0.8 }}
    />
  );
}
