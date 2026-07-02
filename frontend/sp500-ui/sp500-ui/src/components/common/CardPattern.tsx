"use client";

interface CardPatternProps {
  id: string;
}

export function CardPattern({ id }: CardPatternProps) {
  return (
    <svg
      aria-hidden="true"
      className="absolute inset-0 w-full h-full"
      preserveAspectRatio="xMidYMid slice"
    >
      <defs>
        <pattern
          id={`${id}-diamonds`}
          patternUnits="userSpaceOnUse"
          width="22"
          height="22"
        >
          <rect width="22" height="22" fill="var(--card-paper)" />
          <path
            d="M11 2 L20 11 L11 20 L2 11 Z"
            fill="var(--card-ink)"
            fillOpacity="0.85"
          />
          <circle cx="11" cy="11" r="2" fill="var(--card-paper)" />
        </pattern>
        <filter id={`${id}-grain`}>
          <feTurbulence
            type="fractalNoise"
            baseFrequency="0.9"
            numOctaves="2"
            seed="5"
          />
          <feColorMatrix
            values="0 0 0 0 0
                    0 0 0 0 0
                    0 0 0 0 0
                    0 0 0 0.18 0"
          />
        </filter>
      </defs>
      <rect width="100%" height="100%" fill={`url(#${id}-diamonds)`} />
      <rect
        width="100%"
        height="100%"
        filter={`url(#${id}-grain)`}
        style={{ mixBlendMode: "multiply" }}
      />
    </svg>
  );
}
