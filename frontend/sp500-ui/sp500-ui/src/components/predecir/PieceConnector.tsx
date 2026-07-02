"use client";

import { ArrowRight, ArrowDown } from "lucide-react";

export function PieceConnector() {
  return (
    <>
      <div
        className="hidden lg:flex items-center justify-center w-10 shrink-0"
        aria-hidden="true"
      >
        <ArrowRight size={28} className="text-[var(--text-muted)]" />
      </div>
      <div
        className="flex lg:hidden items-center justify-center h-8"
        aria-hidden="true"
      >
        <ArrowDown size={24} className="text-[var(--text-muted)]" />
      </div>
    </>
  );
}

PieceConnector.displayName = "PieceConnector";
