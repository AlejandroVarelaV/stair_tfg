"use client";

import { ThemeToggle } from "@/components/common/ThemeToggle";
import { LanguageToggle } from "@/components/common/LanguageToggle";

export function FloatingToggles() {
  return (
    <div className="fixed top-6 right-6 z-50 flex items-center gap-3">
      <LanguageToggle />
      <ThemeToggle />
    </div>
  );
}

FloatingToggles.displayName = "FloatingToggles";
