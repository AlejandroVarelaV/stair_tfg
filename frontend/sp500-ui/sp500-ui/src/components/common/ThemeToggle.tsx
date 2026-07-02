"use client";

import { motion, AnimatePresence } from "framer-motion";
import { Sun, Moon } from "lucide-react";
import { useAppStore } from "@/lib/theme/store";
import { useTranslations } from "next-intl";
import { clsx } from "clsx";

export function ThemeToggle() {
  const { theme, toggleTheme } = useAppStore();
  const t = useTranslations("theme");
  const isDark = theme === "dark";

  return (
    <button
      onClick={toggleTheme}
      aria-label={isDark ? t("switchToLight") : t("switchToDark")}
      className={clsx(
        "w-11 h-11 rounded-full flex items-center justify-center",
        "border border-[var(--border)] bg-[var(--bg-card)]",
        "hover:bg-[var(--bg-card-hover)] hover:border-[var(--accent)]",
        "transition-colors duration-150",
        "focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
      )}
    >
      <AnimatePresence mode="wait" initial={false}>
        <motion.span
          key={theme}
          initial={{ opacity: 0, rotate: -30 }}
          animate={{ opacity: 1, rotate: 0 }}
          exit={{ opacity: 0, rotate: 30 }}
          transition={{ duration: 0.18 }}
          className="flex items-center justify-center"
        >
          {isDark ? (
            <Sun size={18} className="text-[var(--warn)]" />
          ) : (
            <Moon size={18} className="text-[var(--info)]" />
          )}
        </motion.span>
      </AnimatePresence>
    </button>
  );
}

ThemeToggle.displayName = "ThemeToggle";
