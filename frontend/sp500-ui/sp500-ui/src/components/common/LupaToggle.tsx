"use client";

import { Search } from "lucide-react";
import { motion, AnimatePresence } from "framer-motion";
import { useAppStore } from "@/lib/theme/store";
import { useTranslations } from "next-intl";
import { clsx } from "clsx";
import { useState, useEffect } from "react";

export function LupaToggle() {
  const { lupaOn, toggleLupa } = useAppStore();
  const t = useTranslations("lupa");
  const [toastVisible, setToastVisible] = useState(false);

  function handleClick() {
    toggleLupa();
    setToastVisible(true);
  }

  useEffect(() => {
    if (!toastVisible) return;
    const id = setTimeout(() => setToastVisible(false), 2200);
    return () => clearTimeout(id);
  }, [toastVisible]);

  return (
    <>
      <button
        onClick={handleClick}
        aria-label={lupaOn ? t("disable") : t("enable")}
        aria-pressed={lupaOn}
        className={clsx(
          "w-11 h-11 rounded-full flex items-center justify-center",
          "border transition-all duration-150",
          "focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)]",
          lupaOn
            ? "bg-[var(--accent-soft)] border-[var(--accent)] text-[var(--accent)]"
            : "bg-[var(--bg-card)] border-[var(--border)] text-[var(--text-muted)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
        )}
      >
        <Search size={18} />
      </button>

      <AnimatePresence>
        {toastVisible && (
          <motion.div
            key="lupa-toast"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            transition={{ duration: 0.2 }}
            role="status"
            aria-live="polite"
            className={clsx(
              "fixed bottom-6 left-1/2 -translate-x-1/2 z-50",
              "px-4 py-2 rounded-md text-sm font-ui",
              "bg-[var(--bg-card)] border border-[var(--accent)] text-[var(--text-primary)]",
              "shadow-[0_4px_20px_rgba(0,0,0,0.3)]"
            )}
          >
            {lupaOn ? t("enable") : t("disable")}
          </motion.div>
        )}
      </AnimatePresence>
    </>
  );
}

LupaToggle.displayName = "LupaToggle";
