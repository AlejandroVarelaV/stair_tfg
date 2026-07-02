"use client";

import { motion } from "framer-motion";
import { Sun, CloudRain, Cloud } from "lucide-react";
import type { DailyBriefing as DailyBriefingData } from "@/lib/api/types";
import { Skeleton } from "@/components/common";
import { useTranslations } from "next-intl";

interface Props {
  data?: DailyBriefingData;
  isLoading: boolean;
  isError: boolean;
}

export function DailyBriefing({ data, isLoading, isError }: Props) {
  const t = useTranslations("actualidad.briefing");

  if (isLoading) {
    return (
      <div className="rounded-lg p-5 backdrop-blur-md bg-[var(--bg-card)]/40 border border-[var(--border)]">
        <Skeleton variant="text" width="40%" />
        <div className="mt-3 space-y-2">
          <Skeleton variant="text" width="100%" />
          <Skeleton variant="text" width="90%" />
          <Skeleton variant="text" width="70%" />
        </div>
      </div>
    );
  }

  if (isError || !data) {
    return (
      <div className="rounded-lg p-5 backdrop-blur-md bg-[var(--bg-card)]/40 border border-[var(--border)]">
        <p className="font-display text-sm uppercase tracking-widest text-[var(--text-muted)] mb-2">
          {t("title")}
        </p>
        <p className="text-sm text-[var(--text-muted)]">{t("pending")}</p>
      </div>
    );
  }

  const Icon =
    data.sentiment_summary === "positive"
      ? Sun
      : data.sentiment_summary === "negative"
      ? CloudRain
      : Cloud;

  const iconColor =
    data.sentiment_summary === "positive"
      ? "var(--success)"
      : data.sentiment_summary === "negative"
      ? "var(--danger)"
      : "var(--text-muted)";

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4 }}
      className="rounded-lg p-5 backdrop-blur-md bg-[var(--bg-card)]/40 border border-[var(--accent-soft)] shadow-lg"
    >
      <div className="flex items-center gap-2 mb-3">
        <Icon size={18} style={{ color: iconColor }} />
        <p className="font-display text-sm uppercase tracking-widest text-[var(--text-primary)]">
          {t("title")}
        </p>
      </div>
      <p className="font-ui text-sm leading-relaxed text-[var(--text-primary)]">
        {data.text}
      </p>
      {data.highlights && data.highlights.length > 0 && (
        <div className="flex flex-wrap gap-1.5 mt-3">
          {data.highlights.map((h) => (
            <span
              key={h}
              className="text-xs px-2 py-0.5 rounded-full bg-[var(--accent-soft)] text-[var(--accent)]"
            >
              {h}
            </span>
          ))}
        </div>
      )}
    </motion.div>
  );
}

DailyBriefing.displayName = "DailyBriefing";
