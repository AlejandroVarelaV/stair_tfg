"use client";

import type { NewsItem } from "@/lib/api/types";
import { useFormatter } from "next-intl";

interface Props {
  item: NewsItem;
}

const dotColor: Record<NewsItem["sentiment_label"], string> = {
  positive: "var(--success)",
  neutral: "var(--text-muted)",
  negative: "var(--danger)",
};

export function NewsCard({ item }: Props) {
  const format = useFormatter();

  return (
    <a
      href={item.url}
      target="_blank"
      rel="noopener noreferrer"
      className="block rounded-md p-4 backdrop-blur-md bg-[var(--bg-card)]/35 border border-[var(--border)] transition-all duration-200 hover:-translate-y-0.5 hover:border-[var(--accent)] hover:bg-[var(--bg-card)]/55 focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
    >
      <div className="flex items-start gap-3">
        <span
          aria-hidden="true"
          className="mt-1.5 w-2 h-2 rounded-full shrink-0"
          style={{ background: dotColor[item.sentiment_label] }}
        />
        <div className="min-w-0 flex-1">
          <p className="font-ui text-sm leading-snug text-[var(--text-primary)] line-clamp-3">
            {item.headline}
          </p>
          <p className="text-xs text-[var(--text-muted)] mt-2">
            {item.source} ·{" "}
            {format.relativeTime(new Date(item.published_at))}
          </p>
        </div>
      </div>
    </a>
  );
}

NewsCard.displayName = "NewsCard";
