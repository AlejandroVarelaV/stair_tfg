import type { PriceBar } from "@/lib/api/types";

export type GranularityKey =
  | "all" | "mon" | "tue" | "wed" | "thu" | "fri"
  | "weekly" | "monthly" | "yearly";

const DAY_OF_WEEK: Record<string, number> = {
  mon: 1, tue: 2, wed: 3, thu: 4, fri: 5,
};

export function filterByGranularity(
  bars: PriceBar[],
  granularity: GranularityKey
): PriceBar[] {
  if (granularity === "all") return bars;

  const sorted = [...bars].sort((a, b) => a.date.localeCompare(b.date));

  if (granularity in DAY_OF_WEEK) {
    const target = DAY_OF_WEEK[granularity];
    return sorted.filter((b) => {
      const d = new Date(b.date + "T00:00:00Z");
      return d.getUTCDay() === target;
    });
  }

  if (granularity === "weekly") {
    return takeLastByKey(sorted, (b) => isoYearWeek(b.date));
  }
  if (granularity === "monthly") {
    return takeLastByKey(sorted, (b) => b.date.slice(0, 7));
  }
  if (granularity === "yearly") {
    return takeLastByKey(sorted, (b) => b.date.slice(0, 4));
  }
  return sorted;
}

function takeLastByKey<T>(items: T[], keyFn: (item: T) => string): T[] {
  const map = new Map<string, T>();
  for (const it of items) map.set(keyFn(it), it);
  return Array.from(map.values());
}

function isoYearWeek(dateISO: string): string {
  const d = new Date(dateISO + "T00:00:00Z");
  const dayOfWeek = (d.getUTCDay() + 6) % 7;
  d.setUTCDate(d.getUTCDate() - dayOfWeek + 3);
  const firstThursday = new Date(Date.UTC(d.getUTCFullYear(), 0, 4));
  const week = 1 + Math.round(
    ((d.getTime() - firstThursday.getTime()) / 86400000 - 3 + ((firstThursday.getUTCDay() + 6) % 7)) / 7
  );
  return `${d.getUTCFullYear()}-W${String(week).padStart(2, "0")}`;
}

export const SMALL_SAMPLE_THRESHOLD = 50;
