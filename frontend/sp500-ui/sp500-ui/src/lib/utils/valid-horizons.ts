/** Horizons with deployed model slots for a given granularity. */
export const validHorizons = (g: "daily" | "weekly" | "monthly"): (1 | 5 | 21)[] =>
  g === "monthly" ? [1, 5] : [1, 5, 21];
