import type { FeatureRow } from "@/lib/api/types";

type FeatureKey = Exclude<keyof FeatureRow, "date">;
export type FormatType = "pct" | "decimal" | "int" | "bool";

export interface FeatureMeta {
  key: FeatureKey;
  format: FormatType;
  /** True for features with limited history (e.g. only last 450 days). */
  limitedHistory?: boolean;
}

export interface FeatureCategory {
  id: string;
  features: FeatureMeta[];
}

export const FEATURE_CATEGORIES: FeatureCategory[] = [
  {
    id: "volatility_rolling",
    features: [
      { key: "vol_5d",   format: "pct" },
      { key: "vol_10d",  format: "pct" },
      { key: "vol_21d",  format: "pct" },
      { key: "vol_63d",  format: "pct" },
      { key: "vol_126d", format: "pct" },
      { key: "vol_252d", format: "pct" },
    ],
  },
  {
    id: "momentum_rolling",
    features: [
      { key: "momentum_5d",   format: "pct" },
      { key: "momentum_10d",  format: "pct" },
      { key: "momentum_21d",  format: "pct" },
      { key: "momentum_63d",  format: "pct" },
      { key: "momentum_126d", format: "pct" },
      { key: "momentum_252d", format: "pct" },
    ],
  },
  {
    id: "momentum_technical",
    features: [
      { key: "mom_1m",    format: "pct" },
      { key: "mom_3m",    format: "pct" },
      { key: "mom_6m",    format: "pct" },
      { key: "mom_12m",   format: "pct" },
      { key: "mom_accel", format: "pct" },
    ],
  },
  {
    id: "trend_oscillators",
    features: [
      { key: "macd_histogram",       format: "decimal" },
      { key: "rsi_14",               format: "decimal" },
      { key: "is_bull_regime",       format: "bool" },
      { key: "dist_sma50",           format: "pct" },
      { key: "dist_sma200",          format: "pct" },
      { key: "dist_to_rolling_high", format: "pct" },
      { key: "rolling_drawdown_3m",  format: "pct" },
      { key: "bb_position",          format: "decimal" },
      { key: "vol_zscore",           format: "decimal" },
      { key: "vol_ratio_6m",         format: "decimal" },
      { key: "vol_change_21d",       format: "pct" },
    ],
  },
  {
    id: "vix",
    features: [
      { key: "vix_level",     format: "decimal" },
      { key: "vix_above_20",  format: "bool" },
      { key: "vix_above_30",  format: "bool" },
      { key: "vix_ratio_6m",  format: "decimal" },
      { key: "vix_change_21d", format: "pct" },
    ],
  },
  {
    id: "macro",
    features: [
      { key: "yield_spread_10y3m",   format: "pct" },
      { key: "fed_funds_rate",       format: "pct" },
      { key: "fed_funds_change_21d", format: "pct" },
      { key: "fed_raising_cycle",    format: "bool" },
      { key: "tlt_return_21d",       format: "pct",     limitedHistory: true },
      { key: "gld_close_norm",       format: "decimal", limitedHistory: true },
    ],
  },
  {
    id: "seasonal",
    features: [
      { key: "is_january",        format: "bool" },
      { key: "is_december",       format: "bool" },
      { key: "is_may_to_october", format: "bool" },
      { key: "month_of_year",     format: "int" },
      { key: "prev_day_was_down", format: "bool" },
    ],
  },
];

export function formatFeatureValue(
  value: number | null | undefined,
  meta: Pick<FeatureMeta, "format">
): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  switch (meta.format) {
    case "pct":
      return (value * 100).toFixed(2) + "%";
    case "decimal":
      return value.toFixed(4);
    case "int":
      return Math.round(value).toString();
    case "bool":
      return value >= 0.5 ? "✓" : "—";
  }
}
