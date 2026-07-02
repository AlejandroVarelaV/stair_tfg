import type { StrategyName, SizingMethod, TaxRegime } from "@/lib/api/types";

export interface ModelOption {
  name: string;
  task_type: "regression" | "classification";
  label: string;
}

export const BACKTEST_MODELS: ModelOption[] = [
  { name: "baseline_mean",     task_type: "regression",      label: "Baseline Media" },
  { name: "ridge",             task_type: "regression",      label: "Ridge" },
  { name: "lasso",             task_type: "regression",      label: "Lasso" },
  { name: "random_forest",     task_type: "regression",      label: "Random Forest" },
  { name: "xgboost",           task_type: "regression",      label: "XGBoost" },
  { name: "lstm",              task_type: "regression",      label: "LSTM" },
  { name: "gru",               task_type: "regression",      label: "GRU" },
  { name: "random_forest_clf", task_type: "classification",  label: "Random Forest Clf" },
  { name: "xgboost_clf",       task_type: "classification",  label: "XGBoost Clf" },
  { name: "stacking_clf",      task_type: "classification",  label: "Stacking Clf" },
];

export interface StrategyOption {
  value: StrategyName;
  label: string;
}

export const STRATEGIES: StrategyOption[] = [
  { value: "buy_and_hold",   label: "Buy & Hold" },
  { value: "mean_reversion", label: "Mean Reversion" },
  { value: "model_signal",   label: "Señal del modelo" },
];

export interface TaxRegimeOption {
  value: TaxRegime;
  label: string;
}

export const TAX_REGIMES: TaxRegimeOption[] = [
  { value: "irpf_individual", label: "IRPF Individual" },
  { value: "is_pyme",         label: "IS Pyme" },
  { value: "is_general",      label: "IS General" },
];

export interface SizingOption {
  value: SizingMethod;
  label: string;
}

export const SIZING_METHODS: SizingOption[] = [
  { value: "full",     label: "Full" },
  { value: "fraction", label: "Fraction" },
  { value: "kelly",    label: "Kelly" },
];

export const BACKTEST_DEFAULTS = {
  ticker:           "SPY",
  granularity:      "daily",
  initial_capital:  10000,
  transaction_cost: 0.001,
  buy_threshold:    0.001,
  sell_threshold:  -0.001,
  sizing_method:    "full"  as SizingMethod,
  tax_regime:       "irpf_individual" as TaxRegime,
  allow_short:      false,
} as const;
