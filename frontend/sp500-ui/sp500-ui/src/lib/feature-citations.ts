/**
 * Citas académicas para las features ML del pipeline.
 *
 * Verificadas con búsqueda web en 2026-05. Si encuentras una cita que crees
 * incorrecta, verifícala antes de cambiar — es importante para defensa TFG.
 */

export interface FeatureCitation {
  /** Cita corta para mostrar en tooltip: "Autor (Año)" */
  short: string;
  /** Cita completa para referencia académica (memoria del TFG) */
  full: string;
}

const TECHNICAL_INDICATORS: FeatureCitation = {
  short: "Wilder (1978)",
  full: "Wilder, J. W. (1978). New Concepts in Technical Trading Systems. Trend Research.",
};

const MOMENTUM_PAPER: FeatureCitation = {
  short: "Jegadeesh & Titman (1993)",
  full: "Jegadeesh, N. & Titman, S. (1993). Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency. Journal of Finance, 48(1), 65–91.",
};

const VOLATILITY_PAPER: FeatureCitation = {
  short: "Andersen et al. (2001)",
  full: "Andersen, T. G., Bollerslev, T., Diebold, F. X. & Labys, P. (2001). The Distribution of Realized Exchange Rate Volatility. Journal of the American Statistical Association, 96(453), 42–55.",
};

const MACD_PAPER: FeatureCitation = {
  short: "Appel (1979)",
  full: "Appel, G. (1979). The Moving Average Convergence-Divergence Trading Method. Signalert.",
};

const BOLLINGER_PAPER: FeatureCitation = {
  short: "Bollinger (2001)",
  full: "Bollinger, J. (2001). Bollinger on Bollinger Bands. McGraw-Hill.",
};

const VIX_PAPER: FeatureCitation = {
  short: "Whaley (2000)",
  full: "Whaley, R. E. (2000). The Investor Fear Gauge. Journal of Portfolio Management, 26(3), 12–17.",
};

const YIELD_CURVE_PAPER: FeatureCitation = {
  short: "Estrella & Hardouvelis (1991)",
  full: "Estrella, A. & Hardouvelis, G. A. (1991). The Term Structure as a Predictor of Real Economic Activity. Journal of Finance, 46(2), 555–576.",
};

const GOLD_PAPER: FeatureCitation = {
  short: "Baur & Lucey (2010)",
  full: "Baur, D. G. & Lucey, B. M. (2010). Is Gold a Hedge or a Safe Haven? An Analysis of Stocks, Bonds and Gold. The Financial Review, 45, 217–229.",
};

const EPU_PAPER: FeatureCitation = {
  short: "Baker, Bloom & Davis (2016)",
  full: "Baker, S. R., Bloom, N. & Davis, S. J. (2016). Measuring Economic Policy Uncertainty. Quarterly Journal of Economics, 131(4), 1593–1636.",
};

const SEASONAL_PAPER: FeatureCitation = {
  short: "Rozeff & Kinney (1976)",
  full: "Rozeff, M. S. & Kinney, W. R. (1976). Capital Market Seasonality: The Case of Stock Returns. Journal of Financial Economics, 3(4), 379–402.",
};

const FED_PAPER: FeatureCitation = {
  short: "Bernanke & Blinder (1992)",
  full: "Bernanke, B. S. & Blinder, A. S. (1992). The Federal Funds Rate and the Channels of Monetary Transmission. American Economic Review, 82(4), 901–921.",
};

const TREND_FOLLOWING: FeatureCitation = {
  short: "Brock, Lakonishok & LeBaron (1992)",
  full: "Brock, W., Lakonishok, J. & LeBaron, B. (1992). Simple Technical Trading Rules and the Stochastic Properties of Stock Returns. Journal of Finance, 47(5), 1731–1764.",
};

const DRAWDOWN_PAPER: FeatureCitation = {
  short: "Magdon-Ismail & Atiya (2004)",
  full: "Magdon-Ismail, M. & Atiya, A. F. (2004). Maximum Drawdown. Risk Magazine, 17(10), 99–102.",
};

const NO_FORMAL_PAPER: FeatureCitation = {
  short: "indicador derivado",
  full: "Métrica derivada del pipeline; sin paper canónico independiente.",
};

export const FEATURE_CITATIONS: Record<string, FeatureCitation> = {
  // Volatilidad rolling
  vol_5d:    VOLATILITY_PAPER,
  vol_10d:   VOLATILITY_PAPER,
  vol_21d:   VOLATILITY_PAPER,
  vol_63d:   VOLATILITY_PAPER,
  vol_126d:  VOLATILITY_PAPER,
  vol_252d:  VOLATILITY_PAPER,

  // Momentum rolling y técnico
  momentum_5d:    MOMENTUM_PAPER,
  momentum_10d:   MOMENTUM_PAPER,
  momentum_21d:   MOMENTUM_PAPER,
  momentum_63d:   MOMENTUM_PAPER,
  momentum_126d:  MOMENTUM_PAPER,
  momentum_252d:  MOMENTUM_PAPER,
  mom_1m:    MOMENTUM_PAPER,
  mom_3m:    MOMENTUM_PAPER,
  mom_6m:    MOMENTUM_PAPER,
  mom_12m:   MOMENTUM_PAPER,
  mom_accel: MOMENTUM_PAPER,

  // Tendencia y osciladores
  macd_histogram:       MACD_PAPER,
  rsi_14:               TECHNICAL_INDICATORS,
  is_bull_regime:       TREND_FOLLOWING,
  dist_sma50:           TREND_FOLLOWING,
  dist_sma200:          TREND_FOLLOWING,
  dist_to_rolling_high: TREND_FOLLOWING,
  rolling_drawdown_3m:  DRAWDOWN_PAPER,
  bb_position:          BOLLINGER_PAPER,
  vol_zscore:           VOLATILITY_PAPER,
  vol_ratio_6m:         VOLATILITY_PAPER,
  vol_change_21d:       VOLATILITY_PAPER,

  // VIX
  vix_level:      VIX_PAPER,
  vix_above_20:   VIX_PAPER,
  vix_above_30:   VIX_PAPER,
  vix_ratio_6m:   VIX_PAPER,
  vix_change_21d: VIX_PAPER,

  // Macro
  yield_spread_10y3m:   YIELD_CURVE_PAPER,
  fed_funds_rate:       FED_PAPER,
  fed_funds_change_21d: FED_PAPER,
  fed_raising_cycle:    FED_PAPER,
  tlt_return_21d:       FED_PAPER,
  gld_close_norm:       GOLD_PAPER,
  epu_normalized:       EPU_PAPER,
  fear_greed_proxy:     NO_FORMAL_PAPER,

  // Estacionales
  is_january:        SEASONAL_PAPER,
  is_december:       SEASONAL_PAPER,
  is_may_to_october: SEASONAL_PAPER,
  month_of_year:     SEASONAL_PAPER,
  prev_day_was_down: NO_FORMAL_PAPER,
};

export function getFeatureCitation(featureName: string): FeatureCitation {
  return FEATURE_CITATIONS[featureName] ?? NO_FORMAL_PAPER;
}

// ─── Citas de método de explicabilidad ───────────────────────────────────────

const SHAP_PAPER: FeatureCitation = {
  short: "Lundberg & Lee (2017)",
  full: "Lundberg, S. M. & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. Advances in Neural Information Processing Systems (NIPS), 30, 4765–4774.",
};

const LASSO_PAPER: FeatureCitation = {
  short: "Tibshirani (1996)",
  full: "Tibshirani, R. (1996). Regression Shrinkage and Selection via the Lasso. Journal of the Royal Statistical Society Series B, 58(1), 267–288.",
};

const RIDGE_PAPER: FeatureCitation = {
  short: "Hoerl & Kennard (1970)",
  full: "Hoerl, A. E. & Kennard, R. W. (1970). Ridge Regression: Biased Estimation for Nonorthogonal Problems. Technometrics, 12(1), 55–67.",
};

const BASELINE_NOTE: FeatureCitation = {
  short: "modelo nulo (referencia)",
  full: "El baseline de retorno medio (mean reversion to historical average) es la referencia mínima estándar en finanzas cuantitativas. No utiliza features por diseño.",
};

const PERMUTATION_PAPER: FeatureCitation = {
  short: "Breiman (2001)",
  full: "Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32. La permutation importance fue introducida en este paper como medida model-agnostic de relevancia de features.",
};

const STACKING_PAPER: FeatureCitation = {
  short: "Wolpert (1992)",
  full: "Wolpert, D. H. (1992). Stacked Generalization. Neural Networks, 5(2), 241–259.",
};

export function getMethodCitation(
  method:
    | "shap"
    | "linear_coefficients"
    | "permutation_importance"
    | "no_features"
    | "stacking_unsupported",
  modelName?: string,
): FeatureCitation {
  if (method === "shap")                   return SHAP_PAPER;
  if (method === "no_features")            return BASELINE_NOTE;
  if (method === "permutation_importance") return PERMUTATION_PAPER;
  if (method === "stacking_unsupported")   return STACKING_PAPER;
  // method === "linear_coefficients"
  if (modelName === "lasso") return LASSO_PAPER;
  return RIDGE_PAPER;
}
