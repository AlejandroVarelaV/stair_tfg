export interface LupaRef {
  short: string; // "Autor (año)"
  url: string;   // DOI o arXiv
}

export const LUPA_REFS: Record<string, LupaRef> = {
  // Tests estadísticos
  adf:          { short: "Dickey & Fuller (1979)",        url: "https://doi.org/10.2307/2286348" },
  kpss:         { short: "Kwiatkowski et al. (1992)",     url: "https://doi.org/10.1016/0304-4076(92)90104-Y" },
  jb:           { short: "Jarque & Bera (1980)",          url: "https://doi.org/10.1016/0165-1765(80)90024-5" },

  // Modelos ML
  ridge:        { short: "Hoerl & Kennard (1970)",        url: "https://doi.org/10.1080/00401706.1970.10488634" },
  lasso:        { short: "Tibshirani (1996)",              url: "https://doi.org/10.1111/j.2517-6161.1996.tb02080.x" },
  random_forest:{ short: "Breiman (2001)",                url: "https://doi.org/10.1023/A:1010933404324" },
  xgboost:      { short: "Chen & Guestrin (2016)",        url: "https://arxiv.org/abs/1603.02754" },
  lstm:         { short: "Hochreiter & Schmidhuber (1997)",url: "https://doi.org/10.1162/neco.1997.9.8.1735" },
  gru:          { short: "Cho et al. (2014)",             url: "https://arxiv.org/abs/1406.1078" },
  stacking:     { short: "Wolpert (1992)",                url: "https://doi.org/10.1016/S0893-6080(05)80023-1" },
  shap:         { short: "Lundberg & Lee (2017)",         url: "https://arxiv.org/abs/1705.07874" },

  // Métricas
  mcc:          { short: "Matthews (1975)",               url: "https://doi.org/10.1016/0005-2795(75)90109-9" },
  brier:        { short: "Brier (1950)",                  url: "https://doi.org/10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2" },
  sharpe:       { short: "Sharpe (1966)",                 url: "https://doi.org/10.1086/294846" },
  drawdown:     { short: "Magdon-Ismail & Atiya (2004)",  url: "https://doi.org/10.1080/14697680400020584" },

  // Teoría financiera
  emh:          { short: "Fama (1970)",                   url: "https://doi.org/10.2307/2325486" },
  kelly:        { short: "Kelly (1956)",                  url: "https://doi.org/10.1002/j.1538-7305.1956.tb03809.x" },
  marcellino:   { short: "Marcellino et al. (2006)",      url: "https://doi.org/10.1016/j.jeconom.2005.07.020" },
};
