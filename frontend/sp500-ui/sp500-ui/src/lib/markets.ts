export interface MarketDef {
  ticker: string;
  nameKey: string;
  fullName: string;
}

export const MARKETS: readonly MarketDef[] = [
  { ticker: "SPY", nameKey: "spy", fullName: "S&P 500" },
  // { ticker: "QQQ", nameKey: "qqq", fullName: "Nasdaq-100" },
  // { ticker: "IWM", nameKey: "iwm", fullName: "Russell 2000" },
  // { ticker: "EWP", nameKey: "ewp", fullName: "IBEX 35" },
];

export function findMarket(ticker: string): MarketDef | undefined {
  return MARKETS.find((m) => m.ticker === ticker);
}
