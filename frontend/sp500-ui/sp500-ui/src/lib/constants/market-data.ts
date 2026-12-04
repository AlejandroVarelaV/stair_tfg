/**
 * Primera fecha con precios de SPY en market_features (primera sesión
 * bursátil de 2000).
 *
 * De dónde sale: la ingesta carga el histórico desde
 * start_date_fallback="2000-01-01" (data_pipeline/tasks/ingestion.py), y
 * features.py no descarta el warm-up de las ventanas largas (252 días): usa
 * min_periods y deja NaN, así que no hay recorte adicional sobre los
 * precios. El backtest lee adj_close de esa misma tabla.
 *
 * Ningún endpoint expone el rango de fechas disponible: si se recarga el
 * histórico, cambia la fuente o se añaden tickers con otro inicio, hay que
 * revisar esta constante.
 */
export const MARKET_DATA_MIN_DATE = "2000-01-03";
