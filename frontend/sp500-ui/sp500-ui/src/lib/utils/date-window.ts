export function todayISO(): string {
  return new Date().toISOString().slice(0, 10);
}

export function subtractDaysISO(dateISO: string, days: number): string {
  const d = new Date(dateISO + "T00:00:00Z");
  d.setUTCDate(d.getUTCDate() - days);
  return d.toISOString().slice(0, 10);
}

export function tradingDaysWindowISO(sessions: number): { start: string; end: string } {
  const end = todayISO();
  const calendarDays = Math.ceil(sessions * 1.6);
  const start = subtractDaysISO(end, calendarDays);
  return { start, end };
}

/** "YYYY-MM-DD" → fecha larga en el idioma dado, sin desfase de zona horaria. */
export function formatISODateLong(dateISO: string, locale: string): string {
  return new Intl.DateTimeFormat(locale, { dateStyle: "long", timeZone: "UTC" })
    .format(new Date(dateISO.slice(0, 10) + "T00:00:00Z"));
}
