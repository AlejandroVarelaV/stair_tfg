"""
Fase 3c — Backfill news_lm_* año por año para evitar OOM.

Los conteos pos/neg/total son aditivos: se acumulan por año y los ratios
se calculan UNA sola vez con los totales combinados.
"""
import sys, gc, logging
from collections import defaultdict
from datetime import date, timedelta

import pandas as pd
from sqlalchemy import create_engine, text

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from data_pipeline.tasks.lm_sentiment import (
    load_lm_dictionary,
    attribute_to_trading_day,
    _POLARITY_EPS,
    score_text,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
)
log = logging.getLogger("lm_backfill_batched")

DB_URL = "postgresql:///market_data"
TICKER = "SPY"


def main():
    log.info("Cargando léxico LM...")
    lexicon = load_lm_dictionary()
    log.info("Léxico: %d pos, %d neg", len(lexicon["positive"]), len(lexicon["negative"]))

    engine = create_engine(DB_URL, pool_pre_ping=True)
    day_counts: dict = defaultdict(lambda: {"pos": 0, "neg": 0, "total": 0})

    for year in range(2015, 2027):
        # 3-day buffer at start to capture Dec-31 articles → Jan trading days
        fetch_start = date(year, 1, 1) - timedelta(days=3)
        fetch_end   = date(year + 1, 1, 1)

        with engine.connect() as conn:
            df = pd.read_sql(
                text("""
                    SELECT published_at, title
                    FROM news_sentiment_raw
                    WHERE market_ticker = :t
                      AND published_at >= :s
                      AND published_at < :e
                """),
                conn,
                params={"t": TICKER, "s": str(fetch_start), "e": str(fetch_end)},
            )

        if df.empty:
            log.info("%d: 0 artículos", year)
            continue

        df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
        df["trading_day"]  = df["published_at"].apply(attribute_to_trading_day)
        df["title"]        = df["title"].fillna("")
        n = len(df)

        for _, row in df.iterrows():
            td = row["trading_day"]
            s  = score_text(str(row["title"]), lexicon)
            day_counts[td]["pos"]   += s["pos_count"]
            day_counts[td]["neg"]   += s["neg_count"]
            day_counts[td]["total"] += s["total_tokens"]

        log.info("%d: %d artículos → %d trading days acumulados", year, n, len(day_counts))
        del df
        gc.collect()

    log.info("Scoring completo: %d trading days con datos LM.", len(day_counts))

    # Compute ratios from accumulated sums
    records = []
    for td, c in day_counts.items():
        total = float(c["total"])
        pos   = float(c["pos"])
        neg   = float(c["neg"])
        records.append({
            "date":              td,
            "news_lm_pos_ratio": (pos / total) if total > 0 else float("nan"),
            "news_lm_neg_ratio": (neg / total) if total > 0 else float("nan"),
            "news_lm_polarity":  ((pos - neg) / (pos + neg + _POLARITY_EPS)) if total > 0 else float("nan"),
        })

    lm_daily = pd.DataFrame(records).set_index("date").sort_index()
    log.info("LM daily: %d días (%s → %s)",
             len(lm_daily), lm_daily.index.min(), lm_daily.index.max())

    with engine.begin() as conn:
        pre_count = conn.execute(text(
            "SELECT COUNT(*) FROM market_features WHERE ticker=:t AND news_lm_polarity IS NOT NULL"
        ), {"t": TICKER}).scalar()
        log.info("Pre-update news_lm_polarity non-null: %d", pre_count)

        params = []
        for d, row in lm_daily.iterrows():
            params.append({
                "t":        TICKER,
                "d":        d if isinstance(d, date) else pd.Timestamp(d).date(),
                "pos_r":    None if pd.isna(row["news_lm_pos_ratio"]) else float(row["news_lm_pos_ratio"]),
                "neg_r":    None if pd.isna(row["news_lm_neg_ratio"]) else float(row["news_lm_neg_ratio"]),
                "polarity": float(row["news_lm_polarity"]),
            })

        conn.execute(text("""
            UPDATE market_features
            SET news_lm_pos_ratio = :pos_r,
                news_lm_neg_ratio = :neg_r,
                news_lm_polarity  = :polarity
            WHERE ticker = :t AND date = :d
        """), params)

        post = conn.execute(text("""
            SELECT
              COUNT(*) FILTER (WHERE news_lm_polarity IS NOT NULL),
              COUNT(*),
              MIN(date) FILTER (WHERE news_lm_polarity IS NOT NULL),
              MAX(date) FILTER (WHERE news_lm_polarity IS NOT NULL)
            FROM market_features WHERE ticker = :t
        """), {"t": TICKER}).fetchone()

        log.info("Post-update: %d/%d non-null, rango %s → %s",
                 post[0], post[1], post[2], post[3])

        if post[0] < 2800:
            raise RuntimeError(f"Cobertura LM inesperadamente baja ({post[0]}). ROLLBACK.")

    log.info("COMMIT OK: news_lm_* backfilleados (year-by-year batched).")


if __name__ == "__main__":
    main()
