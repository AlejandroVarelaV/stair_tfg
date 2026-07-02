#!/usr/bin/env python3
"""One-shot script to populate news_sentiment_raw via AlphaVantage.

Run from repo root: python3 ingest_news_once.py
"""
import logging, os, sys, time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s — %(message)s")
log = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("DATABASE_URL",        "postgresql:///market_data")
os.environ.setdefault("ALPHAVANTAGE_API_KEY", "")

import requests
from sqlalchemy import create_engine, text

AV_URL     = "https://www.alphavantage.co/query"
AV_KEY     = os.environ["ALPHAVANTAGE_API_KEY"]
DB_URL     = os.environ["DATABASE_URL"]
_TZ_ET     = ZoneInfo("America/New_York")
BACKFILL   = 14    # days to try
MAX_REQ    = 5     # respect free tier (25/day)
REL_MIN    = 0.1

TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO", "LLY",
]  # BRK.B excluded — AV rejects dots in ticker symbols

engine = create_engine(DB_URL, pool_pre_ping=True)

UPSERT = text("""
    INSERT INTO public.news_sentiment_raw (
        ticker_mentioned, market_ticker, published_at,
        title, url, sentiment_score, relevance_score, source
    ) VALUES (
        :ticker_mentioned, :market_ticker, :published_at,
        :title, :url, :sentiment_score, :relevance_score, :source
    )
    ON CONFLICT (market_ticker, url) DO UPDATE SET
        sentiment_score = EXCLUDED.sentiment_score,
        relevance_score = EXCLUDED.relevance_score,
        fetched_at      = NOW()
""")

tickers_str = ",".join(TICKERS)
backfill_end   = date.today() - timedelta(days=1)
backfill_start = date.today() - timedelta(days=BACKFILL)

days = [
    backfill_end - timedelta(days=i)
    for i in range((backfill_end - backfill_start).days + 1)
    if (backfill_end - timedelta(days=i)).weekday() < 5
]

total_inserted = 0
requests_made  = 0

for fetch_date in days:
    if requests_made >= MAX_REQ:
        log.info("Reached max %d requests. Re-run tomorrow for more.", MAX_REQ)
        break

    params = {
        "function":  "NEWS_SENTIMENT",
        # Omit 'tickers' param: AV free tier with many tickers returns intersection
        # (effectively 0 results). We fetch broad market news and filter in Python.
        "time_from": f"{fetch_date.strftime('%Y%m%d')}T0930",
        "time_to":   f"{fetch_date.strftime('%Y%m%d')}T1600",
        "limit":     "200",
        "sort":      "RELEVANCE",
        "apikey":    AV_KEY,
    }

    try:
        resp = requests.get(AV_URL, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        log.error("Network error for %s: %s", fetch_date, exc)
        break

    requests_made += 1

    if "Information" in data or "Note" in data:
        log.warning("Rate limit hit on %s — stopping.", fetch_date)
        break

    if "Error Message" in data:
        log.error("AV error for %s: %s", fetch_date, data["Error Message"])
        break

    if "feed" not in data:
        log.warning("No 'feed' key for %s (keys: %s)", fetch_date, list(data.keys()))
        time.sleep(1.2)
        continue

    records = []
    for article in data["feed"]:
        title = article.get("title", "")
        url   = article.get("url", "")
        try:
            pub = datetime.strptime(article.get("time_published", ""), "%Y%m%dT%H%M%S")
            pub = pub.replace(tzinfo=_TZ_ET)
        except ValueError:
            continue

        for ts in article.get("ticker_sentiment", []):
            t = ts.get("ticker", "")
            if t not in TICKERS:
                continue
            try:
                score = float(ts.get("ticker_sentiment_score", 0))
                rel   = float(ts.get("relevance_score", 0))
            except (TypeError, ValueError):
                continue
            if rel < REL_MIN:
                continue
            records.append({
                "ticker_mentioned": t,
                "market_ticker":    "SPY",
                "published_at":     pub,
                "title":            title[:500],
                "url":              url,
                "sentiment_score":  score,
                "relevance_score":  rel,
                "source":           "alphavantage",
            })

    if records:
        with engine.begin() as conn:
            conn.execute(UPSERT, records)
        total_inserted += len(records)
        log.info("%s — upserted %d articles", fetch_date, len(records))
    else:
        log.info("%s — 0 relevant articles", fetch_date)

    time.sleep(1.2)  # respect 1 req/sec free tier limit

engine.dispose()
log.info("Done. Total articles upserted: %d (requests made: %d)", total_inserted, requests_made)
