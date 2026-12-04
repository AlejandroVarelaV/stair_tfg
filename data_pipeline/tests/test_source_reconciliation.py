"""
data_pipeline/tests/test_source_reconciliation.py
=====================================================
[N8] Tests for find_macro_discrepancies (data_pipeline/tasks/source_reconciliation.py).

DB side: real Postgres (DATABASE_URL, default "postgresql:///market_data"),
a dedicated test ticker, rows committed and always deleted in a finally
block (the module creates its own engine internally, like store_in_db —
same reasoning as test_storage.py's db_engine fixture, an external
rollback-only transaction wouldn't be visible to it).

Source side (FRED): fetch_macro_data.fn and _fetch_fedfunds are patched
with canned data, so results are deterministic and offline.
"""

from __future__ import annotations

import os
from datetime import date
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from data_pipeline.tasks.source_reconciliation import (
    DEFAULT_TOLERANCE,
    find_macro_discrepancies,
)

DB_URL = os.environ.get("DATABASE_URL", "postgresql:///market_data")
TEST_TICKER = "ZZTEST_N8_RECON"
D1 = date(2026, 3, 2)   # Monday
D2 = date(2026, 3, 3)


@pytest.fixture
def db_engine():
    try:
        engine = create_engine(DB_URL, pool_pre_ping=True)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"No se puede conectar a la BD de test: {exc}")

    yield engine

    with engine.begin() as conn:
        conn.execute(
            text("DELETE FROM market_features WHERE ticker = :t"),
            {"t": TEST_TICKER},
        )
    engine.dispose()


def _insert_row(engine, d: date, yield_spread, fed_funds_rate):
    with engine.begin() as conn:
        conn.execute(
            text("""
                INSERT INTO market_features
                    (ticker, date, adj_close, dividend_amount, split_coefficient,
                     yield_spread_10y3m, fed_funds_rate)
                VALUES
                    (:ticker, :date, 100.0, 0, 1, :spread, :fed)
                ON CONFLICT (ticker, date) DO UPDATE SET
                    yield_spread_10y3m = EXCLUDED.yield_spread_10y3m,
                    fed_funds_rate = EXCLUDED.fed_funds_rate
            """),
            {"ticker": TEST_TICKER, "date": d, "spread": yield_spread, "fed": fed_funds_rate},
        )


def _mock_sources(rate_10y: float, rate_3m: float, fed_funds: float):
    """Patches fetch_macro_data.fn (drives yield_spread_10y3m = rate_10y -
    rate_3m for every date in range) and _fetch_fedfunds (drives
    fed_funds_rate = fed_funds for every date, via ffill of a single obs
    dated well before the test window)."""
    macro_df = pd.DataFrame(
        {"rate_10y": [rate_10y, rate_10y], "rate_3m": [rate_3m, rate_3m]},
        index=pd.to_datetime([D1, D2]),
    )
    fake_fetch_macro_data = MagicMock()
    fake_fetch_macro_data.fn.return_value = macro_df

    fake_fedfunds_series = pd.Series(
        [fed_funds], index=pd.to_datetime(["2026-01-01"]), name="fed_funds_rate"
    )

    return (
        patch(
            "data_pipeline.tasks.source_reconciliation.fetch_macro_data",
            fake_fetch_macro_data,
        ),
        patch(
            "data_pipeline.tasks.source_reconciliation._fetch_fedfunds",
            return_value=fake_fedfunds_series,
        ),
    )


class TestFindMacroDiscrepancies:
    def test_null_in_db_is_reported(self, db_engine):
        _insert_row(db_engine, D1, yield_spread=None, fed_funds_rate=None)

        p1, p2 = _mock_sources(rate_10y=4.5, rate_3m=3.5, fed_funds=3.75)
        with p1, p2:
            diff = find_macro_discrepancies(
                db_url=DB_URL, ticker=TEST_TICKER, start=D1, end=D1,
            )

        kinds = {(r.column, r.kind) for r in diff.itertuples()}
        assert ("yield_spread_10y3m", "null_in_db") in kinds
        assert ("fed_funds_rate", "null_in_db") in kinds

        spread_row = diff[diff["column"] == "yield_spread_10y3m"].iloc[0]
        assert spread_row["db_value"] is None
        assert spread_row["source_value"] == pytest.approx(1.0)  # 4.5 - 3.5

        fed_row = diff[diff["column"] == "fed_funds_rate"].iloc[0]
        assert fed_row["source_value"] == pytest.approx(3.75)

    def test_mismatch_is_reported(self, db_engine):
        # BD dice 5.0 para ambas columnas; la fuente (mockeada) dice 1.0 y 3.75.
        _insert_row(db_engine, D1, yield_spread=5.0, fed_funds_rate=5.0)

        p1, p2 = _mock_sources(rate_10y=4.5, rate_3m=3.5, fed_funds=3.75)
        with p1, p2:
            diff = find_macro_discrepancies(
                db_url=DB_URL, ticker=TEST_TICKER, start=D1, end=D1,
            )

        spread_row = diff[diff["column"] == "yield_spread_10y3m"].iloc[0]
        assert spread_row["kind"] == "mismatch"
        assert spread_row["db_value"] == pytest.approx(5.0)
        assert spread_row["source_value"] == pytest.approx(1.0)

        fed_row = diff[diff["column"] == "fed_funds_rate"].iloc[0]
        assert fed_row["kind"] == "mismatch"

    def test_matching_value_is_not_reported(self, db_engine):
        # BD ya coincide exactamente con la fuente mockeada -> sin discrepancias.
        _insert_row(db_engine, D1, yield_spread=1.0, fed_funds_rate=3.75)

        p1, p2 = _mock_sources(rate_10y=4.5, rate_3m=3.5, fed_funds=3.75)
        with p1, p2:
            diff = find_macro_discrepancies(
                db_url=DB_URL, ticker=TEST_TICKER, start=D1, end=D1,
            )

        assert diff.empty

    def test_within_tolerance_is_not_reported(self, db_engine):
        just_inside = DEFAULT_TOLERANCE * 0.5
        _insert_row(db_engine, D1, yield_spread=1.0 + just_inside, fed_funds_rate=3.75)

        p1, p2 = _mock_sources(rate_10y=4.5, rate_3m=3.5, fed_funds=3.75)
        with p1, p2:
            diff = find_macro_discrepancies(
                db_url=DB_URL, ticker=TEST_TICKER, start=D1, end=D1,
            )

        assert diff.empty

    def test_just_outside_tolerance_is_reported(self, db_engine):
        just_outside = DEFAULT_TOLERANCE * 2
        _insert_row(db_engine, D1, yield_spread=1.0 + just_outside, fed_funds_rate=3.75)

        p1, p2 = _mock_sources(rate_10y=4.5, rate_3m=3.5, fed_funds=3.75)
        with p1, p2:
            diff = find_macro_discrepancies(
                db_url=DB_URL, ticker=TEST_TICKER, start=D1, end=D1,
            )

        assert len(diff[diff["column"] == "yield_spread_10y3m"]) == 1
        assert diff[diff["column"] == "yield_spread_10y3m"].iloc[0]["kind"] == "mismatch"

    def test_never_modifies_the_database(self, db_engine):
        """find_macro_discrepancies es de solo lectura — el valor NULL/erróneo
        sigue en la BD tal cual después de auditar."""
        _insert_row(db_engine, D1, yield_spread=None, fed_funds_rate=5.0)

        p1, p2 = _mock_sources(rate_10y=4.5, rate_3m=3.5, fed_funds=3.75)
        with p1, p2:
            find_macro_discrepancies(db_url=DB_URL, ticker=TEST_TICKER, start=D1, end=D1)

        with db_engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT yield_spread_10y3m, fed_funds_rate FROM market_features "
                    "WHERE ticker = :t AND date = :d"
                ),
                {"t": TEST_TICKER, "d": D1},
            ).one()
        assert row.yield_spread_10y3m is None
        assert row.fed_funds_rate == pytest.approx(5.0)

    def test_no_rows_for_ticker_returns_empty(self, db_engine):
        p1, p2 = _mock_sources(rate_10y=4.5, rate_3m=3.5, fed_funds=3.75)
        with p1, p2:
            diff = find_macro_discrepancies(
                db_url=DB_URL, ticker=TEST_TICKER, start=D1, end=D2,
            )
        assert diff.empty

    def test_start_after_end_raises(self):
        with pytest.raises(ValueError):
            find_macro_discrepancies(db_url=DB_URL, ticker=TEST_TICKER, start=D2, end=D1)
