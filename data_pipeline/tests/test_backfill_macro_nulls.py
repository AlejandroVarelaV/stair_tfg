"""
data_pipeline/tests/test_backfill_macro_nulls.py
====================================================
[N5] Tests for scripts/backfill_macro_nulls.py.

DB side: real Postgres, dedicated test ticker, rows committed and deleted
in a finally block (same reasoning as test_storage.py / test_source_
reconciliation.py — the script creates its own engine, no shared
transaction). Source side (FRED) mocked via the same helper pattern as
test_source_reconciliation.py.
"""

from __future__ import annotations

import os
from datetime import date
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from scripts.backfill_macro_nulls import main as backfill_main

DB_URL = os.environ.get("DATABASE_URL", "postgresql:///market_data")
TEST_TICKER = "ZZTEST_N5_BACKFILL"
D1 = date(2026, 3, 2)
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


def _read_row(engine, d: date):
    with engine.connect() as conn:
        return conn.execute(
            text(
                "SELECT yield_spread_10y3m, fed_funds_rate FROM market_features "
                "WHERE ticker = :t AND date = :d"
            ),
            {"t": TEST_TICKER, "d": d},
        ).one()


def _mock_sources(rate_10y: float, rate_3m: float, fed_funds: float):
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


def _run(*extra_args):
    args = [
        "--db-url", DB_URL,
        "--ticker", TEST_TICKER,
        "--start", D1.isoformat(),
        "--end", D1.isoformat(),
        *extra_args,
    ]
    return backfill_main(args)


def _read_full_row(engine, d: date):
    """Todas las columnas de la fila (no solo las 2 reconciliadas) — para
    comprobar que --fix-mismatches no toca nada fuera de su alcance."""
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT * FROM market_features WHERE ticker = :t AND date = :d"),
            {"t": TEST_TICKER, "d": d},
        ).mappings().one()


class TestBackfillMacroNulls:
    def test_fills_only_null_cells(self, db_engine):
        _insert_row(db_engine, D1, yield_spread=None, fed_funds_rate=None)

        p1, p2 = _mock_sources(rate_10y=4.5, rate_3m=3.5, fed_funds=3.75)
        with p1, p2:
            exit_code = _run()

        assert exit_code == 0
        row = _read_row(db_engine, D1)
        assert row.yield_spread_10y3m == pytest.approx(1.0)
        assert row.fed_funds_rate == pytest.approx(3.75)

    def test_never_touches_mismatched_non_null_value(self, db_engine):
        # BD ya tiene un valor (equivocado) — el backfill NUNCA debe tocarlo.
        _insert_row(db_engine, D1, yield_spread=5.0, fed_funds_rate=5.0)

        p1, p2 = _mock_sources(rate_10y=4.5, rate_3m=3.5, fed_funds=3.75)
        with p1, p2:
            exit_code = _run()

        assert exit_code == 0
        row = _read_row(db_engine, D1)
        assert row.yield_spread_10y3m == pytest.approx(5.0)
        assert row.fed_funds_rate == pytest.approx(5.0)

    def test_dry_run_writes_nothing(self, db_engine):
        _insert_row(db_engine, D1, yield_spread=None, fed_funds_rate=None)

        p1, p2 = _mock_sources(rate_10y=4.5, rate_3m=3.5, fed_funds=3.75)
        with p1, p2:
            exit_code = _run("--dry-run")

        assert exit_code == 0
        row = _read_row(db_engine, D1)
        assert row.yield_spread_10y3m is None
        assert row.fed_funds_rate is None

    def test_idempotent_second_run_is_a_no_op(self, db_engine):
        _insert_row(db_engine, D1, yield_spread=None, fed_funds_rate=None)

        p1, p2 = _mock_sources(rate_10y=4.5, rate_3m=3.5, fed_funds=3.75)
        with p1, p2:
            _run()
            row_after_first = _read_row(db_engine, D1)
            # Segunda pasada: ya no hay NULL que rellenar -> no-op, sin error.
            exit_code_second = _run()
            row_after_second = _read_row(db_engine, D1)

        assert exit_code_second == 0
        assert row_after_first.yield_spread_10y3m == row_after_second.yield_spread_10y3m
        assert row_after_first.fed_funds_rate == row_after_second.fed_funds_rate

    def test_start_after_end_returns_error_code(self):
        exit_code = backfill_main([
            "--db-url", DB_URL,
            "--ticker", TEST_TICKER,
            "--start", D2.isoformat(),
            "--end", D1.isoformat(),
        ])
        assert exit_code == 2

    def test_fix_mismatches_overwrites_yield_spread_with_fred_value(self, db_engine):
        # BD tiene 5.0 (mensual, equivocado); FRED real es 4.5 - 3.5 = 1.0.
        _insert_row(db_engine, D1, yield_spread=5.0, fed_funds_rate=3.75)

        p1, p2 = _mock_sources(rate_10y=4.5, rate_3m=3.5, fed_funds=3.75)
        with p1, p2:
            exit_code = _run("--fix-mismatches")

        assert exit_code == 0
        row = _read_row(db_engine, D1)
        assert row.yield_spread_10y3m == pytest.approx(1.0)

    def test_fix_mismatches_never_touches_fed_funds_rate(self, db_engine):
        # yield_spread ya coincide con FRED (1.0); fed_funds_rate no (5.0 vs 3.75).
        _insert_row(db_engine, D1, yield_spread=1.0, fed_funds_rate=5.0)

        p1, p2 = _mock_sources(rate_10y=4.5, rate_3m=3.5, fed_funds=3.75)
        with p1, p2:
            exit_code = _run("--fix-mismatches")

        assert exit_code == 0
        row = _read_row(db_engine, D1)
        assert row.fed_funds_rate == pytest.approx(5.0)

    def test_fix_mismatches_touches_no_other_column_in_the_row(self, db_engine):
        _insert_row(db_engine, D1, yield_spread=5.0, fed_funds_rate=5.0)
        row_before = dict(_read_full_row(db_engine, D1))

        p1, p2 = _mock_sources(rate_10y=4.5, rate_3m=3.5, fed_funds=3.75)
        with p1, p2:
            exit_code = _run("--fix-mismatches")
        assert exit_code == 0

        row_after = dict(_read_full_row(db_engine, D1))
        for key in row_before:
            if key == "yield_spread_10y3m":
                assert row_after[key] == pytest.approx(1.0)
                continue
            if key == "updated_at":
                continue  # gestionada por trigger, cambia en cualquier UPDATE
            assert row_after[key] == row_before[key], (
                f"columna {key!r} cambió pero no debería: "
                f"{row_before[key]!r} -> {row_after[key]!r}"
            )

    def test_without_flag_mismatches_stay_untouched(self, db_engine):
        _insert_row(db_engine, D1, yield_spread=5.0, fed_funds_rate=5.0)

        p1, p2 = _mock_sources(rate_10y=4.5, rate_3m=3.5, fed_funds=3.75)
        with p1, p2:
            exit_code = _run()

        assert exit_code == 0
        row = _read_row(db_engine, D1)
        assert row.yield_spread_10y3m == pytest.approx(5.0)
        assert row.fed_funds_rate == pytest.approx(5.0)

    def test_fix_mismatches_dry_run_writes_nothing(self, db_engine):
        _insert_row(db_engine, D1, yield_spread=5.0, fed_funds_rate=5.0)

        p1, p2 = _mock_sources(rate_10y=4.5, rate_3m=3.5, fed_funds=3.75)
        with p1, p2:
            exit_code = _run("--fix-mismatches", "--dry-run")

        assert exit_code == 0
        row = _read_row(db_engine, D1)
        assert row.yield_spread_10y3m == pytest.approx(5.0)
        assert row.fed_funds_rate == pytest.approx(5.0)

    def test_fix_mismatches_is_idempotent(self, db_engine, capsys):
        _insert_row(db_engine, D1, yield_spread=5.0, fed_funds_rate=5.0)

        p1, p2 = _mock_sources(rate_10y=4.5, rate_3m=3.5, fed_funds=3.75)
        with p1, p2:
            _run("--fix-mismatches")
            row_after_first = _read_row(db_engine, D1)
            capsys.readouterr()  # descarta la salida de la primera pasada
            exit_code_second = _run("--fix-mismatches")
            row_after_second = _read_row(db_engine, D1)

        assert exit_code_second == 0
        assert row_after_first.yield_spread_10y3m == pytest.approx(1.0)
        assert row_after_second.yield_spread_10y3m == pytest.approx(1.0)
        second_pass_output = capsys.readouterr().out
        assert "Nada que rellenar ni corregir." in second_pass_output
