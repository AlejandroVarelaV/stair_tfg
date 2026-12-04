"""
data_pipeline/tests/test_storage.py
=====================================
Tests for data_pipeline/tasks/storage.py — store_in_db UPSERT semantics.

[N3] The important test here (TestPreserveOnNullUpsert) exercises a real
Postgres UPSERT: it must FAIL against the pre-N3 code (plain
`col = EXCLUDED.col` for every column), because a second store_in_db call
carrying fed_funds_rate=None for a date that already has a good value would
overwrite it with NULL. It must PASS once storage.py uses
COALESCE(EXCLUDED.col, table.col) for _preserve_on_null_cols.

Requires a real Postgres reachable at DATABASE_URL (default
"postgresql:///market_data", same as the rest of the suite — see
conftest.py). Skips if unreachable. Uses a dedicated, unmistakable test
ticker and always deletes its rows in a finally block — store_in_db commits
internally (engine.begin() per call), so an external rollback-only
transaction (like test_shap.py's db_txn) cannot be used here; cleanup has to
be an explicit DELETE.
"""

from __future__ import annotations

import os
from datetime import date

import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from data_pipeline.tasks.storage import store_in_db

DB_URL = os.environ.get("DATABASE_URL", "postgresql:///market_data")
TEST_TICKER = "ZZTEST_N3_STORAGE"
TEST_DATE = date(2020, 1, 15)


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
            text("DELETE FROM market_features WHERE ticker = :ticker"),
            {"ticker": TEST_TICKER},
        )
    engine.dispose()


def _minimal_df(**overrides) -> pd.DataFrame:
    """Fila mínima válida (satisface adj_close NOT NULL y los defaults de
    dividend_amount/split_coefficient) indexada por fecha, como espera
    store_in_db (llama a df.reset_index() dentro)."""
    row = {
        "adj_close": 100.0,
        "dividend_amount": 0.0,
        "split_coefficient": 1.0,
    }
    row.update(overrides)
    df = pd.DataFrame([row], index=pd.DatetimeIndex([TEST_DATE], name="date"))
    return df


class TestPreserveOnNullUpsert:
    """[N3] Un fetch fallido (columna en None) no debe borrar un valor bueno
    ya persistido para esa misma fecha."""

    def test_null_fed_funds_rate_does_not_overwrite_existing_value(self, db_engine):
        # Día 1: fetch de FEDFUNDS exitoso — se persiste un valor real.
        good_df = _minimal_df(fed_funds_rate=3.5)
        store_in_db.fn(
            featured_data={TEST_TICKER: good_df},
            db_url=DB_URL,
        )

        with db_engine.connect() as conn:
            stored = conn.execute(
                text(
                    "SELECT fed_funds_rate FROM market_features "
                    "WHERE ticker = :t AND date = :d"
                ),
                {"t": TEST_TICKER, "d": TEST_DATE},
            ).scalar()
        assert stored == pytest.approx(3.5)

        # Día 2: el mismo día se reprocesa (p.ej. reprocesado de varios días
        # hacia atrás) y esta vez el fetch de FEDFUNDS falla — la columna
        # llega en None, tal y como hace compute_macro_features cuando
        # fedfunds_daily is None.
        failed_df = _minimal_df(fed_funds_rate=None, adj_close=101.0)
        store_in_db.fn(
            featured_data={TEST_TICKER: failed_df},
            db_url=DB_URL,
        )

        with db_engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT fed_funds_rate, adj_close FROM market_features "
                    "WHERE ticker = :t AND date = :d"
                ),
                {"t": TEST_TICKER, "d": TEST_DATE},
            ).one()

        # El valor bueno de fed_funds_rate debe seguir ahí — un fallo
        # transitorio de FRED no debe destruir un dato histórico ya bueno.
        assert row.fed_funds_rate == pytest.approx(3.5), (
            "fed_funds_rate fue sobrescrito con NULL por un fetch fallido — "
            "el UPSERT no está preservando el valor previo (N3)."
        )
        # El resto de columnas sí se actualiza con normalidad.
        assert row.adj_close == pytest.approx(101.0)

    def test_null_yield_spread_does_not_overwrite_existing_value(self, db_engine):
        good_df = _minimal_df(yield_spread_10y3m=0.75)
        store_in_db.fn(featured_data={TEST_TICKER: good_df}, db_url=DB_URL)

        failed_df = _minimal_df(yield_spread_10y3m=None)
        store_in_db.fn(featured_data={TEST_TICKER: failed_df}, db_url=DB_URL)

        with db_engine.connect() as conn:
            stored = conn.execute(
                text(
                    "SELECT yield_spread_10y3m FROM market_features "
                    "WHERE ticker = :t AND date = :d"
                ),
                {"t": TEST_TICKER, "d": TEST_DATE},
            ).scalar()
        assert stored == pytest.approx(0.75)

    def test_real_value_still_overwrites_previous_value(self, db_engine):
        """La protección solo bloquea NULL — un fetch exitoso con un valor
        distinto (revisión de FRED, o simplemente un valor nuevo) sí debe
        sobrescribir, como antes."""
        store_in_db.fn(
            featured_data={TEST_TICKER: _minimal_df(fed_funds_rate=3.5)},
            db_url=DB_URL,
        )
        store_in_db.fn(
            featured_data={TEST_TICKER: _minimal_df(fed_funds_rate=4.25)},
            db_url=DB_URL,
        )

        with db_engine.connect() as conn:
            stored = conn.execute(
                text(
                    "SELECT fed_funds_rate FROM market_features "
                    "WHERE ticker = :t AND date = :d"
                ),
                {"t": TEST_TICKER, "d": TEST_DATE},
            ).scalar()
        assert stored == pytest.approx(4.25)

    def test_unprotected_column_null_does_overwrite(self, db_engine):
        """Columnas fuera de _preserve_on_null_cols mantienen el
        comportamiento normal: un None sí sobrescribe (p.ej. una feature
        calculada localmente que legítimamente pasa a NULL)."""
        store_in_db.fn(
            featured_data={TEST_TICKER: _minimal_df(rsi_14=55.0)},
            db_url=DB_URL,
        )
        store_in_db.fn(
            featured_data={TEST_TICKER: _minimal_df(rsi_14=None)},
            db_url=DB_URL,
        )

        with db_engine.connect() as conn:
            stored = conn.execute(
                text(
                    "SELECT rsi_14 FROM market_features "
                    "WHERE ticker = :t AND date = :d"
                ),
                {"t": TEST_TICKER, "d": TEST_DATE},
            ).scalar()
        assert stored is None
