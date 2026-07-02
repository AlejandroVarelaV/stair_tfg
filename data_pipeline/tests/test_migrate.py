"""Tests for database/migrate.py — runner correctness and safety properties.

These tests create and drop real (throwaway) PostgreSQL databases, so they
are marked @pytest.mark.slow to allow deselection with -m "not slow".
"""
from __future__ import annotations

import subprocess
import uuid
from pathlib import Path

import psycopg2
import pytest

from database.migrate import MigrationError, run_migrations

pytestmark = pytest.mark.slow

REAL_MIGRATIONS_DIR = Path(__file__).parents[2] / "database" / "migrations"


# ── fixture ──────────────────────────────────────────────────────────────────

@pytest.fixture()
def throwaway_db():
    """Create a unique PostgreSQL database, yield its URL, always drop it."""
    dbname = f"migtest_{uuid.uuid4().hex[:8]}"
    subprocess.run(["createdb", dbname], check=True)
    url = f"postgresql:///{dbname}"
    try:
        yield url
    finally:
        subprocess.run(["dropdb", "--if-exists", dbname], check=False)


# ── helpers ───────────────────────────────────────────────────────────────────

def _ledger_rows(db_url: str) -> list[str]:
    """Return list of version strings recorded in schema_migrations."""
    conn = psycopg2.connect(db_url)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT version FROM public.schema_migrations ORDER BY version;")
            return [r[0] for r in cur.fetchall()]
    finally:
        conn.close()


def _table_exists(db_url: str, table: str) -> bool:
    conn = psycopg2.connect(db_url)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM information_schema.tables"
                " WHERE table_schema='public' AND table_name=%s;",
                (table,),
            )
            return cur.fetchone() is not None
    finally:
        conn.close()


# ── tests ─────────────────────────────────────────────────────────────────────

def test_applies_all(throwaway_db):
    """Fresh DB: run_migrations applies every .sql file and records each one."""
    sql_files = sorted(REAL_MIGRATIONS_DIR.glob("*.sql"))
    assert sql_files, "No migration files found — check REAL_MIGRATIONS_DIR path"

    summary = run_migrations(throwaway_db, migrations_dir=REAL_MIGRATIONS_DIR)

    assert summary["applied"] == len(sql_files)
    assert summary["skipped"] == 0

    recorded = _ledger_rows(throwaway_db)
    assert len(recorded) == len(sql_files)
    assert recorded == [f.name for f in sql_files]


def test_idempotent(throwaway_db):
    """Second run on an already-migrated DB: applied=0, ledger unchanged."""
    run_migrations(throwaway_db, migrations_dir=REAL_MIGRATIONS_DIR)
    rows_after_first = _ledger_rows(throwaway_db)

    summary = run_migrations(throwaway_db, migrations_dir=REAL_MIGRATIONS_DIR)

    assert summary["applied"] == 0
    assert summary["skipped"] == len(rows_after_first)
    assert _ledger_rows(throwaway_db) == rows_after_first


def test_failure_aborts_without_recording(throwaway_db, tmp_path):
    """A broken migration: only preceding good ones are recorded; runner stops."""
    (tmp_path / "001_ok.sql").write_text(
        "CREATE TABLE _test_a (id SERIAL PRIMARY KEY);\n"
    )
    (tmp_path / "002_broken.sql").write_text(
        # References a table that does not exist → will raise an error
        "INSERT INTO _nonexistent_table (col) VALUES (1);\n"
    )
    (tmp_path / "003_ok.sql").write_text(
        "CREATE TABLE _test_c (id SERIAL PRIMARY KEY);\n"
    )

    with pytest.raises(MigrationError, match="002_broken"):
        run_migrations(throwaway_db, migrations_dir=tmp_path)

    recorded = _ledger_rows(throwaway_db)
    assert recorded == ["001_ok.sql"], f"Expected only 001_ok.sql, got {recorded}"
    assert not _table_exists(throwaway_db, "_test_c"), "_test_c must not exist (runner stopped)"


def test_drift_detected(throwaway_db, tmp_path):
    """Modifying an already-applied file causes MigrationError; ledger untouched."""
    mig = tmp_path / "001_stable.sql"
    mig.write_text("CREATE TABLE _drift_test (id SERIAL PRIMARY KEY);\n")
    (tmp_path / "002_extra.sql").write_text(
        "CREATE TABLE _drift_extra (id SERIAL PRIMARY KEY);\n"
    )

    run_migrations(throwaway_db, migrations_dir=tmp_path)
    rows_before = _ledger_rows(throwaway_db)
    assert len(rows_before) == 2

    # Mutate the already-applied file (changes SHA-256)
    mig.write_text("CREATE TABLE _drift_test (id SERIAL PRIMARY KEY); -- changed\n")

    with pytest.raises(MigrationError, match="drift"):
        run_migrations(throwaway_db, migrations_dir=tmp_path)

    assert _ledger_rows(throwaway_db) == rows_before, "Ledger must not change on drift"
