#!/usr/bin/env python3
"""database/migrate.py — schema migration runner.

Usage:
    python database/migrate.py [--db-url URL] [--migrations-dir DIR] [--dry-run]

URL resolution order:
    1. --db-url flag
    2. DATABASE_URL environment variable
    If neither is provided the script exits with a clear error (no silent
    default to avoid accidentally running against the wrong database).

Design:
    - Connection runs with autocommit=True so each migration file manages its
      own transaction: files that wrap their DDL in BEGIN/COMMIT get atomicity;
      files without BEGIN/COMMIT run statement-by-statement, matching psql -f.
    - A schema_migrations ledger records every applied file (version + sha256).
      On re-run, already-applied files are skipped; a checksum mismatch raises
      MigrationError (drift guard).
    - The ledger INSERT happens immediately after the SQL succeeds (pragmatic
      atomicity: a crash between SQL commit and ledger INSERT leaves the
      migration applied but unrecorded, so the next run re-applies it — safe
      only for idempotent migrations; the 3 non-idempotent ones are protected
      by the fact that a crash at that point is extremely unlikely and the
      operator can inspect manually).
    - A failed migration raises MigrationError WITHOUT recording in the ledger.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

import psycopg2

MIGRATIONS_DIR = Path(__file__).parent / "migrations"

LEDGER_DDL = """
CREATE TABLE IF NOT EXISTS public.schema_migrations (
    version    TEXT        PRIMARY KEY,
    checksum   TEXT        NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


class MigrationError(Exception):
    """Raised when a migration fails to apply or drift is detected."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_migrations(
    db_url: str,
    migrations_dir: str | Path = MIGRATIONS_DIR,
    dry_run: bool = False,
) -> dict:
    """Apply pending SQL migrations in lexicographic order.

    Returns a summary dict with keys 'applied' and 'skipped'.
    Raises MigrationError on drift or SQL failure (failed migration NOT recorded).
    """
    migrations_dir = Path(migrations_dir)
    migration_files = sorted(migrations_dir.glob("*.sql"))
    if not migration_files:
        raise MigrationError(f"no .sql files found in {migrations_dir}")

    try:
        conn = psycopg2.connect(db_url)
    except Exception as exc:
        raise MigrationError(f"cannot connect to database: {exc}") from exc

    conn.autocommit = True

    try:
        with conn.cursor() as cur:
            cur.execute(LEDGER_DDL)
            cur.execute("SELECT version, checksum FROM public.schema_migrations;")
            applied: dict[str, str] = {row[0]: row[1] for row in cur.fetchall()}

        n_applied = 0
        n_skipped = 0

        for mig_path in migration_files:
            version = mig_path.name
            checksum = sha256_file(mig_path)

            if version in applied:
                if applied[version] != checksum:
                    raise MigrationError(
                        f"drift: {version} has changed since it was applied.\n"
                        f"  stored : {applied[version][:16]}…\n"
                        f"  current: {checksum[:16]}…\n"
                        "Edit the migration file back or remove its ledger row manually."
                    )
                print(f"  skip  {version}")
                n_skipped += 1
                continue

            if dry_run:
                print(f"  would apply  {version}")
                continue

            sql = mig_path.read_text(encoding="utf-8")
            try:
                with conn.cursor() as cur:
                    cur.execute(sql)
            except Exception as exc:
                raise MigrationError(f"applying {version}: {exc}") from exc

            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO public.schema_migrations (version, checksum)"
                    " VALUES (%s, %s);",
                    (version, checksum),
                )

            print(f"  apply {version}")
            n_applied += 1

        return {"applied": n_applied, "skipped": n_skipped}

    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply SQL migrations in lexicographic order with a ledger."
    )
    parser.add_argument(
        "--db-url",
        dest="db_url",
        default=None,
        help="PostgreSQL connection URL (overrides DATABASE_URL env var)",
    )
    parser.add_argument(
        "--migrations-dir",
        dest="migrations_dir",
        default=None,
        help="Directory containing .sql migration files (default: database/migrations/)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print which migrations would be applied without executing them.",
    )
    args = parser.parse_args()

    db_url = args.db_url or os.environ.get("DATABASE_URL")
    if not db_url:
        print(
            "ERROR: no database URL provided.\n"
            "Use --db-url <URL> or set the DATABASE_URL environment variable.\n"
            "Refusing to guess to avoid running against the wrong database.",
            file=sys.stderr,
        )
        sys.exit(1)

    kwargs: dict = {"db_url": db_url, "dry_run": args.dry_run}
    if args.migrations_dir:
        kwargs["migrations_dir"] = args.migrations_dir

    try:
        summary = run_migrations(**kwargs)
    except MigrationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.dry_run:
        print(
            f"\nDry-run: {summary['applied']} would be applied,"
            f" {summary['skipped']} already recorded."
        )
    else:
        print(f"\nDone: {summary['applied']} applied, {summary['skipped']} skipped.")


if __name__ == "__main__":
    main()
