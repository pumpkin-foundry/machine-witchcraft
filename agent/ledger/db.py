"""SQLite connection management and schema migration for the experiment ledger (Inc 5)."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

SCHEMA_VERSION: Final[int] = 1
MIN_SQLITE_VERSION: Final[tuple[int, int, int]] = (3, 38, 0)
SCHEMA_SQL_PATH: Final[Path] = Path(__file__).resolve().parent / "schema.sql"


def _assert_sqlite_version() -> None:
    if sqlite3.sqlite_version_info < MIN_SQLITE_VERSION:
        raise RuntimeError(
            f"SQLite >= {'.'.join(map(str, MIN_SQLITE_VERSION))} required, "
            f"found {sqlite3.sqlite_version}"
        )


def _split_sql_statements(sql_text: str) -> list[str]:
    """Split comment-stripped SQL on ';' (normative DDL has no triggers)."""
    cleaned_lines = [line for line in sql_text.splitlines() if not line.lstrip().startswith("--")]
    joined = "\n".join(cleaned_lines)
    return [stmt.strip() for stmt in joined.split(";") if stmt.strip()]


def _apply_connection_pragmas(conn: sqlite3.Connection, *, read_only: bool) -> None:
    if not read_only:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA journal_size_limit = 67108864")
    else:
        conn.execute("PRAGMA query_only = ON")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA temp_store = MEMORY")


def _migrate(conn: sqlite3.Connection) -> None:
    row = conn.execute("PRAGMA user_version").fetchone()
    current = int(row[0]) if row else 0
    if current == SCHEMA_VERSION:
        return
    if current > SCHEMA_VERSION:
        raise RuntimeError(
            f"ledger schema version {current} is newer than supported {SCHEMA_VERSION}"
        )

    statements = _split_sql_statements(SCHEMA_SQL_PATH.read_text(encoding="utf-8"))
    now_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    conn.execute("BEGIN IMMEDIATE")
    try:
        for stmt in statements:
            conn.execute(stmt)
        conn.execute(
            "INSERT OR REPLACE INTO schema_migrations (version, applied_at, description) "
            "VALUES (?, ?, ?)",
            (SCHEMA_VERSION, now_utc, "initial ledger"),
        )
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def open_ledger_writer(db_path: Path) -> sqlite3.Connection:
    """Open ``db_path`` for writing with WAL + foreign_keys + schema migration."""
    _assert_sqlite_version()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), isolation_level=None)
    conn.row_factory = sqlite3.Row
    _apply_connection_pragmas(conn, read_only=False)
    _migrate(conn)
    return conn


def open_ledger_reader(db_path: Path) -> sqlite3.Connection:
    """Open ``db_path`` strictly read-only (``mode=ro`` + ``PRAGMA query_only = ON``)."""
    _assert_sqlite_version()
    uri = f"file:{db_path.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, isolation_level=None)
    conn.row_factory = sqlite3.Row
    _apply_connection_pragmas(conn, read_only=True)
    return conn


@contextmanager
def write_transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Explicit ``BEGIN IMMEDIATE ... COMMIT`` transaction context manager."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
