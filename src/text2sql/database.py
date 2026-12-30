"""Build throwaway SQLite databases and run untrusted SELECT queries on them."""

import re
import sqlite3
import time
from collections import Counter

MAX_ROWS = 5000
_READ_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}


def _no_attach(action, *_):
    # ATTACH is the way a script could reach files on disk.
    return sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_ATTACH else sqlite3.SQLITE_OK


def _read_only(action, *_):
    return sqlite3.SQLITE_OK if action in _READ_ACTIONS else sqlite3.SQLITE_DENY


def _set_deadline(conn, seconds):
    end = time.monotonic() + seconds
    conn.set_progress_handler(lambda: time.monotonic() > end, 1000)


def build_database(setup_sql, timeout=2.0):
    """Create an in-memory database, then lock it to read-only."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    try:
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)
        conn.set_authorizer(_no_attach)
        _set_deadline(conn, timeout)
        conn.executescript(setup_sql)
        conn.commit()
        conn.set_authorizer(_read_only)
    except Exception:
        conn.close()
        raise
    return conn


def run_query(conn, sql, timeout=2.0):
    """Return (column names, rows). Raises sqlite3.Error if the query is invalid."""
    _set_deadline(conn, timeout)
    cursor = conn.execute(sql)
    if cursor.description is None:
        raise sqlite3.OperationalError("query returned no result set")
    return [c[0] for c in cursor.description], cursor.fetchmany(MAX_ROWS)


def get_schema(conn):
    """Return the CREATE statements. Row data is never shown to the model."""
    rows = conn.execute("SELECT sql FROM sqlite_master WHERE type IN ('table', 'view') AND sql IS NOT NULL")
    return "\n".join(f"{row[0].strip()};" for row in rows)


def get_layout(conn):
    """Return table and column names, used to spot the same tables in two splits."""
    layout = []
    for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall():
        quoted = table.replace('"', '""')
        columns = conn.execute(f'SELECT * FROM "{quoted}" LIMIT 0').description
        layout.append((table.lower(), tuple(sorted(c[0].lower() for c in columns))))
    return tuple(sorted(layout))


def _normalize(row):
    return tuple(round(v, 4) + 0.0 if isinstance(v, (int, float)) else v for v in row)


def same_result(expected, actual, ordered):
    expected, actual = [_normalize(r) for r in expected], [_normalize(r) for r in actual]
    return expected == actual if ordered else Counter(expected) == Counter(actual)


def is_ordered(sql):
    """True if the outermost query has ORDER BY (one inside parentheses doesn't count)."""
    previous = None
    while previous != sql:
        previous, sql = sql, re.sub(r"\([^()]*\)", " ", sql)
    return re.search(r"\border\s+by\b", sql, flags=re.IGNORECASE) is not None


def score(setup_sql, expected_sql, predicted_sql):
    """Return 'correct', 'wrong_result' or 'invalid_sql'."""
    conn = build_database(setup_sql)
    try:
        _, expected = run_query(conn, expected_sql)
        try:
            _, actual = run_query(conn, predicted_sql)
        except (sqlite3.Error, sqlite3.Warning, ValueError):
            return "invalid_sql"
        ok = same_result(expected, actual, is_ordered(expected_sql))
        return "correct" if ok else "wrong_result"
    finally:
        conn.close()
