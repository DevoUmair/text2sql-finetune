import sqlite3

import pytest

from text2sql.database import build_database, get_layout, get_schema, is_ordered, run_query, score
from text2sql.prompts import build_messages, extract_sql

SETUP = "CREATE TABLE t (id INTEGER, name TEXT); INSERT INTO t VALUES (1,'a'),(2,'b'),(3,'b');"


@pytest.mark.parametrize(
    "predicted, outcome",
    [
        ("SELECT name FROM t WHERE id > 1", "correct"),
        ("SELECT name AS n FROM t WHERE name = 'b'", "correct"),
        ("SELECT DISTINCT name FROM t WHERE id > 1", "wrong_result"),
        ("SELECT missing FROM t", "invalid_sql"),
        ("SELECT 1; SELECT 2", "invalid_sql"),
        ("", "invalid_sql"),
        ("I am not sure", "invalid_sql"),
    ],
)
def test_score(predicted, outcome):
    assert score(SETUP, "SELECT name FROM t WHERE id > 1", predicted) == outcome


def test_row_order_only_matters_with_order_by():
    backwards = "SELECT id FROM t ORDER BY id DESC"
    assert score(SETUP, "SELECT id FROM t", backwards) == "correct"
    assert score(SETUP, "SELECT id FROM t ORDER BY id", backwards) == "wrong_result"
    assert not is_ordered("SELECT * FROM (SELECT id FROM t ORDER BY id)")


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE t",
        "DELETE FROM t",
        "UPDATE t SET id = 0",
        "INSERT INTO t VALUES (4, 'c')",
        "ATTACH 'other.db' AS other",
        "PRAGMA writable_schema = 1",
    ],
)
def test_writes_are_blocked(sql):
    conn = build_database(SETUP)
    with pytest.raises(sqlite3.Error):
        run_query(conn, sql)
    assert run_query(conn, "SELECT count(*) FROM t")[1] == [(3,)]


def test_setup_cannot_open_files(tmp_path):
    target = tmp_path / "x.db"
    with pytest.raises(sqlite3.Error):
        build_database(f"ATTACH '{target}' AS x; CREATE TABLE x.t (id INTEGER);")
    assert not target.exists()


def test_endless_query_is_stopped():
    conn = build_database(SETUP)
    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n"
    with pytest.raises(sqlite3.OperationalError, match="interrupted"):
        run_query(conn, endless, timeout=0.2)


@pytest.mark.parametrize(
    "reply",
    [
        "SELECT 1;",
        "```sql\nSELECT 1;\n```",
        "Here it is:\n```\nSELECT 1\n```\nDone.",
        "<think>\n\n</think>\n\nSELECT 1",
    ],
)
def test_extract_sql(reply):
    assert extract_sql(reply) == "SELECT 1"


def test_prompt_shows_schema_but_not_rows():
    text = str(build_messages(get_schema(build_database(SETUP)), "How many rows?"))
    assert "CREATE TABLE t" in text and "INSERT" not in text


def test_layout_ignores_case_and_column_order():
    other = build_database("CREATE TABLE T (NAME TEXT, ID INTEGER)")
    assert get_layout(build_database(SETUP)) == get_layout(other) == (("t", ("id", "name")),)
