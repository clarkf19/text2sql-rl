import sqlite3
import time

import pytest

from src.sql_runner import run_sql

ENDLESS = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT count(*) FROM c"


def test_returns_rows(singer_db):
    assert run_sql(singer_db, "SELECT name FROM singer WHERE age > 40 ORDER BY age") == ([("Rose",), ("Joe",)], None)


def test_no_rows_is_not_an_error(singer_db):
    assert run_sql(singer_db, "SELECT name FROM singer WHERE age > 99") == ([], None)


@pytest.mark.parametrize(
    "sql",
    [
        "WITH old AS (SELECT * FROM singer WHERE age > 40) SELECT count(*) FROM old",
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 2) SELECT max(x) FROM c",
        "-- a comment first\n/* and another */ select 2;",
    ],
)
def test_other_forms_of_select_are_allowed(singer_db, sql):
    assert run_sql(singer_db, sql) == ([(2,)], None)


@pytest.mark.parametrize("sql", ["SELECT nme FROM singer", "SELECT FROM", "SELECT * FROM no_table"])
def test_bad_sql_gives_an_error_message(singer_db, sql):
    rows, error = run_sql(singer_db, sql)
    assert rows is None and error


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "DELETE FROM singer",
        "DROP TABLE singer",
        "UPDATE singer SET age = 1",
        "INSERT INTO singer VALUES (9, 'x', 'y', 1)",
        "CREATE TABLE t (x)",
        "PRAGMA table_info(singer)",
        "ATTACH DATABASE 'other.sqlite' AS other",
        "WITH x AS (SELECT 1) DELETE FROM singer",
        "SELECT 1; DROP TABLE singer",
    ],
)
def test_everything_but_one_select_is_refused(singer_db, sql):
    rows, error = run_sql(singer_db, sql)
    assert rows is None and error
    con = sqlite3.connect(singer_db)
    assert con.execute("SELECT count(*), max(age) FROM singer").fetchone() == (3, 52)
    con.close()


def test_slow_query_is_stopped(singer_db):
    start = time.monotonic()
    rows, error = run_sql(singer_db, ENDLESS, timeout_s=0.3)
    assert rows is None and "timeout" in error
    assert time.monotonic() - start < 3


def test_huge_result_is_refused(singer_db):
    rows, error = run_sql(singer_db, "SELECT * FROM singer", max_rows=2)
    assert rows is None and "too many rows" in error


def test_missing_database_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_sql(str(tmp_path / "missing.sqlite"), "SELECT 1")
