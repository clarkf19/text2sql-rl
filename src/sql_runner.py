"""Run one model-written SQL query safely (step 12).

Four guards, because the query comes from a model and can be anything:
- the database is opened read-only,
- SQLite's authorizer refuses everything except reading (no PRAGMA, ATTACH, writes, ...),
- the query is stopped after ``timeout_s`` seconds,
- huge values and huge results are refused, so one bad query can't fill the memory.
"""

import re
import sqlite3
import time

from src.prompts import connect_readonly

MAX_ROWS = 200_000  # more rows than this is an error: it is a runaway join, not an answer
MAX_VALUE_BYTES = 10_000_000  # largest single string or blob a query may build

_SQLITE_RECURSIVE = getattr(sqlite3, "SQLITE_RECURSIVE", 33)  # WITH RECURSIVE
_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, _SQLITE_RECURSIVE}

_LEADING_COMMENTS = re.compile(r"(?:\s+|--[^\n]*(?:\n|$)|/\*.*?\*/)*", re.S)


def _authorize(action, *_):
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def _is_select(sql: str) -> bool:
    body = sql[_LEADING_COMMENTS.match(sql).end():]
    return re.match(r"(select|with)\b", body, re.I) is not None


def run_sql(
    db_path: str, sql: str, timeout_s: float = 5.0, max_rows: int = MAX_ROWS
) -> tuple[list[tuple] | None, str | None]:
    """Read-only, SELECT-only. Returns (rows, None) or (None, error_message).

    Any problem with the query is returned as an error message. Only a missing
    database raises (FileNotFoundError), because that is our bug, not the model's.
    """
    if not _is_select(sql):
        return None, "only SELECT queries are allowed"

    con = connect_readonly(db_path)
    try:
        if hasattr(con, "setlimit"):  # Python 3.11+
            con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES)
        con.set_authorizer(_authorize)
        deadline = time.monotonic() + timeout_s
        # sqlite3 has no query timeout: check the clock every 1,000 SQLite instructions
        con.set_progress_handler(lambda: time.monotonic() > deadline, 1000)

        rows = con.execute(sql).fetchmany(max_rows + 1)
        if len(rows) > max_rows:
            return None, f"too many rows (more than {max_rows})"
        return rows, None
    except Exception as e:  # sqlite3 raises several types for bad queries
        if str(e) == "interrupted":
            return None, f"timeout after {timeout_s:g} s"
        return None, f"{type(e).__name__}: {e}"
    finally:
        con.close()
