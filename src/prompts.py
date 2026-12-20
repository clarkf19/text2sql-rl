"""Turn a SQLite database and a question into the prompt the model sees.

The prompt shows the schema as the database's own CREATE TABLE statements
(with padding and commented-out lines removed),
followed by a few example rows per table, then the question and the answer
format (think inside <think>...</think>, answer in a ```sql block).

If the prompt is longer than ``max_tokens``, it is shrunk in this order:
1. drop the example rows,
2. keep only the tables the question seems to mention (plus the tables they
   reference through foreign keys), with example rows,
3. the same tables without example rows.
If even that is too long, the smallest prompt is returned with ``fits=False``
so the caller can count and report it.

Usage on Kaggle, with the real tokenizer:

    result = build_prompt(spider_db_path(DB_ROOT, ex["db_id"]), ex["question"],
                          count_tokens=lambda s: len(tokenizer.encode(s)))
    result.messages  # -> [{"role": "system", ...}, {"role": "user", ...}]
"""

import functools
import math
import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

SYSTEM_PROMPT = (
    "You are an expert at writing SQLite queries. "
    "Given a database schema and a question, write one SQLite query that answers the question."
)

ANSWER_FORMAT = (
    "Think briefly inside <think>...</think>, then write one SQLite query that answers "
    "the question inside a ```sql block."
)
ANSWER_FORMAT_NO_THINK = "Write one SQLite query that answers the question inside a ```sql block."  # step 29


@dataclass
class PromptResult:
    messages: list[dict]  # chat messages: system, then user
    tables: list[str]  # tables shown in the prompt, in schema order
    n_rows: int  # example rows per table actually shown
    n_tokens: int  # length of system + user text, as counted by count_tokens
    fits: bool  # n_tokens <= max_tokens


def spider_db_path(db_root: str, db_id: str) -> str:
    """Spider and BIRD keep each database at <root>/<db_id>/<db_id>.sqlite."""
    return os.path.join(db_root, db_id, f"{db_id}.sqlite")


def connect_readonly(db_path: str) -> sqlite3.Connection:
    """Open a database read-only; invalid UTF-8 text is replaced instead of crashing."""
    if not os.path.exists(db_path):
        raise FileNotFoundError(db_path)
    con = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    return con


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _compact_create(create_sql: str) -> str:
    """Drop full-line SQL comments and blank lines, and squeeze runs of spaces.
    BIRD's schemas pad columns with dozens of spaces and keep commented-out columns."""
    lines = []
    for line in create_sql.strip().splitlines():
        line = " ".join(line.split())
        if line and not line.startswith("--"):
            lines.append(line)
    return "\n".join(lines).rstrip(";") + ";"


@dataclass(frozen=True)
class _DbInfo:
    tables: list[tuple[str, str]]  # (name, compacted CREATE statement)
    columns: dict[str, list[str]]
    references: dict[str, list[str]]  # table -> tables it references by foreign key


@functools.lru_cache(maxsize=256)
def _load_db_info(abs_path: str, mtime_ns: int, size: int) -> _DbInfo:
    con = connect_readonly(abs_path)
    try:
        tables = [
            (name, _compact_create(sql))
            for name, sql in con.execute(
                "SELECT name, sql FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
            ).fetchall()
        ]
        columns = {name: [row[1] for row in con.execute(f"PRAGMA table_info({_quote(name)})")] for name, _ in tables}
        references = {
            name: [str(fk[2]) for fk in con.execute(f"PRAGMA foreign_key_list({_quote(name)})")] for name, _ in tables
        }
        return _DbInfo(tables, columns, references)
    finally:
        con.close()


def _db_info(db_path: str) -> _DbInfo:
    """Schema facts for a database, cached until the file changes."""
    if not os.path.exists(db_path):
        raise FileNotFoundError(db_path)
    st = os.stat(db_path)
    return _load_db_info(os.path.abspath(db_path), st.st_mtime_ns, st.st_size)


def get_tables(db_path: str) -> list[tuple[str, str]]:
    """(table name, compacted CREATE TABLE statement) for every user table, in creation order."""
    return list(_db_info(db_path).tables)


def _format_value(value, max_value_chars: int) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bytes):
        return "<blob>"
    text = " ".join(str(value).split())  # one line per row
    if len(text) > max_value_chars:
        text = text[:max_value_chars] + "…"
    return text


def format_schema(
    db_path: str,
    n_rows: int = 3,
    tables: list[str] | None = None,
    max_value_chars: int = 50,
) -> str:
    """CREATE TABLE statements, each followed by up to n_rows example rows."""
    con = connect_readonly(db_path)
    try:
        blocks = []
        for name, create_sql in get_tables(db_path):
            if tables is not None and name not in tables:
                continue
            block = create_sql
            if n_rows > 0:
                cur = con.execute(f"SELECT * FROM {_quote(name)} LIMIT ?", (n_rows,))
                rows = cur.fetchall()
                if rows:
                    header = " | ".join(col[0] for col in cur.description)
                    lines = [" | ".join(_format_value(v, max_value_chars) for v in row) for row in rows]
                    block += f"\n/* {len(rows)} example rows from {name}:\n{header}\n" + "\n".join(lines) + "\n*/"
            blocks.append(block)
        return "\n\n".join(blocks)
    finally:
        con.close()


def _question_words(question: str) -> set[str]:
    words = set()
    for word in re.findall(r"[a-z0-9_]+", question.lower()):
        for part in [word, *word.split("_")]:
            if part:
                words.add(part)
                if len(part) > 3 and part.endswith("s"):
                    words.add(part[:-1])  # singers -> singer
    return words


def _mentioned(identifier: str, words: set[str], question: str) -> bool:
    ident = identifier.lower()
    return ident in words or ident.replace("_", " ") in question.lower()


def pick_relevant_tables(db_path: str, question: str) -> list[str]:
    """Tables whose name or a column name appears in the question, plus the tables
    those reference through foreign keys. Falls back to all tables if none match."""
    words = _question_words(question)
    info = _db_info(db_path)
    names = [name for name, _ in info.tables]
    picked = set()
    for name in names:
        if _mentioned(name, words, question) or any(_mentioned(c, words, question) for c in info.columns[name]):
            picked.add(name)
    if not picked:
        return names
    lower_names = {n.lower(): n for n in names}
    for name in list(picked):
        for ref in info.references[name]:
            target = lower_names.get(ref.lower())
            if target:
                picked.add(target)
    return [n for n in names if n in picked]


def _rough_token_count(text: str) -> int:
    return math.ceil(len(text) / 3.5)


def build_prompt(
    db_path: str,
    question: str,
    n_rows: int = 3,
    max_tokens: int = 1500,
    count_tokens: Callable[[str], int] | None = None,
    tables: list[str] | None = None,
    max_value_chars: int = 50,
    evidence: str | None = None,
    think: bool = True,
) -> PromptResult:
    """Build the chat messages for one question, shrinking the schema if it is too long.

    count_tokens should be the model's tokenizer (e.g. lambda s: len(tokenizer.encode(s)));
    without it a rough estimate of 3.5 characters per token is used.
    tables, if given, limits the prompt to those tables (no further shrinking by relevance).
    evidence is BIRD's per-question hint; it is shown as "Hint: ..." before the question.
    think=False leaves out the request to think inside <think>...</think> first.
    """
    count = count_tokens or _rough_token_count
    all_tables = [name for name, _ in get_tables(db_path)]

    if tables is not None:
        attempts = [(tables, n_rows), (tables, 0)]
    else:
        relevant = pick_relevant_tables(db_path, question)
        attempts = [(all_tables, n_rows), (all_tables, 0), (relevant, n_rows), (relevant, 0)]

    result = None
    for use_tables, rows in attempts:
        schema = format_schema(db_path, n_rows=rows, tables=use_tables, max_value_chars=max_value_chars)
        hint = f"Hint: {evidence}\n\n" if evidence else ""
        user = f"Database schema:\n\n{schema}\n\n{hint}Question: {question}\n\n{ANSWER_FORMAT if think else ANSWER_FORMAT_NO_THINK}"
        n_tokens = count(SYSTEM_PROMPT + "\n" + user)
        result = PromptResult(
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
            tables=[t for t in all_tables if t in use_tables],
            n_rows=rows,
            n_tokens=n_tokens,
            fits=n_tokens <= max_tokens,
        )
        if result.fits:
            return result
    return result
