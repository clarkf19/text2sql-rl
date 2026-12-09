import os
import sqlite3

import pytest

from src.prompts import (
    SYSTEM_PROMPT,
    build_prompt,
    connect_readonly,
    format_schema,
    get_tables,
    pick_relevant_tables,
    spider_db_path,
)


@pytest.fixture
def db_path(tmp_path):
    """A small concert database shaped like a Spider database."""
    path = tmp_path / "concert_singer.sqlite"
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE stadium (stadium_id INTEGER PRIMARY KEY, name TEXT, capacity INTEGER);
        CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, country TEXT, age INTEGER);
        CREATE TABLE concert (
            concert_id INTEGER PRIMARY KEY, concert_name TEXT,
            stadium_id INTEGER REFERENCES stadium(stadium_id)
        );
        CREATE TABLE singer_in_concert (
            concert_id INTEGER REFERENCES concert(concert_id),
            singer_id INTEGER REFERENCES singer(singer_id)
        );
        CREATE TABLE "Car Names" (make_id INTEGER, model TEXT, photo BLOB);
        """
    )
    con.executemany(
        "INSERT INTO singer VALUES (?, ?, ?, ?)",
        [
            (1, "Joe Sharp", "Netherlands", 52),
            (2, "Timbaland", "United States", 32),
            (3, "Justin Brown", "France", 29),
            (4, "Rose White", "France", 41),
            (5, "John Nizinik", "France", 43),
        ],
    )
    con.execute("INSERT INTO stadium VALUES (1, 'Stark''s Park', 10104)")
    con.execute("INSERT INTO concert VALUES (1, 'Auditions', 1)")
    con.execute("INSERT INTO \"Car Names\" VALUES (1, NULL, X'00FF')")
    con.commit()
    con.close()
    return str(path)


def example_lines(schema_text, table):
    """The data lines shown under '/* N example rows from <table>:', header excluded."""
    lines = schema_text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("/*") and f"from {table}:" in l)
    end = next(i for i in range(start, len(lines)) if lines[i] == "*/")
    return lines[start + 2 : end]


def user_text(result):
    return result.messages[1]["content"]


# --- basic content -------------------------------------------------------


def test_prompt_contains_every_table_and_the_question(db_path):
    result = build_prompt(db_path, "How many singers are there?")
    text = user_text(result)
    for table in ["stadium", "singer", "concert", "singer_in_concert", "Car Names"]:
        assert table in text
    assert "How many singers are there?" in text
    assert result.tables == ["stadium", "singer", "concert", "singer_in_concert", "Car Names"]


def test_schema_uses_the_original_create_table_statements(db_path):
    schema = format_schema(db_path, n_rows=0)
    assert "CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, country TEXT, age INTEGER);" in schema
    assert "REFERENCES stadium(stadium_id)" in schema


def test_get_tables_skips_sqlite_internal_tables(db_path):
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE t_auto (id INTEGER PRIMARY KEY AUTOINCREMENT)")  # creates sqlite_sequence
    con.commit()
    con.close()
    names = [name for name, _ in get_tables(db_path)]
    assert "sqlite_sequence" not in names
    assert "t_auto" in names


def test_messages_are_system_then_user(db_path):
    result = build_prompt(db_path, "How many singers are there?")
    assert [m["role"] for m in result.messages] == ["system", "user"]
    assert result.messages[0]["content"] == SYSTEM_PROMPT
    text = user_text(result)
    assert "<think>" in text and "```sql" in text
    assert text.index("Question:") > text.index("CREATE TABLE")


def test_create_statements_are_compacted(tmp_path):
    path = tmp_path / "padded.sqlite"
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE t\n(\n    id          INTEGER     not null\n        primary key,\n"
        "--     old_col   REAL  null,\n    `Full Name`     TEXT    null\n)"
    )
    con.close()
    schema = format_schema(str(path), n_rows=0)
    assert schema == "CREATE TABLE t\n(\nid INTEGER not null\nprimary key,\n`Full Name` TEXT null\n);"


def test_bird_evidence_is_included_before_the_question(db_path):
    result = build_prompt(db_path, "Who is oldest?", evidence="oldest refers to MAX(age)")
    text = user_text(result)
    assert "Hint: oldest refers to MAX(age)" in text
    assert text.index("Hint:") < text.index("Question:")


def test_no_hint_line_without_evidence(db_path):
    assert "Hint:" not in user_text(build_prompt(db_path, "Who is oldest?"))


def test_schema_changes_are_seen_after_the_file_changes(db_path):
    format_schema(db_path, n_rows=0)  # fills any cache
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE added_later (x INTEGER)")
    con.commit()
    con.close()
    assert "added_later" in format_schema(db_path, n_rows=0)


# --- example rows ----------------------------------------------------------


def test_example_rows_are_capped_at_n_rows(db_path):
    schema = format_schema(db_path, n_rows=3)
    assert "/* 3 example rows from singer:" in schema
    rows = example_lines(schema, "singer")
    assert rows == [
        "1 | Joe Sharp | Netherlands | 52",
        "2 | Timbaland | United States | 32",
        "3 | Justin Brown | France | 29",
    ]


def test_example_rows_have_a_column_header(db_path):
    schema = format_schema(db_path, n_rows=3)
    lines = schema.splitlines()
    i = lines.index("/* 3 example rows from singer:")
    assert lines[i + 1] == "singer_id | name | country | age"


def test_no_example_rows_when_n_rows_is_zero(db_path):
    schema = format_schema(db_path, n_rows=0)
    assert "example rows" not in schema


def test_empty_table_shows_no_example_block(db_path):
    schema = format_schema(db_path, n_rows=3)
    assert "example rows from singer_in_concert" not in schema


def test_long_values_are_truncated(db_path):
    con = sqlite3.connect(db_path)
    con.execute("UPDATE stadium SET name = ?", ("x" * 200,))
    con.commit()
    con.close()
    schema = format_schema(db_path, n_rows=3, max_value_chars=50)
    assert "x" * 51 not in schema
    assert "x" * 50 + "…" in schema


def test_null_and_blob_values_are_readable(db_path):
    rows = example_lines(format_schema(db_path, n_rows=3), "Car Names")
    assert rows == ["1 | NULL | <blob>"]


def test_table_name_with_a_space_works(db_path):
    schema = format_schema(db_path, n_rows=3)
    assert 'CREATE TABLE "Car Names"' in schema
    assert "/* 1 example rows from Car Names:" in schema


def test_invalid_utf8_text_does_not_crash(db_path):
    con = sqlite3.connect(db_path)
    con.execute("UPDATE singer SET name = CAST(X'4A6FFF65' AS TEXT) WHERE singer_id = 1")
    con.commit()
    con.close()
    rows = example_lines(format_schema(db_path, n_rows=1), "singer")
    assert rows[0].startswith("1 | Jo")


# --- length budget ---------------------------------------------------------


def test_fits_without_changes_when_under_budget(db_path):
    result = build_prompt(db_path, "How many singers are there?", max_tokens=100_000)
    assert result.fits and result.n_rows == 3 and len(result.tables) == 5


def test_drops_example_rows_first_when_over_budget(db_path):
    question = "How many singers are there?"
    full = build_prompt(db_path, question, n_rows=3, max_tokens=100_000).n_tokens
    no_rows = build_prompt(db_path, question, n_rows=0, max_tokens=100_000).n_tokens
    assert no_rows < full
    result = build_prompt(db_path, question, n_rows=3, max_tokens=no_rows)
    assert result.fits
    assert result.n_rows == 0
    assert len(result.tables) == 5


def test_keeps_only_relevant_tables_when_still_over_budget(db_path):
    question = "How many singers are there?"
    only_singer = build_prompt(db_path, question, n_rows=0, max_tokens=100_000, tables=["singer"]).n_tokens
    result = build_prompt(db_path, question, n_rows=3, max_tokens=only_singer)
    assert result.fits
    assert result.tables == ["singer"]
    assert "CREATE TABLE stadium" not in user_text(result)


def test_reports_when_nothing_fits(db_path):
    result = build_prompt(db_path, "How many singers are there?", max_tokens=5)
    assert not result.fits
    assert result.messages[1]["content"]  # still returns the smallest prompt


def test_uses_the_given_token_counter(db_path):
    calls = []

    def count(text):
        calls.append(text)
        return 7

    result = build_prompt(db_path, "How many singers are there?", count_tokens=count)
    assert calls
    assert result.n_tokens == 7


# --- relevant tables -------------------------------------------------------


def test_relevant_tables_match_plural_table_names(db_path):
    assert pick_relevant_tables(db_path, "How many singers are there?") == ["singer"]


def test_relevant_tables_match_column_names(db_path):
    assert "stadium" in pick_relevant_tables(db_path, "Which venue has the biggest capacity?")


def test_relevant_tables_add_the_tables_they_reference(db_path):
    tables = pick_relevant_tables(db_path, "List every concert_name")
    assert "concert" in tables
    assert "stadium" in tables  # concert.stadium_id references stadium


def test_relevant_tables_do_not_match_parts_of_a_table_name(db_path):
    # "singer" must not pull in singer_in_concert just because the name contains it
    assert "singer_in_concert" not in pick_relevant_tables(db_path, "How many singers are there?")


def test_relevant_tables_fall_back_to_all_when_nothing_matches(db_path):
    assert len(pick_relevant_tables(db_path, "Zzz qqq?")) == 5


# --- safety and paths ------------------------------------------------------


def test_connection_is_read_only(db_path):
    con = connect_readonly(db_path)
    with pytest.raises(sqlite3.OperationalError):
        con.execute("INSERT INTO singer VALUES (9, 'x', 'y', 1)")
    con.close()


def test_building_a_prompt_does_not_change_the_database(db_path):
    before = open(db_path, "rb").read()
    build_prompt(db_path, "How many singers are there?")
    assert open(db_path, "rb").read() == before


def test_missing_database_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_prompt(str(tmp_path / "nope.sqlite"), "q")


def test_spider_db_path():
    assert spider_db_path("data/spider/database", "concert_singer") == os.path.join(
        "data/spider/database", "concert_singer", "concert_singer.sqlite"
    )
