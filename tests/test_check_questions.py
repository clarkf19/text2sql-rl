import sqlite3

import pytest

from fresh_eval.check_questions import check, tie_problem


@pytest.fixture
def db_root(tmp_path):
    (tmp_path / "toy").mkdir()
    con = sqlite3.connect(tmp_path / "toy" / "toy.sqlite")
    con.execute("CREATE TABLE scores (name TEXT, team TEXT, runs INTEGER)")
    con.executemany(
        "INSERT INTO scores VALUES (?, ?, ?)",
        [("a", "x", 50), ("b", "x", 40), ("c", "y", 40), ("d", "y", 10)],
    )
    con.commit()
    con.close()
    return tmp_path


def problems(db_root, sql):
    return check({"db_id": "toy", "query": sql}, db_root)[0]


def test_good_question_passes(db_root):
    assert problems(db_root, "SELECT name FROM scores ORDER BY runs DESC LIMIT 1") == []


def test_tie_at_limit_fails(db_root):
    # b and c both have 40, so "second highest" has two right answers
    assert "tie" in problems(db_root, "SELECT name FROM scores ORDER BY runs DESC LIMIT 2")[0]


def test_tie_inside_ordered_list_fails(db_root):
    assert tie_problem(db_root / "toy" / "toy.sqlite", "SELECT name FROM scores ORDER BY runs") is not None


def test_ordered_list_without_ties_passes(db_root):
    assert tie_problem(db_root / "toy" / "toy.sqlite", "SELECT team, sum(runs) FROM scores GROUP BY team ORDER BY team") is None


def test_empty_and_zero_answers_fail(db_root):
    assert problems(db_root, "SELECT name FROM scores WHERE runs > 100") == ["answer is empty"]
    assert problems(db_root, "SELECT count(*) FROM scores WHERE runs > 100") == ["answer is only NULL or 0"]


def test_distinct_and_errors_fail(db_root):
    assert "DISTINCT" in problems(db_root, "SELECT count(DISTINCT team) FROM scores")[0]
    assert problems(db_root, "SELECT nope FROM scores")[0].startswith("query fails")


def test_limit_without_order_fails(db_root):
    assert problems(db_root, "SELECT name FROM scores LIMIT 1") == ["LIMIT without ORDER BY"]


def test_unrounded_decimal_warns(db_root):
    warnings = check({"db_id": "toy", "query": "SELECT avg(runs) * 1.0 / 3 FROM scores"}, db_root)[1]
    assert "unrounded" in warnings[0]


def test_offset_with_tie_fails(db_root):
    # third highest: b and c tie on 40 across the edge of the skipped rows
    assert "tie" in problems(db_root, "SELECT name FROM scores ORDER BY runs DESC LIMIT 1 OFFSET 2")[0]


def test_offset_without_tie_passes(db_root):
    assert problems(db_root, "SELECT name FROM scores ORDER BY runs DESC LIMIT 1 OFFSET 3") == []
