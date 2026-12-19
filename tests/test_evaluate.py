import os

import pytest

from src.evaluate import compare_bird, execution_accuracy, read_predictions, score_bird, score_predictions

EXAMPLES = [
    {"db_id": "singer", "query": "SELECT count(*) FROM singer"},
    {"db_id": "singer", "query": "SELECT name FROM singer"},
    {"db_id": "singer", "query": "SELECT max(age) FROM singer"},
    {"db_id": "singer", "query": "SELECT min(age) FROM singer"},
]
PREDICTIONS = ["SELECT 3", "SELECT country FROM singer", "SELECT max(agee) FROM singer", ""]


def test_scores_each_question(singer_db):
    root = os.path.dirname(os.path.dirname(singer_db))
    assert score_predictions(PREDICTIONS, EXAMPLES, root) == ["correct", "wrong_rows", "failed", "failed"]
    assert execution_accuracy(PREDICTIONS, EXAMPLES, root) == 0.25


def test_examples_can_carry_their_own_db_path_and_bird_sql_key(singer_db):
    assert execution_accuracy(["SELECT 3"], [{"db_path": singer_db, "SQL": "SELECT count(*) FROM singer"}]) == 1.0


def test_wrong_number_of_predictions_raises(singer_db):
    with pytest.raises(ValueError):
        execution_accuracy(["SELECT 1"], EXAMPLES, "unused")


def test_read_predictions_keeps_empty_lines(tmp_path):
    path = tmp_path / "pred.txt"
    path.write_text("SELECT 1\n\nSELECT 2\n", encoding="utf-8")
    assert read_predictions(str(path)) == ["SELECT 1", "", "SELECT 2"]


def test_bird_ignores_row_order_and_duplicates_but_not_column_order(singer_db):
    gold = "SELECT name, age FROM singer"
    assert compare_bird("SELECT name, age FROM singer ORDER BY age DESC", gold, singer_db) == "correct"
    assert compare_bird(f"{gold} UNION ALL {gold}", gold, singer_db) == "correct"
    assert compare_bird("SELECT age, name FROM singer", gold, singer_db) == "wrong_rows"


def test_bird_failures(singer_db):
    assert compare_bird("", "SELECT 1", singer_db) == "failed"
    assert compare_bird("SELECT nope FROM singer", "SELECT 1", singer_db) == "failed"
    assert compare_bird("SELECT 1", "SELECT nope FROM singer", singer_db) == "failed"  # bad correct query


def test_score_bird_keeps_the_question_order(singer_db):
    root = os.path.dirname(os.path.dirname(singer_db))
    examples = [{"db_id": "singer", "SQL": ex["query"]} for ex in EXAMPLES]
    assert score_bird(PREDICTIONS, examples, root, workers=2) == ["correct", "wrong_rows", "failed", "failed"]
    with pytest.raises(ValueError):
        score_bird(["SELECT 1"], examples, root)
