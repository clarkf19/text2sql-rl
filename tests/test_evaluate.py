import os

import pytest

from src.evaluate import execution_accuracy, read_predictions, score_predictions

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
