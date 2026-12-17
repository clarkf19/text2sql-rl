import json
import os

import pytest

from src.filter_train import gold_problem, group_of, load_examples, merge, read_records


def record(index, n_right=None, status="sampled"):
    return {"index": index, "status": status} if n_right is None else {
        "index": index, "status": status, "rewards": [1.0] * n_right + [0.1] * (8 - n_right)}


def test_correct_queries_are_checked(singer_db):
    root = os.path.dirname(os.path.dirname(singer_db))
    check = lambda sql: gold_problem({"db_id": "singer", "query": sql}, root)
    assert check("SELECT name FROM singer") is None
    assert check("SELECT name FROM singer WHERE age > 99") == "correct query returns no rows"
    assert check("SELECT nope FROM singer") == "correct query fails"


def test_only_questions_with_mixed_answers_are_kept():
    assert [group_of(record(0, n)) for n in (0, 1, 7, 8)] == ["never right", "kept", "kept", "always right"]
    assert group_of(record(0, status="prompt too long")) == "prompt too long"


def test_merge():
    examples = [{"db_id": "a", "question": str(i), "query": "q"} for i in range(4)]
    records = [record(3, 2), record(0, 8), record(1, 4), record(2, status="correct query returns no rows")]
    kept, summary = merge(examples, records)
    assert kept == [examples[1], examples[3]]
    assert summary["kept"] == 2 and summary["questions"] == 4
    assert summary["accuracy_of_one_answer"] == round(14 / 24, 4) and summary["at_least_one_right"] == 1.0
    with pytest.raises(ValueError, match="1 questions"):
        merge(examples, records[1:])


def test_a_cut_off_line_is_ignored(tmp_path):
    path = tmp_path / "answers-0.jsonl"
    path.write_text(json.dumps(record(0, 3)) + "\n" + '{"index": 1, "sta')
    assert [r["index"] for r in read_records(path)] == [0]
    assert read_records(tmp_path / "missing.jsonl") == []


def test_validation_databases_are_left_out(tmp_path):
    data = [{"db_id": f"db{i % 20}", "question": str(i), "query": "q"} for i in range(200)]
    (tmp_path / "train_spider.json").write_text(json.dumps(data))
    examples = load_examples(str(tmp_path))
    assert len(examples) == 120 and len({ex["db_id"] for ex in examples}) == 12
    assert load_examples(str(tmp_path), 10) == load_examples(str(tmp_path), 10)
