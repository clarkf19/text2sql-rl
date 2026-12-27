import json

from src.error_analysis import LABELS, RESULTS, ROOT, correct_keeping_distinct, fresh_failures


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_every_fresh_failure_has_one_known_label():
    questions = _load(ROOT / "fresh_eval" / "questions.json")
    outcomes = _load(RESULTS / "step24_result.json")["outcomes"]["fresh"]
    labels = _load(RESULTS / "error_labels.json")
    for model in ("grpo", "sft"):
        assert set(labels[f"fresh {model}"]) == fresh_failures(outcomes[model], questions)
    assert len(labels["fresh grpo"]) + len(labels["spider grpo"]) == 100
    assert all(label in LABELS for given in labels.values() for label in given.values())


def test_distinct_is_kept():
    question = next(q for q in _load(ROOT / "fresh_eval" / "questions.json") if q["id"] == 17)
    assert correct_keeping_distinct("SELECT COUNT(DISTINCT city) FROM venues", question)
    assert not correct_keeping_distinct("SELECT COUNT(city) FROM venues", question)
    assert not correct_keeping_distinct("SELECT nope FROM venues", question)
