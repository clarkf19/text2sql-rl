import json
from pathlib import Path

from hinglish_eval.check_hinglish import compare, pick, problems

EN = {"id": 1, "db_id": "d", "question": "How many matches did Mumbai Indians win by 10 runs?",
      "query": "SELECT count(*) FROM m WHERE winner = 'Mumbai Indians' AND margin = 10"}
HI = {**EN, "question": "Mumbai Indians ne 10 runs se kitne matches jeete?", "question_en": EN["question"]}


def test_a_faithful_translation_passes():
    assert problems(EN, HI) == []


def test_changed_numbers_values_sql_and_script_are_caught():
    def found(**change):
        return " ".join(problems(EN, {**HI, **change}))

    assert "numbers" in found(question="Mumbai Indians ne 11 runs se kitne matches jeete?")
    assert "Mumbai Indians" in found(question="Mumbai ki team ne 10 runs se kitne matches jeete?")
    assert "query" in found(query="SELECT 1")
    assert "letters" in found(question="Mumbai Indians ne 10 runs se कितने matches jeete?")
    assert "not translated" in found(question=EN["question"])


def test_missing_questions_are_caught():
    assert compare([EN, {**EN, "id": 2}], [HI])


def test_the_hinglish_fresh_set_matches_the_frozen_english_one():
    root = Path(__file__).parent.parent
    english, hinglish = (json.loads((root / p).read_text(encoding="utf-8"))
                         for p in ("fresh_eval/questions.json", "hinglish_eval/fresh.json"))
    assert compare(english, hinglish) == {}


def test_spider_questions_are_matched_by_position():
    dev = [{k: v for k, v in EN.items() if k != "id"}, {"db_id": "x", "question": "Other?", "query": "SELECT 1"}]
    assert pick(dev, [{**HI, "id": 0}]) == [{**EN, "id": 0}]


def test_the_spider_subset_has_500_questions_that_pass():
    path = Path(__file__).parent.parent / "hinglish_eval/spider_dev_500.json"
    hinglish = json.loads(path.read_text(encoding="utf-8"))
    assert len({q["id"] for q in hinglish}) == 500
    assert compare([{**q, "question": q["question_en"]} for q in hinglish], hinglish) == {}
