import json
from pathlib import Path

from hinglish_eval.check_hinglish import compare, problems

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
