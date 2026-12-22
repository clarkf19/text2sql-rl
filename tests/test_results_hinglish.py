import pytest

from src.results_hinglish import ENGLISH, MODELS, english_outcomes, make_table

R, W = "correct", "wrong_rows"


def question(i, query="SELECT 1"):
    return {"id": i, "db_id": "a", "query": query}


def test_english_outcomes_follow_the_ids():
    english = [question(0), question(1), question(2)]
    assert english_outcomes([R, W, R], english, [question(2), question(1)]) == [R, W]


def test_a_different_question_under_the_same_id_is_an_error():
    with pytest.raises(ValueError):
        english_outcomes([R], [question(0)], [question(0, "SELECT 2")])


def test_table_compares_the_same_questions():
    # the English set has one more question, which the subset leaves out
    examples = {en: [question(i) for i in range(3)] for en in ENGLISH.values()}
    examples |= {hi: [question(2), question(0)] for hi in ENGLISH}
    outcomes = {en: {m: [R, W, R] for m in MODELS} for en in ENGLISH.values()}
    outcomes |= {hi: {m: [R, R] if m == "grpo-hinglish" else [R, W] for m in MODELS} for hi in ENGLISH}
    text = make_table(outcomes, examples, note="a note")
    assert "a note" in text and "Fresh (2), Hinglish" in text
    assert "| 1.5B GRPO | 100.0% | 50.0% | 100.0% | 50.0% |" in text
    assert "| Fresh | 1.5B GRPO | -50.0 | 0 | 1 | 1.000 |" in text
    assert "| Fresh, Hinglish | 1.5B GRPO + Hinglish vs 1.5B GRPO | +50.0 | 1 | 0 | 1.000 |" in text
    assert "| Fresh, English | 1.5B GRPO + Hinglish vs 1.5B GRPO | +0.0 | 0 | 0 | 1.000 |" in text
