import pytest

from src.results_table import MODELS, SETS, accuracy, compare, group_accuracy, make_table

R, W, F = "correct", "wrong_rows", "failed"


def test_accuracy_counts_only_correct():
    assert accuracy([R, W, F, R]) == 0.5


def test_compare_counts_questions_only_one_model_got_right():
    assert compare([R, R, W, R], [R, W, R, F]) == (2, 1, 1.0)


def test_compare_p_value():
    # 10 questions won, none lost: 2 * 0.5**10
    won, lost, p = compare([R] * 10, [W] * 10)
    assert (won, lost) == (10, 0) and p == pytest.approx(2 / 1024)
    assert compare([R, W], [R, W]) == (0, 0, 1.0)


def test_compare_needs_the_same_questions():
    with pytest.raises(ValueError):
        compare([R], [R, R])


def test_group_accuracy():
    assert group_accuracy([R, W, R], [{"d": "easy"}, {"d": "easy"}, {"d": "hard"}], "d") == {"easy": 0.5, "hard": 1.0}


def test_table_has_every_model_and_set():
    examples = {s: [{"db_id": "a", "difficulty": "easy"}, {"db_id": "b", "difficulty": "hard"}] for s in SETS}
    outcomes = {s: {m: [R, W] if m != "base" else [W, W] for m in MODELS} for s in SETS}
    text = make_table(outcomes, examples, note="a note")
    assert "| 1.5B SFT | 50.0% | 50.0% | 50.0% |" in text and "| 1.5B zero-shot | 0.0% | 0.0% | 0.0% |" in text
    assert "a note" in text and "a (1) | b (1)" in text
