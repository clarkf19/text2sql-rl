from demo.app import DATABASES, EXAMPLES, MAX_ROWS_SHOWN, answer, database_path


def _model(sql):
    return lambda messages: f"<think>ok</think>\n```sql\n{sql}\n```"


def test_question_is_answered():
    seen = []

    def generate(messages):
        seen.extend(messages)
        return _model("SELECT count(*) AS n FROM passengers WHERE home_city = 'Pune'")(messages)

    sql, message, table = answer("Train bookings", "  Kitne passengers Pune mein rehte hain? ", generate)
    assert sql.startswith("SELECT count(*)") and message == "1 row"
    assert table["headers"] == ["n"] and table["data"][0][0] > 0
    assert "Question: Kitne passengers Pune mein rehte hain?" in seen[-1]["content"]


def test_long_results_are_cut():
    _, message, table = answer("IPL cricket", "All players", _model("SELECT player_name FROM players"))
    assert len(table["data"]) == MAX_ROWS_SHOWN and message.endswith(f"showing the first {MAX_ROWS_SHOWN}")


def test_problems_give_a_message_and_no_rows():
    for generate, expected in [
        (_model("SELECT nope FROM players"), "no such column"),
        (_model("DELETE FROM players"), "only SELECT"),
        (lambda messages: "I don't know", "did not write a query"),
    ]:
        _, message, table = answer("IPL cricket", "Who?", generate)
        assert expected in message and table["data"] == []


def test_empty_and_long_questions_never_reach_the_model():
    def generate(messages):
        raise AssertionError("model was called")

    assert "Type a question" in answer("IPL cricket", "  ", generate)[1]
    assert "under" in answer("IPL cricket", "x" * 501, generate)[1]


def test_databases_and_examples_exist():
    import os

    assert all(os.path.exists(database_path(name)) for name in DATABASES)
    assert all(name in DATABASES for name, _ in EXAMPLES)
