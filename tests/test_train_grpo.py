import json
import os

import pytest

from src.train_grpo import build_rows, load_examples, longest_prompts, make_reward_functions

GOLD = "SELECT name FROM singer WHERE country = 'France'"


def answer(sql):
    return [{"role": "assistant", "content": f"Some reasoning.\n```sql\n{sql}\n```"}]


@pytest.fixture
def db_root(singer_db):
    return os.path.dirname(os.path.dirname(singer_db))


def call(function, completions):
    n = len(completions)
    # TRL also passes prompts and other columns
    return function(prompts=["p"] * n, completions=completions, gold_sql=[GOLD] * n, db_id=["singer"] * n, other=[0] * n)


def test_only_execution_trains_the_model(db_root):
    functions, weights = make_reward_functions(db_root, num_generations=4)
    assert [f.__name__ for f in functions] == ["execution", "correct", "runs", "no_signal"]
    assert weights == [1.0, 0.0, 0.0, 0.0]


def test_rewards_and_logged_shares(db_root):
    (execution, correct, runs, no_signal), _ = make_reward_functions(db_root, num_generations=4)
    group = [
        answer(GOLD),
        answer("SELECT name FROM singer"),
        answer("SELECT nope FROM singer"),
        [{"role": "assistant", "content": "no query"}],
    ]
    assert call(execution, group) == [1.0, 0.1, 0.0, 0.0]
    assert call(correct, group) == [1.0, 0.0, 0.0, 0.0]
    assert call(runs, group) == [1.0, 1.0, 0.0, 0.0]
    assert call(no_signal, group) == [0.0] * 4
    # the second group is all correct, so it teaches nothing
    assert call(no_signal, group + [answer(GOLD)] * 4) == [0.0] * 4 + [1.0] * 4


def test_every_answer_is_saved(db_root, tmp_path):
    path = tmp_path / "samples.jsonl"
    (execution, *_), _ = make_reward_functions(db_root, 2, str(path))
    call(execution, [answer(GOLD), answer("SELECT 1")])
    saved = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row["reward"] for row in saved] == [1.0, 0.1]
    assert saved[0]["db_id"] == "singer" and GOLD in saved[0]["answer"]


def test_rows_keep_what_the_reward_needs(db_root):
    examples = [{"db_id": "singer", "question": "Who is French?", "query": GOLD}]
    rows = build_rows(examples, db_root, count_tokens=len, max_prompt_tokens=5000)
    assert rows[0]["gold_sql"] == GOLD and rows[0]["db_id"] == "singer"
    assert "Who is French?" in rows[0]["prompt"][1]["content"]
    assert build_rows(examples, db_root, count_tokens=len, max_prompt_tokens=10) == []


def test_longest_prompts():
    rows = [{"prompt": [{"role": "user", "content": "x" * n}]} for n in (3, 9, 1, 7)]
    assert [len(row["prompt"][0]["content"]) for row in longest_prompts(rows, 2)] == [9, 7]


def test_without_the_runs_bonus(singer_db, tmp_path):
    root, path = os.path.dirname(os.path.dirname(singer_db)), tmp_path / "samples.jsonl"
    (execution, correct, runs, no_signal), _ = make_reward_functions(root, 2, str(path), runs_bonus=False)
    sqls = ["SELECT count(*) FROM singer", "SELECT 99", "SELECT 99", "SELECT nope FROM singer"]
    batch = {"completions": [[{"role": "assistant", "content": f"```sql\n{s}\n```"}] for s in sqls],
             "gold_sql": ["SELECT count(*) FROM singer"] * 4, "db_id": ["singer"] * 4}
    assert execution(**batch) == [1.0, 0.0, 0.0, 0.0]
    assert runs(**batch) == [1.0, 1.0, 1.0, 0.0]  # still measured
    assert no_signal(**batch) == [0.0, 0.0, 1.0, 1.0]  # wrong rows and failed now score the same
    saved = [json.loads(line)["reward"] for line in path.read_text(encoding="utf-8").splitlines()]
    assert saved == [1.0, 0.1, 0.1, 0.0]  # check_samples needs the normal scores


def test_rows_without_think_differ_only_in_the_answer_format(singer_db):
    root = os.path.dirname(os.path.dirname(singer_db))
    examples = [{"db_id": "singer", "question": "How many singers?", "query": "SELECT count(*) FROM singer"}]
    normal, short = (build_rows(examples, root, len, 10_000, think=t)[0]["prompt"] for t in (True, False))
    assert normal == build_rows(examples, root, len, 10_000)[0]["prompt"]  # thinking stays the default
    assert "<think>" in normal[1]["content"] and "think" not in short[1]["content"].lower()
    assert normal[0] == short[0]
    assert normal[1]["content"].rsplit("\n\n", 1)[0] == short[1]["content"].rsplit("\n\n", 1)[0]
    assert "```sql" in short[1]["content"]


def test_extra_questions_are_added(db_root, tmp_path):
    english = [{"db_id": "singer", "question": "Who is French?", "query": GOLD}]
    hinglish = [{**english[0], "question": "Kaun French hai?", "question_en": "Who is French?"}]
    for name, examples in (("en.json", english), ("hi.json", hinglish)):
        (tmp_path / name).write_text(json.dumps(examples), encoding="utf-8")
    examples = load_examples(str(tmp_path / "en.json"), str(tmp_path / "hi.json"))
    assert examples == english + hinglish
    rows = build_rows(examples, db_root, count_tokens=len, max_prompt_tokens=5000)
    assert "Kaun French hai?" in rows[1]["prompt"][1]["content"]
    assert "Who is French?" not in rows[1]["prompt"][1]["content"]  # the model sees only the Hinglish
    assert rows[0]["gold_sql"] == rows[1]["gold_sql"]
