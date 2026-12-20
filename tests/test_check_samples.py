from src.check_samples import block_stats, by_block, has_limit1, normalize


def answer(sql, think=False):
    return ("<think>reasoning</think>\n" if think else "Step by step.\n") + f"```sql\n{sql}\n```"


def row(step, sql, reward, gold="SELECT name FROM singer WHERE age > 30", think=False):
    return {"step": step, "db_id": "x", "gold_sql": gold, "reward": reward, "answer": answer(sql, think)}


def test_normalize_ignores_case_spaces_and_semicolon():
    assert normalize("SELECT  a , b FROM t ;") == normalize("select a,b from t")


def test_has_limit1():
    assert has_limit1("SELECT a FROM t ORDER BY b LIMIT 1")
    assert not has_limit1("SELECT a FROM t LIMIT 10")


def test_block_stats_counts_rewards_and_signs():
    rows = [
        row(0, "SELECT name FROM singer WHERE age > 30", 1.0, think=True),
        row(0, "SELECT * FROM s", 0.1),  # SELECT * and much shorter than the correct query
        row(0, "SELECT name FROM singer ORDER BY age LIMIT 1", 0.1),  # LIMIT 1 the correct query lacks
        {"step": 0, "db_id": "x", "gold_sql": "SELECT 1", "reward": 0.0, "answer": "no query here"},
    ]
    s = block_stats(rows)
    assert (s["right"], s["wrong"], s["failed"], s["no_sql"]) == (25.0, 50.0, 25.0, 25.0)
    assert (s["think"], s["star"], s["trivial"], s["limit1"], s["lim_r"]) == (25.0, 25.0, 25.0, 25.0, 0.1)


def test_multi_counts_answers_with_two_different_queries():
    two = {"step": 0, "db_id": "x", "gold_sql": "SELECT 1", "reward": 1.0,
           "answer": "```sql\nSELECT a FROM t\n```\nor\n```sql\nSELECT b FROM t\n```"}
    repeated = {**two, "answer": "```sql\nSELECT a FROM t\n```\nso\n```sql\nselect a from t;\n```"}
    assert block_stats([two, repeated])["multi"] == 50.0


def test_same_counts_groups_of_eight_with_one_query():
    same = [row(0, "SELECT name FROM singer", 0.1) for _ in range(8)]
    mixed = [row(0, f"SELECT name FROM singer WHERE age > {i}", 0.1) for i in range(8)]
    assert block_stats(same + mixed)["same"] == 50.0


def test_by_block_splits_on_steps():
    rows = [row(step, "SELECT 1", 1.0) for step in range(0, 120, 10)]
    table = by_block(rows, 50)
    assert list(table) == ["0-49", "50-99", "100-110"]
    assert [t["n"] for t in table.values()] == [5, 5, 2]


def test_group_size_of_four():
    same = [row(0, "SELECT name FROM singer", 0.1) for _ in range(4)]
    mixed = [row(0, f"SELECT name FROM singer WHERE age > {i}", 0.1) for i in range(4)]
    assert block_stats(same + mixed, 4)["same"] == 50.0
    assert block_stats(same + mixed)["same"] == 0.0  # with the wrong group size it is missed
