import pytest

from src.rewards import GoldQueryError, compare_sql, execution_reward, extract_sql, normalize_sql, rows_match

GOLD = "SELECT name FROM singer WHERE country = 'France'"


def answer(sql):
    return f"<think>easy</think>\n```sql\n{sql}\n```"


# --- extract_sql ---


def test_extract_sql_takes_the_last_block():
    assert extract_sql("```sql\nSELECT 1\n```\nno, wait:\n```SQL\nSELECT 2\n```") == "SELECT 2"


def test_extract_sql_keeps_line_breaks():
    # joining the lines would let a "--" comment swallow the rest of the query
    assert extract_sql("```sql\nSELECT 1 -- one\nFROM singer\n```") == "SELECT 1 -- one\nFROM singer"


@pytest.mark.parametrize("text", ["", "SELECT 1", "```sql\n```", "```sql\nSELECT 1", "```python\nprint(1)\n```"])
def test_extract_sql_returns_none_without_a_finished_block(text):
    assert extract_sql(text) is None


# --- execution_reward ---


@pytest.mark.parametrize(
    "sql",
    [
        GOLD,
        "SELECT name FROM singer WHERE country = 'France' ORDER BY age",  # different row order
        "SELECT DISTINCT name FROM singer WHERE id < 3",  # a different query with the same rows
    ],
)
def test_matching_rows_get_1(singer_db, sql):
    assert execution_reward(answer(sql), GOLD, singer_db) == 1.0


def test_wrong_rows_get_a_tenth(singer_db):
    assert execution_reward(answer("SELECT name FROM singer"), GOLD, singer_db) == 0.1


@pytest.mark.parametrize(
    "completion",
    ["no idea", answer("SELECT nme FROM singer"), answer("DROP TABLE singer"), answer("SELEC 1")],
)
def test_no_sql_errors_and_non_select_get_0(singer_db, completion):
    assert execution_reward(completion, GOLD, singer_db) == 0.0


def test_row_order_matters_when_gold_has_order_by(singer_db):
    gold = "SELECT name FROM singer ORDER BY age"
    assert execution_reward(answer("SELECT name FROM singer ORDER BY age ASC"), gold, singer_db) == 1.0
    assert execution_reward(answer("SELECT name FROM singer ORDER BY age DESC"), gold, singer_db) == 0.1


def test_think_tags_do_not_change_the_reward(singer_db):
    assert execution_reward(f"```sql\n{GOLD}\n```", GOLD, singer_db) == 1.0


def test_broken_gold_query_gives_0_with_a_warning(singer_db):
    with pytest.warns(UserWarning, match="correct query failed"):
        assert execution_reward(answer(GOLD), "SELECT nope FROM singer", singer_db) == 0.0
    with pytest.raises(GoldQueryError):
        compare_sql(GOLD, "SELECT nope FROM singer", singer_db)


# --- the official script's comparison rules ---


def test_distinct_is_ignored_like_the_official_script(singer_db):
    gold = "SELECT DISTINCT country FROM singer"
    assert compare_sql("SELECT country FROM singer", gold, singer_db) == "correct"


def test_normalize_sql_leaves_quoted_text_alone():
    assert normalize_sql("SELECT DISTINCT a FROM t WHERE b = 'distinct'").split() == "SELECT a FROM t WHERE b = 'distinct'".split()
    assert normalize_sql("SELECT a FROM t WHERE b > = 2") == "SELECT a FROM t WHERE b >= 2"


@pytest.mark.parametrize(
    "gold, pred, order_matters, expected",
    [
        ([], [], False, True),
        ([(1,)], [], False, False),
        ([(1,), (2,)], [(2,), (1,)], False, True),
        ([(1,), (2,)], [(2,), (1,)], True, False),
        ([(1,), (1,), (2,)], [(1,), (2,), (2,)], False, False),  # duplicates count
        ([(1, "a"), (2, "b")], [("b", 2), ("a", 1)], False, True),  # columns swapped
        ([(1, "a"), (2, "b")], [("a", 1), ("b", 2)], True, True),
        ([(1, "a"), (2, "b")], [("b", 1), ("a", 2)], False, False),  # same columns, wrong pairs
        ([(1, 2), (2, 1)], [(1, 1), (2, 2)], False, False),
        ([(1,)], [(1, 1)], False, False),
        ([(1,)], [(1.0,)], False, True),
        ([(1,)], [("1",)], False, False),
        ([(None, 1)], [(1, None)], False, True),
    ],
)
def test_rows_match(gold, pred, order_matters, expected):
    assert rows_match(gold, pred, order_matters) is expected
