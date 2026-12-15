"""Score one model answer by running its SQL (step 13).

``compare_sql`` is the single place that decides whether a query is correct. Both the
GRPO reward and ``evaluate.py`` use it, so we train on exactly what we measure.

It follows the official Spider script (taoyds/test-suite-sql-eval, default options):
- columns may come back in any order,
- duplicate rows count, but the DISTINCT keyword is ignored in both queries,
- row order matters only if the correct query contains ORDER BY.
"""

import functools
import re
import warnings
from collections import Counter

from src.sql_runner import run_sql

CORRECT, WRONG_ROWS, FAILED = "correct", "wrong_rows", "failed"
REWARDS = {CORRECT: 1.0, WRONG_ROWS: 0.1, FAILED: 0.0}

_SQL_BLOCK = re.compile(r"```sql\b(.*?)```", re.S | re.I)

# Quoted text and comments are matched first, so a DISTINCT inside them is left alone.
_QUOTED_OR_DISTINCT = re.compile(
    r"""('(?:[^']|'')*'|"(?:[^"]|"")*"|`[^`]*`|\[[^\]]*\]|--[^\n]*|/\*.*?\*/)|\bdistinct\b""", re.S | re.I
)


class GoldQueryError(Exception):
    """The correct query itself failed, so nothing can be scored against it."""


def extract_sql(completion: str) -> str | None:
    """The query in the last ```sql block, or None if there is no finished, non-empty block."""
    blocks = _SQL_BLOCK.findall(completion)
    return (blocks[-1].strip() or None) if blocks else None


def normalize_sql(sql: str) -> str:
    """The official script's clean-up: drop DISTINCT and repair split operators like '> ='."""
    sql = sql.replace("> =", ">=").replace("< =", "<=").replace("! =", "!=")
    return _QUOTED_OR_DISTINCT.sub(lambda m: m.group(1) or "", sql)


def rows_match(gold: list[tuple], pred: list[tuple], order_matters: bool) -> bool:
    """Same rows (duplicates included), allowing the columns to be in a different order."""
    if len(gold) != len(pred):
        return False
    if not gold:
        return True
    if len(gold[0]) != len(pred[0]):
        return False
    if gold == pred:
        return True

    gold_cols, pred_cols = list(zip(*gold)), list(zip(*pred))
    if order_matters:
        return Counter(gold_cols) == Counter(pred_cols)

    # A predicted column can only stand for a gold column that holds the same values.
    gold_counts, pred_counts = [Counter(c) for c in gold_cols], [Counter(c) for c in pred_cols]
    candidates = [[j for j, p in enumerate(pred_counts) if p == g] for g in gold_counts]
    if not all(candidates):
        return False
    # Match the columns with the fewest options first, to keep the search small.
    order = sorted(range(len(gold_cols)), key=lambda i: len(candidates[i]))

    def search(step: int, chosen: list[int]) -> bool:
        if step == len(order):
            return True
        target = Counter(zip(*(gold_cols[i] for i in order[: step + 1])))
        tried = set()
        for j in candidates[order[step]]:
            if j in chosen or pred_cols[j] in tried:
                continue
            tried.add(pred_cols[j])
            if Counter(zip(*(pred_cols[k] for k in [*chosen, j]))) == target and search(step + 1, [*chosen, j]):
                return True
        return False

    return search(0, [])


@functools.lru_cache(maxsize=256)
def _run_gold(db_path: str, gold_sql: str, timeout_s: float):
    # Cached because GRPO scores 8 answers against the same correct query.
    return run_sql(db_path, normalize_sql(gold_sql), timeout_s)


def compare_sql(pred_sql: str | None, gold_sql: str, db_path: str, timeout_s: float = 5.0) -> str:
    """CORRECT, WRONG_ROWS (runs, wrong result) or FAILED (no SQL, error, timeout, not a SELECT)."""
    gold_rows, gold_error = _run_gold(db_path, gold_sql, timeout_s)
    if gold_error:
        raise GoldQueryError(f"{gold_error} | {db_path} | {gold_sql}")
    if not pred_sql:
        return FAILED
    pred_rows, pred_error = run_sql(db_path, normalize_sql(pred_sql), timeout_s)
    if pred_error:
        return FAILED
    order_matters = "order by" in gold_sql.lower()
    return CORRECT if rows_match(gold_rows, pred_rows, order_matters) else WRONG_ROWS


def execution_reward(completion: str, gold_sql: str, db_path: str) -> float:
    """GRPO reward: 1.0 correct, 0.1 runs but wrong rows, 0.0 everything else.

    If the correct query itself fails, every answer gets 0.0 with a warning, so one bad
    training example gives no gradient instead of stopping a long run.
    """
    try:
        return REWARDS[compare_sql(extract_sql(completion), gold_sql, db_path)]
    except GoldQueryError as e:
        warnings.warn(f"correct query failed, reward set to 0: {e}")
        return 0.0
