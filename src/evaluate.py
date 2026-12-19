"""Execution accuracy of a list of predicted queries on a test set (step 14).

From the repo root, for a predictions file with one query per line:

    python -m src.evaluate --examples <spider>/dev.json --db-root <spider>/database \\
        --pred results/predictions/pred_Qwen2.5-Coder-1.5B-Instruct.txt

This gives Spider's metric. For BIRD add ``--metric bird``: it follows BIRD's official
script, which ignores duplicate rows and row order but does not allow reordered columns.
"""

import argparse
import json
import multiprocessing
from collections import Counter

from src.prompts import spider_db_path
from src.rewards import CORRECT, FAILED, WRONG_ROWS, compare_sql
from src.sql_runner import run_sql

EVAL_TIMEOUT_S = 30.0  # more patient than the 5 s training reward, so slow but correct queries count
BIRD_MAX_ROWS = 2_000_000  # the official script has no limit


def score_predictions(
    predictions: list[str], examples: list[dict], db_root: str | None = None, timeout_s: float = EVAL_TIMEOUT_S
) -> list[str]:
    """One outcome per question: "correct", "wrong_rows" or "failed".

    predictions are SQL queries; run ``extract_sql`` on raw model answers first.
    Each example needs the correct SQL in "query" (Spider) or "SQL" (BIRD), and either
    "db_path" or a "db_id" to look up under db_root.
    """
    if len(predictions) != len(examples):
        raise ValueError(f"{len(predictions)} predictions for {len(examples)} examples")
    outcomes = []
    for pred, ex in zip(predictions, examples):
        gold = ex["query"] if "query" in ex else ex["SQL"]
        if "db_path" in ex:
            db_path = ex["db_path"]
        elif db_root is not None:
            db_path = spider_db_path(db_root, ex["db_id"])
        else:
            raise ValueError('give db_root, or put "db_path" in every example')
        outcomes.append(compare_sql(pred, gold, db_path, timeout_s))
    return outcomes


def compare_bird(pred_sql: str, gold_sql: str, db_path: str, timeout_s: float = EVAL_TIMEOUT_S) -> str:
    """BIRD's rule: the two sets of rows must be equal. As in the official script, a question whose
    correct query fails or times out counts as not answered."""
    pred_rows, error = run_sql(db_path, pred_sql, timeout_s, BIRD_MAX_ROWS) if pred_sql else (None, "no SQL")
    if error:
        return FAILED
    gold_rows, error = run_sql(db_path, gold_sql, timeout_s, BIRD_MAX_ROWS)
    if error:
        return FAILED
    return CORRECT if set(pred_rows) == set(gold_rows) else WRONG_ROWS


def score_bird(predictions: list[str], examples: list[dict], db_root: str, workers: int = 4) -> list[str]:
    """One outcome per question, with BIRD's rule. Several processes, because some BIRD queries are slow."""
    if len(predictions) != len(examples):
        raise ValueError(f"{len(predictions)} predictions for {len(examples)} examples")
    jobs = [(p, ex["SQL"], spider_db_path(db_root, ex["db_id"])) for p, ex in zip(predictions, examples)]
    # "spawn": forking a process that has threads (a notebook) can hang
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        return pool.starmap(compare_bird, jobs, chunksize=8)


def execution_accuracy(predictions: list[str], examples: list[dict], db_root: str | None = None) -> float:
    """Share of questions whose predicted query returns the correct rows."""
    if not examples:
        raise ValueError("no examples to score")
    return score_predictions(predictions, examples, db_root).count(CORRECT) / len(examples)


def read_predictions(path: str) -> list[str]:
    """One query per line; an empty line is a question without an answer."""
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f.read().removesuffix("\n").split("\n")]


def main():
    parser = argparse.ArgumentParser(description="Execution accuracy of a predictions file")
    parser.add_argument("--examples", required=True, help="JSON list of questions, e.g. Spider's dev.json")
    parser.add_argument("--db-root", required=True, help="folder with <db_id>/<db_id>.sqlite")
    parser.add_argument("--pred", required=True, help="text file with one SQL query per line")
    parser.add_argument("--metric", choices=("spider", "bird"), default="spider")
    parser.add_argument("--out", help="also save the outcomes, one per question, as JSON")
    args = parser.parse_args()

    with open(args.examples, encoding="utf-8") as f:
        examples = json.load(f)
    score = score_bird if args.metric == "bird" else score_predictions
    outcomes = score(read_predictions(args.pred), examples, args.db_root)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(outcomes, f)
    print(f"execution accuracy: {outcomes.count(CORRECT) / len(outcomes):.3f}  (n={len(outcomes)})")
    print(dict(Counter(outcomes)))


if __name__ == "__main__":
    main()
