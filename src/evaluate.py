"""Execution accuracy of a list of predicted queries on a test set (step 14).

From the repo root, for a predictions file with one query per line:

    python -m src.evaluate --examples <spider>/dev.json --db-root <spider>/database \\
        --pred results/predictions/pred_Qwen2.5-Coder-1.5B-Instruct.txt

This gives Spider's metric. BIRD's official script compares results differently
(it ignores duplicate rows and does not allow reordered columns), so use that
script for BIRD numbers.
"""

import argparse
import json
from collections import Counter

from src.prompts import spider_db_path
from src.rewards import CORRECT, compare_sql

EVAL_TIMEOUT_S = 30.0  # more patient than the 5 s training reward, so slow but correct queries count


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
    args = parser.parse_args()

    with open(args.examples, encoding="utf-8") as f:
        examples = json.load(f)
    outcomes = score_predictions(read_predictions(args.pred), examples, args.db_root)
    print(f"execution accuracy: {outcomes.count(CORRECT) / len(outcomes):.3f}  (n={len(outcomes)})")
    print(dict(Counter(outcomes)))


if __name__ == "__main__":
    main()
