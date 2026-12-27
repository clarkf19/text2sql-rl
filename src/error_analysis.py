"""Step 32: turn the hand-given error labels into the tables of results/error_analysis.md.

    python -m src.error_analysis            # counts, plus the fresh scores with DISTINCT kept
    python -m src.error_analysis --review   # also writes data/error_labels_review.md, for checking the labels

Needs only the repo: labels are in results/error_labels.json, predictions in results/predictions/step24/.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from src.evaluate import EVAL_TIMEOUT_S, read_predictions
from src.rewards import CORRECT, rows_match
from src.sql_runner import run_sql

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
LABELS = {
    "join": "Needed table not joined, or joined wrongly",
    "column": "Wrong or made-up column or table",
    "aggregation": "Aggregation or GROUP BY",
    "condition": "Condition missing, extra or wrong",
    "logic": "Nested query, set logic or negation",
    "value": "Wrong value, such as a guessed id",
    "output": "Right idea, wrong output columns or no rounding",
    "syntax": "Syntax, or a function SQLite does not have",
    "defensible": "Defensible answer marked wrong",
}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fresh_db(question: dict) -> str:
    return str(ROOT / "fresh_eval" / "database" / question["db_id"] / f"{question['db_id']}.sqlite")


def fresh_failures(outcomes: list[str], questions: list[dict]) -> set[str]:
    return {str(q["id"]) for q, outcome in zip(questions, outcomes) if outcome != CORRECT}


def correct_keeping_distinct(prediction: str, question: dict) -> bool:
    """Our scorer's comparison, but running both queries exactly as written."""
    gold, error = run_sql(fresh_db(question), question["query"], EVAL_TIMEOUT_S)
    if error:
        raise ValueError(f"correct query failed: {error}")
    rows, error = run_sql(fresh_db(question), prediction, EVAL_TIMEOUT_S) if prediction else (None, "no SQL")
    return error is None and rows_match(gold, rows, "order by" in question["query"].lower())


def count_table(labels: dict[str, dict[str, str]]) -> str:
    counts = {name: Counter(given.values()) for name, given in labels.items()}
    lines = ["| Error | " + " | ".join(f"{n} ({len(labels[n])})" for n in labels) + " |", "|---" * (len(labels) + 1) + "|"]
    for key, text in LABELS.items():
        lines.append(f"| {text} | " + " | ".join(str(counts[n][key]) for n in labels) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Tables for the step 32 error analysis")
    parser.add_argument("--review", action="store_true", help="write data/error_labels_review.md; needs data/spider/dev.json")
    args = parser.parse_args()

    questions = load(ROOT / "fresh_eval" / "questions.json")
    outcomes = load(RESULTS / "step24_result.json")["outcomes"]
    labels = load(RESULTS / "error_labels.json")
    for name, given in labels.items():
        assert set(given.values()) <= set(LABELS), name
    for model in ("grpo", "sft"):
        assert set(labels[f"fresh {model}"]) == fresh_failures(outcomes["fresh"][model], questions), model
    assert all(outcomes["spider"]["grpo"][int(i)] != CORRECT for i in labels["spider grpo"])
    print(count_table(labels))

    print("\n| Model | Fresh EN, official rule | Fresh EN, DISTINCT kept | Changed ids |\n|---|---|---|---|")
    for model in ("base", "sft", "grpo", "sft-grpo"):
        preds = read_predictions(str(RESULTS / "predictions" / "step24" / f"pred_fresh_{model}.txt"))
        kept = [correct_keeping_distinct(p, q) for p, q in zip(preds, questions)]
        official = [o == CORRECT for o in outcomes["fresh"][model]]
        changed = [f"{'+' if k else '-'}{q['id']}" for q, k, o in zip(questions, kept, official) if k != o]
        n = len(questions)
        print(f"| {model} | {sum(official)} ({sum(official) / n:.1%}) | {sum(kept)} ({sum(kept) / n:.1%}) | {', '.join(changed)} |")

    if args.review:
        spider = load(ROOT / "data" / "spider" / "dev.json")
        out = ["# Labels to check (step 32)", "", "Claude drafted these labels. Change a wrong one in `results/error_labels.json`.", ""]
        for name, given in labels.items():
            test_set, model = name.split()
            source = {str(q["id"]): q for q in questions} if test_set == "fresh" else {str(i): q for i, q in enumerate(spider)}
            order = {key: i for i, key in enumerate(source)}
            preds = read_predictions(str(RESULTS / "predictions" / "step24" / f"pred_{test_set}_{model}.txt"))
            out += [f"## {name}", ""]
            for key, label in given.items():
                q = source[key]
                out += [f"**{key}: {label}.** {q['question']}", "", "```sql", f"-- correct\n{q['query']}", f"-- model\n{preds[order[key]]}", "```", ""]
        (ROOT / "data" / "error_labels_review.md").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    main()
