"""Check the fresh test questions before they are frozen (steps 20 and 22).

    python -m fresh_eval.check_questions            # checks fresh_eval/questions.json
    python -m fresh_eval.check_questions --show 7   # also prints the answer of question 7

Each correct query is run the way the scorer runs it (`rewards.normalize_sql`, which drops DISTINCT). A question
fails if its query errors, takes over 5 s, returns no rows or only NULL/0, or returns more than 50 rows. For a query
ending in `ORDER BY <one expression> [DESC] [LIMIT k]` it also fails if rows k and k+1 tie on that expression, or,
without LIMIT, if two different rows tie: then the right answer depends on luck. It warns about unrounded decimals
and about ORDER BY clauses it cannot check, and prints the difficulty mix.
"""

import argparse
import json
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path

from src.rewards import normalize_sql

HERE = Path(__file__).parent
MAX_ROWS = 50
# SELECT <columns> FROM <rest> ORDER BY <one key> [ASC|DESC] [LIMIT k [OFFSET o]]
_ORDERED = re.compile(
    r"^SELECT (.+?) FROM (.+) ORDER BY ([^,]+?)( ASC| DESC)?( LIMIT (\d+)( OFFSET (\d+))?)?$", re.S | re.I
)


def run(db_path: Path, sql: str) -> list[tuple]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def tie_problem(db_path: Path, sql: str) -> str | None:
    """Re-run an ordered query with its sort key as an extra column, and report a tie that changes the answer."""
    m = _ORDERED.match(sql.strip())
    if not m:
        return "cannot check this ORDER BY for ties; check it by hand"
    columns, rest, key, direction, _, limit, _, offset = m.groups()
    probe = f"SELECT {columns}, {key} FROM {rest} ORDER BY {key}{direction or ''}"
    o = int(offset or 0)
    if limit:
        probe += f" LIMIT {o + int(limit) + 1}"
    rows = run(db_path, probe)
    if limit:
        # a tie across either edge of the kept rows changes which rows are returned
        for edge in (o, o + int(limit)):
            if 0 < edge < len(rows) and rows[edge - 1][-1] == rows[edge][-1]:
                return f"rows {edge} and {edge + 1} tie on {key.strip()} ({rows[edge][-1]}), so the LIMIT cuts a tie"
    elif any(a[-1] == b[-1] and a != b for a, b in zip(rows, rows[1:])):
        return f"different rows tie on {key.strip()}, so their order is not fixed"
    return None


def check(q: dict, db_root: Path) -> tuple[list[str], list[str], list[tuple]]:
    """Problems that fail the question, warnings, and the answer rows."""
    problems, warnings = [], []
    sql = normalize_sql(q["query"])
    if "distinct" in q["query"].lower():
        problems.append("uses DISTINCT, which the scorer removes; use GROUP BY instead")
    db_path = db_root / q["db_id"] / f"{q['db_id']}.sqlite"
    start = time.time()
    try:
        rows = run(db_path, sql)
    except sqlite3.Error as e:
        return [f"query fails: {e}"], warnings, []
    if time.time() - start > 5:
        problems.append("query is too slow (over 5 s)")
    if not rows:
        problems.append("answer is empty")
    elif all(v is None or v == 0 for row in rows for v in row):
        problems.append("answer is only NULL or 0")
    if len(rows) > MAX_ROWS:
        problems.append(f"answer has {len(rows)} rows (max {MAX_ROWS})")
    if "order by" in sql.lower() and rows:
        tie = tie_problem(db_path, sql)
        if tie:
            (warnings if tie.startswith("cannot") else problems).append(tie)
    elif "limit" in sql.lower():
        problems.append("LIMIT without ORDER BY")
    if any(isinstance(v, float) and round(v, 2) != v for row in rows for v in row):
        warnings.append("unrounded decimal in the answer; ask for 2 decimal places and use ROUND(x, 2)")
    return problems, warnings, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", default=str(HERE / "questions.json"))
    parser.add_argument("--db-root", default=str(HERE / "database"))
    parser.add_argument("--show", type=int, nargs="*", default=[], help="question ids whose answers to print")
    parser.add_argument("--show-all", action="store_true", help="print every question with its answer")
    args = parser.parse_args()

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    failed = 0
    seen_ids, seen_text = set(), set()
    for q in questions:
        problems, warnings, rows = check(q, Path(args.db_root))
        if q["id"] in seen_ids:
            problems.append("duplicate id")
        if q["question"].lower() in seen_text:
            problems.append("duplicate question")
        seen_ids.add(q["id"])
        seen_text.add(q["question"].lower())
        for p in problems:
            print(f"FAIL  {q['id']:>3} {q['db_id']}: {p}\n      {q['question']}")
        for w in warnings:
            print(f"warn  {q['id']:>3} {q['db_id']}: {w}")
        if args.show_all or q["id"] in args.show:
            more = f" ... ({len(rows)} rows)" if len(rows) > 8 else ""
            print(f"[{q['id']}] {q['question']}\n    {q['query']}\n    -> {rows[:8]}{more}\n")
        failed += bool(problems)

    print()
    for db in sorted({q["db_id"] for q in questions}):
        mix = Counter(q["difficulty"] for q in questions if q["db_id"] == db)
        total = sum(mix.values())
        print(f"{db}: {total} questions | " + ", ".join(f"{d} {mix[d]} ({mix[d] / total:.0%})" for d in ("easy", "medium", "hard")))
    print(f"{len(questions) - failed} of {len(questions)} pass" + ("" if failed else ": ALL CHECKS PASSED"))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
