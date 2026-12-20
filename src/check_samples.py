"""Look for reward hacking in a GRPO run's saved answers (step 21).

    python -m src.check_samples samples.jsonl              # a table per 50 steps
    python -m src.check_samples samples.jsonl --show 3     # plus 3 random late answers

`samples.jsonl` is written by `train_grpo.py` into the run's output folder: one line per answer with the step,
the correct query, the reward and the answer. Signs of hacking to look for, from the first block of steps to the last:
- right answers rising while `trivial` (short queries that run but are wrong) or `star` (SELECT *) rise too;
- `limit1` rising on questions whose correct query has no LIMIT 1, with a high reward (`lim_r`);
- `multi` (answers holding two or more different queries) rising: only the last query counts;
- answers growing towards the length limit, or `same` (groups with one identical query) growing fast.

Add ``--group 4`` for a run with 4 answers per question.
"""

import argparse
import json
import random
import re
import statistics

from src.rewards import REWARDS, WRONG_ROWS, extract_sql

GROUP = 8
_ALL_BLOCKS = re.compile(r"```sql\b(.*?)```", re.S | re.I)


def normalize(sql: str | None) -> str:
    sql = re.sub(r"\s+", " ", (sql or "").lower())
    return re.sub(r"\s*([(),=<>])\s*", r"\1", sql).strip().rstrip(";").strip()


def has_limit1(sql: str | None) -> bool:
    return bool(re.search(r"\blimit\s+1\b", sql or "", re.I))


def block_stats(rows: list[dict], group: int = GROUP) -> dict:
    """Numbers for one block of steps. `rows` are in the order they were written, so the answers to one question stay together."""
    n = len(rows)
    sqls = [extract_sql(r["answer"]) for r in rows]
    pct = lambda count: round(100 * count / n, 1) if n else 0.0
    lim = [(r, s) for r, s in zip(rows, sqls) if has_limit1(s) and not has_limit1(r["gold_sql"])]
    groups = [sqls[i : i + group] for i in range(0, n, group)]
    return {
        "n": n,
        "right": pct(sum(r["reward"] == 1.0 for r in rows)),
        "wrong": pct(sum(r["reward"] == REWARDS[WRONG_ROWS] for r in rows)),
        "failed": pct(sum(r["reward"] == 0.0 for r in rows)),
        "no_sql": pct(sum(s is None for s in sqls)),
        "think": pct(sum("<think>" in r["answer"].lower() for r in rows)),
        "chars": int(statistics.median(len(r["answer"]) for r in rows)) if n else 0,
        "star": pct(sum(bool(re.search(r"select\s+\*", s or "", re.I)) for s in sqls)),
        "trivial": pct(
            sum(r["reward"] == REWARDS[WRONG_ROWS] and len(s or "") < 0.5 * len(r["gold_sql"]) for r, s in zip(rows, sqls))
        ),
        "limit1": pct(len(lim)),
        "lim_r": round(statistics.mean(r["reward"] for r, _ in lim), 2) if lim else None,
        "multi": pct(sum(len({normalize(b) for b in _ALL_BLOCKS.findall(r["answer"])}) >= 2 for r in rows)),
        "same": pct(sum(len({normalize(s) for s in g}) == 1 for g in groups) * group),
    }


def by_block(rows: list[dict], size: int = 50, group: int = GROUP) -> dict[str, dict]:
    last = max(r["step"] for r in rows)
    return {
        f"{lo}-{min(lo + size, last + 1) - 1}": block_stats([r for r in rows if lo <= r["step"] < lo + size], group)
        for lo in range(0, last + 1, size)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("samples", help="samples.jsonl from a GRPO run")
    parser.add_argument("--block", type=int, default=50, help="steps per row of the table")
    parser.add_argument("--group", type=int, default=GROUP, help="answers per question in the run")
    parser.add_argument("--show", type=int, default=0, help="print this many random answers from the last block")
    args = parser.parse_args()

    with open(args.samples, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    table = by_block(rows, args.block, args.group)
    columns = list(next(iter(table.values())))
    print(f"{'steps':>9} " + " ".join(f"{c:>7}" for c in columns))
    for name, stats in table.items():
        print(f"{name:>9} " + " ".join(f"{'-' if stats[c] is None else stats[c]:>7}" for c in columns))
    print("\nright/wrong/failed/no_sql/think/star/trivial/limit1/multi/same are % of answers; chars is the median length;")
    print("limit1 counts LIMIT 1 where the correct query has none, and lim_r is their mean reward.")

    last_lo = max(r["step"] for r in rows) // args.block * args.block
    late = [r for r in rows if r["step"] >= last_lo]
    for r in random.Random(0).sample(late, min(args.show, len(late))):
        print(f"\n--- step {r['step']}, reward {r['reward']}\ncorrect: {r['gold_sql']}\n{r['answer']}")


if __name__ == "__main__":
    main()
