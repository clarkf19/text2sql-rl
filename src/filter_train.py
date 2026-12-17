"""Choose the training questions that GRPO can learn from (step 18).

    python -m src.filter_train sample --spider <spider folder> --out <folder> --shard 0 --shards 2
    python -m src.filter_train merge --spider <spider folder> --out <folder>

``sample`` drops questions whose correct query fails, takes over 5 s or returns no rows. The base
model then answers each remaining question 8 times, with the same settings as the GRPO run.
``merge`` keeps the questions with 1 to 7 correct answers: if all 8 are right or all 8 are wrong,
GRPO learns next to nothing. It writes <folder>/train_filtered.json, in Spider's own format.

The 8 validation databases are left out, as in SFT and GRPO. Run ``sample`` again to continue after a stop.
"""

import argparse
import functools
import json
import os
import random
from collections import Counter
from pathlib import Path

from src.prompts import build_prompt, spider_db_path
from src.rewards import CORRECT, REWARDS, execution_reward, normalize_sql
from src.sql_runner import run_sql
from src.train_grpo import MAX_COMPLETION_TOKENS, MAX_PROMPT_TOKENS
from src.train_sft import BASE_MODEL, SEED, split_by_database

N_ANSWERS = 8
SAMPLED = "sampled"


def load_examples(spider: str, limit: int | None = None) -> list[dict]:
    """Spider train without the validation databases; the same list in the same order every time."""
    with open(f"{spider}/train_spider.json", encoding="utf-8") as f:
        examples, _ = split_by_database(json.load(f), 8)
    return random.Random(SEED).sample(examples, limit) if limit else examples


def gold_problem(example: dict, db_root: str) -> str | None:
    """Why the correct query can't be used for training, or None if it is fine."""
    rows, error = run_sql(spider_db_path(db_root, example["db_id"]), normalize_sql(example["query"]), timeout_s=5.0)
    if error:
        return "correct query fails"
    return None if rows else "correct query returns no rows"


def group_of(record: dict) -> str:
    """The reason a question is dropped, or "kept"."""
    if record["status"] != SAMPLED:
        return record["status"]
    n_correct = record["rewards"].count(REWARDS[CORRECT])
    if n_correct == 0:
        return "never right"
    return "always right" if n_correct == len(record["rewards"]) else "kept"


def read_records(path: Path) -> list[dict]:
    """Finished questions; a line cut off by a stopped session is ignored."""
    records = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return records


def merge(examples: list[dict], records: list[dict]) -> tuple[list[dict], dict]:
    """(kept examples, summary). Fails if any question is missing."""
    by_index = {r["index"]: r for r in records}
    missing = [i for i in range(len(examples)) if i not in by_index]
    if missing:
        raise ValueError(f"{len(missing)} questions have no result yet: run sample again")
    groups = [group_of(by_index[i]) for i in range(len(examples))]
    kept = [ex for ex, group in zip(examples, groups) if group == "kept"]
    sampled = [by_index[i]["rewards"] for i in range(len(examples)) if by_index[i]["status"] == SAMPLED]
    right = [rewards.count(REWARDS[CORRECT]) for rewards in sampled]
    summary = {
        "questions": len(examples),
        "kept": len(kept),
        "groups": dict(Counter(groups).most_common()),
        "answers_per_question": N_ANSWERS,
        "accuracy_of_one_answer": round(sum(right) / (N_ANSWERS * len(right)), 4) if right else None,
        "at_least_one_right": round(sum(n > 0 for n in right) / len(right), 4) if right else None,
        "questions_by_number_right": {n: right.count(n) for n in range(N_ANSWERS + 1)},
        "databases_kept": len({ex["db_id"] for ex in kept}),
    }
    return kept, summary


def sample(args):
    # T4 fix, see docs/kaggle-setup.md. Must be set before vllm is imported.
    os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM, SamplingParams

    db_root = f"{args.spider}/database"
    examples = load_examples(args.spider, args.limit)
    out = Path(args.out) / f"answers-{args.shard}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    records = read_records(out)
    out.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")  # drops a cut-off line
    done = {r["index"] for r in records}
    mine = range(args.shard, len(examples), args.shards)
    todo = [i for i in mine if i not in done]
    print(f"shard {args.shard}: {len(todo)} questions to do, {len(done)} already done", flush=True)
    if not todo:
        return

    llm = LLM(model=args.model, dtype="float16", max_model_len=MAX_PROMPT_TOKENS + 64 + MAX_COMPLETION_TOKENS,
              gpu_memory_utilization=0.85, seed=SEED + args.shard)
    tokenizer = llm.get_tokenizer()
    params = SamplingParams(n=N_ANSWERS, temperature=0.8, max_tokens=MAX_COMPLETION_TOKENS)
    reward = functools.lru_cache(maxsize=4096)(execution_reward)

    for start in range(0, len(todo), args.chunk):
        texts, finished = {}, []
        chunk = todo[start : start + args.chunk]
        for i in chunk:
            ex = examples[i]
            problem = gold_problem(ex, db_root)
            if not problem:
                prompt = build_prompt(
                    spider_db_path(db_root, ex["db_id"]), ex["question"], max_tokens=MAX_PROMPT_TOKENS,
                    count_tokens=lambda s: len(tokenizer.encode(s)),
                )
                if prompt.fits:
                    texts[i] = tokenizer.apply_chat_template(prompt.messages, tokenize=False, add_generation_prompt=True)
                    continue
                problem = "prompt too long"
            finished.append({"index": i, "status": problem})
        outputs = llm.generate(list(texts.values()), params, use_tqdm=False) if texts else []
        for i, output in zip(texts, outputs):
            ex = examples[i]
            db_path = spider_db_path(db_root, ex["db_id"])
            rewards = [reward(answer.text, ex["query"], db_path) for answer in output.outputs]
            finished.append({"index": i, "status": SAMPLED, "rewards": rewards})
        with open(out, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in finished)
        print(f"shard {args.shard}: {start + len(chunk)} of {len(todo)} questions", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Filter Spider train for GRPO")
    parser.add_argument("stage", choices=["sample", "merge"])
    parser.add_argument("--spider", required=True, help="folder with train_spider.json and database/")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--shard", type=int, default=0, help="which part of the questions to do, from 0")
    parser.add_argument("--shards", type=int, default=1, help="number of parts, one per GPU")
    parser.add_argument("--chunk", type=int, default=100, help="save after this many questions")
    parser.add_argument("--limit", type=int, help="use only this many questions; for test runs")
    args = parser.parse_args()

    if args.stage == "sample":
        return sample(args)
    out = Path(args.out)
    records = [r for path in sorted(out.glob("answers-*.jsonl")) for r in read_records(path)]
    kept, summary = merge(load_examples(args.spider, args.limit), records)
    with open(out / "train_filtered.json", "w", encoding="utf-8") as f:
        json.dump(kept, f, indent=1, ensure_ascii=False)
    with open(out / "filter_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
