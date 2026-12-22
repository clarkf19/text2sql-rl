"""GRPO with execution rewards, using Unsloth + vLLM on one T4 (steps 16 and 19).

    python -m src.train_grpo --spider <spider folder> --out <output folder>

For each question the model writes 8 answers, ``rewards.execution_reward`` runs them, and
the model moves towards the better ones. Settings follow ``docs/reading-notes.md``, section 4.

The same training databases are held out as for SFT, so both train on the same questions.
Run the same command again to continue from the last checkpoint in --out.
"""

import argparse
import functools
import json
import os
import random

from src.prompts import build_prompt, spider_db_path
from src.rewards import CORRECT, FAILED, REWARDS, execution_reward
from src.train_sft import SEED, TARGET_MODULES, split_by_database

MAX_PROMPT_TOKENS = 1500  # as in SFT and the baselines
MAX_COMPLETION_TOKENS = 768  # 512 cut off up to 31% of the answers in the skeleton run


def completion_text(completion) -> str:
    """TRL passes chat answers as [{"role": "assistant", "content": ...}]."""
    return completion if isinstance(completion, str) else completion[0]["content"]


def make_reward_functions(
    db_root: str, num_generations: int, samples_path: str | None = None, runs_bonus: bool = True
):
    """(functions, weights) for GRPOTrainer. Only the first one trains the model.

    The others have weight 0: they are there so that W&B shows the share of correct answers,
    the share that runs, and the share of groups that teach nothing (all 8 rewards equal).

    ``runs_bonus=False`` trains on 1 for correct and 0 for everything else (step 29). The saved samples keep
    the normal scores, so that ``check_samples`` can still tell wrong rows from failed queries.
    """
    # Cached, so that the extra functions don't run the queries again.
    score = functools.lru_cache(maxsize=1024)(execution_reward)

    def scores(completions, gold_sql, db_id):
        return [
            score(completion_text(c), gold, spider_db_path(db_root, db))
            for c, gold, db in zip(completions, gold_sql, db_id)
        ]

    def trained_on(rewards):
        return rewards if runs_bonus else [float(r == REWARDS[CORRECT]) for r in rewards]

    def execution(completions, gold_sql, db_id, trainer_state=None, **kwargs):
        rewards = scores(completions, gold_sql, db_id)
        if samples_path:  # every answer is kept, to look for reward hacking later
            step = trainer_state.global_step if trainer_state else None
            with open(samples_path, "a", encoding="utf-8") as f:
                for c, gold, db, reward in zip(completions, gold_sql, db_id, rewards):
                    row = {"step": step, "db_id": db, "gold_sql": gold, "reward": reward, "answer": completion_text(c)}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return trained_on(rewards)

    def correct(completions, gold_sql, db_id, **kwargs):
        return [float(r == REWARDS[CORRECT]) for r in scores(completions, gold_sql, db_id)]

    def runs(completions, gold_sql, db_id, **kwargs):
        return [float(r > REWARDS[FAILED]) for r in scores(completions, gold_sql, db_id)]

    def no_signal(completions, gold_sql, db_id, **kwargs):
        rewards = trained_on(scores(completions, gold_sql, db_id))
        groups = [rewards[i : i + num_generations] for i in range(0, len(rewards), num_generations)]
        return [float(len(set(group)) == 1) for group in groups for _ in group]

    return [execution, correct, runs, no_signal], [1.0, 0.0, 0.0, 0.0]


def load_examples(*paths: str) -> list[dict]:
    """The questions of all the files, one file after the other. The trainer shuffles them."""
    examples = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            examples += json.load(f)
    return examples


def build_rows(
    examples: list[dict], db_root: str, count_tokens, max_prompt_tokens: int = MAX_PROMPT_TOKENS, think: bool = True
):
    """Training rows; questions whose prompt is too long are left out."""
    rows = []
    for ex in examples:
        prompt = build_prompt(
            spider_db_path(db_root, ex["db_id"]), ex["question"], max_tokens=max_prompt_tokens, count_tokens=count_tokens,
            think=think,
        )
        if prompt.fits:
            rows.append({"prompt": prompt.messages, "db_id": ex["db_id"], "gold_sql": ex["query"]})
    return rows


def longest_prompts(rows: list[dict], n: int) -> list[dict]:
    return sorted(rows, key=lambda row: -sum(len(m["content"]) for m in row["prompt"]))[:n]


def main():
    parser = argparse.ArgumentParser(description="GRPO on Spider train")
    parser.add_argument("--spider", required=True, help="folder with train_spider.json and database/")
    parser.add_argument("--out", required=True, help="checkpoints go here, the final adapter in <out>/lora")
    parser.add_argument("--train-file", help="question list to use instead of train_spider.json (step 18)")
    parser.add_argument("--extra-train-file", help="more questions to add, e.g. train_hinglish.json (step 28)")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--limit", type=int, help="use only this many questions")
    parser.add_argument("--longest", type=int, help="use only the N longest prompts; to test the memory use")
    parser.add_argument("--gpu-memory", type=float, default=0.6, help="vLLM's share; lower it if training runs out of memory")
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--no-runs-bonus", action="store_true", help="no 0.1 for queries that run but are wrong (step 29)")
    parser.add_argument("--no-think", action="store_true", help="don't ask for <think> in the prompt (step 29)")
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--val-dbs", type=int, default=8)
    parser.add_argument("--run-name", default="qwen1.5b-grpo")
    parser.add_argument("--report-to", default="none", choices=["none", "wandb"])
    args = parser.parse_args()

    # T4 fix, see docs/kaggle-setup.md. Must be set before unsloth is imported.
    os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "1")
    from unsloth import FastLanguageModel  # must be imported before trl

    import torch
    from datasets import Dataset
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig, GRPOTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=MAX_PROMPT_TOKENS + 64 + MAX_COMPLETION_TOKENS,  # 64 for the chat template
        load_in_4bit=False,
        fast_inference=True,  # vLLM writes the answers during training
        max_lora_rank=args.rank,
        gpu_memory_utilization=args.gpu_memory,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.rank,
        lora_alpha=args.rank * 2,
        target_modules=TARGET_MODULES,
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
    )

    examples = load_examples(args.train_file or f"{args.spider}/train_spider.json")
    if not args.train_file:
        examples, _ = split_by_database(examples, args.val_dbs)
    if args.extra_train_file:
        extra = load_examples(args.extra_train_file)
        print(f"adding {len(extra)} questions to {len(examples)}", flush=True)
        examples += extra
    if args.limit:
        examples = random.Random(SEED).sample(examples, min(args.limit, len(examples)))
    db_root = f"{args.spider}/database"
    rows = build_rows(examples, db_root, lambda s: len(tokenizer.encode(s)), think=not args.no_think)
    print(f"train: {len(rows)} questions, {len(examples) - len(rows)} too long", flush=True)
    if args.longest:
        rows = longest_prompts(rows, args.longest)

    os.makedirs(args.out, exist_ok=True)
    reward_funcs, reward_weights = make_reward_functions(
        db_root, args.num_generations, f"{args.out}/samples.jsonl", runs_bonus=not args.no_runs_bonus
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_funcs,
        args=GRPOConfig(
            output_dir=args.out,
            reward_weights=reward_weights,
            learning_rate=args.lr,
            adam_beta1=0.9,
            adam_beta2=0.99,
            weight_decay=0.1,
            warmup_ratio=0.1,
            lr_scheduler_type="cosine",
            optim="adamw_8bit",
            per_device_train_batch_size=args.num_generations,  # counts answers: one question
            gradient_accumulation_steps=2,  # 2 questions per step
            num_generations=args.num_generations,
            max_prompt_length=MAX_PROMPT_TOKENS + 64,
            max_completion_length=MAX_COMPLETION_TOKENS,
            temperature=0.8,
            beta=0.0,
            epsilon=0.2,
            epsilon_high=0.28,
            loss_type="dapo",
            mask_truncated_completions=True,
            max_steps=args.max_steps,
            logging_steps=1,
            save_steps=args.save_steps,
            save_total_limit=2,
            max_grad_norm=1.0,
            disable_tqdm=True,
            report_to=args.report_to,
            run_name=args.run_name,
            seed=SEED,
        ),
        train_dataset=Dataset.from_list(rows),
    )
    checkpoint = get_last_checkpoint(args.out)
    print("continuing from" if checkpoint else "starting from the base model", checkpoint or "", flush=True)
    trainer.train(resume_from_checkpoint=checkpoint)

    model.save_lora(f"{args.out}/lora")
    summary = {"args": vars(args), "n_train": len(rows), "steps": trainer.state.global_step,
               "peak_gpu_gb": round(torch.cuda.max_memory_reserved() / 1e9, 1), "log": trainer.state.log_history}
    if args.report_to == "wandb":
        import wandb

        summary["wandb_path"], summary["wandb_url"] = wandb.run.path, wandb.run.url
        wandb.finish()
    with open(f"{args.out}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"done: {summary['steps']} steps, peak GPU memory {summary['peak_gpu_gb']} GB")


if __name__ == "__main__":
    main()
