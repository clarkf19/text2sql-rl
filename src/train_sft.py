"""SFT baseline: LoRA fine-tune on Spider train (step 15).

    python -m src.train_sft --spider <spider folder> --out <output folder>

The input is the prompt from ``src/prompts.py`` (the same one the baselines used) and the
target is the correct query in a ```sql block. Only the answer counts towards the loss.
Spider has no written reasoning, so this model learns to answer without <think>.

Some training databases are held out for validation, so nothing is tuned on Spider dev.
Run the same command again to continue from the last checkpoint in --out.
"""

import argparse
import json
import random

from src.prompts import build_prompt, spider_db_path

BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SEED = 3407


def split_by_database(examples: list[dict], n_val_dbs: int, seed: int = SEED) -> tuple[list[dict], list[dict]]:
    """(train, validation), with no database in both: dev databases are unseen too."""
    dbs = sorted({ex["db_id"] for ex in examples})
    val_dbs = set(random.Random(seed).sample(dbs, n_val_dbs))
    return [ex for ex in examples if ex["db_id"] not in val_dbs], [ex for ex in examples if ex["db_id"] in val_dbs]


def format_answer(sql: str) -> str:
    return f"```sql\n{sql.strip().rstrip(';').strip()}\n```"


def encode(example: dict, db_root: str, tokenizer, max_prompt_tokens: int = 1500) -> dict | None:
    """Token ids and labels for one question, or None if its prompt is too long."""
    count = lambda s: len(tokenizer.encode(s))
    prompt = build_prompt(
        spider_db_path(db_root, example["db_id"]), example["question"], max_tokens=max_prompt_tokens, count_tokens=count
    )
    if not prompt.fits:
        return None
    text = tokenizer.apply_chat_template(prompt.messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer.encode(text, add_special_tokens=False)
    answer_ids = tokenizer.encode(format_answer(example["query"]) + tokenizer.eos_token, add_special_tokens=False)
    return {
        "input_ids": prompt_ids + answer_ids,
        "attention_mask": [1] * (len(prompt_ids) + len(answer_ids)),
        "labels": [-100] * len(prompt_ids) + answer_ids,  # -100 = ignored by the loss
    }


def main():
    parser = argparse.ArgumentParser(description="LoRA SFT on Spider train")
    parser.add_argument("--spider", required=True, help="folder with train_spider.json and database/")
    parser.add_argument("--out", required=True, help="checkpoints go here, the final adapter in <out>/lora")
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=-1, help="stop early; for test runs")
    parser.add_argument("--limit", type=int, help="use only this many questions; for test runs")
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--val-dbs", type=int, default=8)
    parser.add_argument("--run-name", default="qwen1.5b-sft")
    parser.add_argument("--report-to", default="none", choices=["none", "wandb"])
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
        set_seed,
    )
    from transformers.trainer_utils import get_last_checkpoint

    set_seed(SEED)
    gpu = torch.cuda.is_available()
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    with open(f"{args.spider}/train_spider.json", encoding="utf-8") as f:
        examples = json.load(f)
    train, val = split_by_database(examples, args.val_dbs)
    if args.limit:
        rng = random.Random(SEED)
        train = rng.sample(train, min(args.limit, len(train)))
        val = rng.sample(val, min(args.limit // 4, len(val)))

    def dataset(name, split):
        rows = [encode(ex, f"{args.spider}/database", tokenizer) for ex in split]
        kept = [row for row in rows if row]
        longest = max(len(row["input_ids"]) for row in kept)
        print(f"{name}: {len(kept)} questions, {len(rows) - len(kept)} too long, longest {longest} tokens", flush=True)
        return Dataset.from_list(kept)

    train_ds, val_ds = dataset("train", train), dataset("validation", val)
    print("the model learns to write:", repr(tokenizer.decode([t for t in train_ds[0]["labels"] if t != -100])))

    # T4s have no bf16: base weights in fp16, LoRA weights in fp32 (peft's default), fp16 autocast
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16 if gpu else torch.float32)
    model.config.use_cache = False
    model.enable_input_require_grads()  # needed for gradient checkpointing with frozen base weights
    model = get_peft_model(
        model,
        LoraConfig(r=args.rank, lora_alpha=args.rank * 2, target_modules=TARGET_MODULES, task_type="CAUSAL_LM"),
    )
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.out,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            weight_decay=0.01,
            per_device_train_batch_size=2,  # small, because the logits of long prompts need a lot of memory
            gradient_accumulation_steps=8,  # 16 questions per step
            per_device_eval_batch_size=2,
            group_by_length=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            fp16=gpu,
            prediction_loss_only=True,
            eval_strategy="steps",
            eval_steps=args.save_steps,
            save_steps=args.save_steps,
            save_total_limit=2,
            load_best_model_at_end=True,  # keep the checkpoint with the lowest validation loss
            logging_steps=10 if args.max_steps < 0 else 1,
            disable_tqdm=True,
            report_to=args.report_to,
            run_name=args.run_name,
            seed=SEED,
        ),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100),
    )
    checkpoint = get_last_checkpoint(args.out)
    print("continuing from" if checkpoint else "starting from the base model", checkpoint or "", flush=True)
    trainer.train(resume_from_checkpoint=checkpoint)

    trainer.save_model(f"{args.out}/lora")
    tokenizer.save_pretrained(f"{args.out}/lora")
    with open(f"{args.out}/summary.json", "w") as f:
        json.dump(
            {"args": vars(args), "steps": trainer.state.global_step, "best_checkpoint": trainer.state.best_model_checkpoint,
             "best_val_loss": trainer.state.best_metric, "n_train": len(train_ds), "n_val": len(val_ds),
             "log": trainer.state.log_history}, f, indent=2)
    print(f"best validation loss {trainer.state.best_metric:.4f} at {trainer.state.best_model_checkpoint}")
    if gpu:
        print(f"peak GPU memory: {torch.cuda.max_memory_reserved() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
