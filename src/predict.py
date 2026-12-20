"""Write one SQL query per question with vLLM, for a base model or a LoRA adapter.

    python -m src.predict --examples <spider>/dev.json --db-root <spider>/database \\
        --adapter <folder>/lora --out pred.txt

Same settings as the step 9 baselines: same prompt, greedy decoding, at most 512 new tokens.
BIRD needs ``--max-prompt-tokens 6000 --max-model-len 8192``, because its schemas are much larger. Its hints ("evidence")
go into the prompt.
Score the file with ``python -m src.evaluate``.
"""

import argparse
import json
import os

from src.prompts import build_prompt, spider_db_path
from src.rewards import extract_sql


def to_line(completion: str) -> str:
    """The query on a single line; "SELECT 1" if there is none, as in the baselines."""
    return " ".join((extract_sql(completion) or "SELECT 1").split())


def main():
    parser = argparse.ArgumentParser(description="Greedy predictions with vLLM")
    parser.add_argument("--examples", required=True)
    parser.add_argument("--db-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter", help="LoRA folder; leave out for the base model")
    parser.add_argument("--limit", type=int, help="only the first questions; for test runs")
    parser.add_argument("--max-prompt-tokens", type=int, default=1500, help="shrink the schema above this length")
    parser.add_argument("--no-think", action="store_true", help="for a model trained with --no-think")
    parser.add_argument("--max-model-len", type=int, default=4096, help="prompt + answer")
    args = parser.parse_args()

    # T4 fix, see docs/kaggle-setup.md. Must be set before vllm is imported.
    os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    with open(args.examples, encoding="utf-8") as f:
        examples = json.load(f)[: args.limit]
    lora_settings = {"enable_lora": True, "max_lora_rank": 64} if args.adapter else {}
    llm = LLM(model=args.model, dtype="float16", max_model_len=args.max_model_len, gpu_memory_utilization=0.85,
              **lora_settings)
    tokenizer = llm.get_tokenizer()

    texts, not_fit = [], 0
    for ex in examples:
        prompt = build_prompt(
            spider_db_path(args.db_root, ex["db_id"]), ex["question"], count_tokens=lambda s: len(tokenizer.encode(s)),
            max_tokens=args.max_prompt_tokens, evidence=ex.get("evidence"), think=not args.no_think,
        )
        not_fit += not prompt.fits
        texts.append(tokenizer.apply_chat_template(prompt.messages, tokenize=False, add_generation_prompt=True))

    outputs = llm.generate(
        texts,
        SamplingParams(temperature=0, max_tokens=512),
        lora_request=LoRARequest("adapter", 1, args.adapter) if args.adapter else None,
    )
    completions = [o.outputs[0].text for o in outputs]
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(to_line(c) + "\n" for c in completions)
    no_sql = sum(extract_sql(c) is None for c in completions)
    print(f"{len(completions)} predictions | prompt didn't fit: {not_fit} | no SQL: {no_sql}")
    print("first answer:\n" + completions[0])


if __name__ == "__main__":
    main()
