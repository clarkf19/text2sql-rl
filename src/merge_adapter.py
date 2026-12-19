"""Merge a LoRA adapter into its base model and save the result as a full model (step 23, SFT -> GRPO).

    python -m src.merge_adapter --adapter <sft output>/lora --out /kaggle/working/sft-merged

GRPO then trains a new LoRA on top of the merged model, exactly as it does on the base model. Merging first keeps
vLLM, which writes the answers during training, working with one adapter as before. Runs on the CPU in a minute or two.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct", help="the base model the adapter was trained on")
    parser.add_argument("--adapter", required=True, help="folder with adapter_config.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16, device_map="cpu")
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    merged.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.model).save_pretrained(args.out)
    print(f"merged {args.adapter} into {args.model} -> {args.out}")


if __name__ == "__main__":
    main()
