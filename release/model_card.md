---
license: apache-2.0
base_model: Qwen/Qwen2.5-Coder-1.5B-Instruct
language: [en]
pipeline_tag: text-generation
tags: [text-to-sql, grpo, reinforcement-learning, sqlite]
---

# Qwen2.5-Coder-1.5B, GRPO for text-to-SQL

Turns an English question and a SQLite schema into one query. Trained with GRPO: the reward came from running each query.

| | Spider dev | BIRD dev | Our databases (119) |
|---|---|---|---|
| Before training | 53.1% | 25.2% | 34.5% |
| Fine-tuned (SFT), for comparison | 78.3% | 32.1% | 55.5% |
| **This model** | **76.5%** | **33.8%** | **56.3%** |

It clearly beats the base model. **It does not beat fine-tuning:** those gaps are not statistically significant. One training run.

The 4-bit file `text2sql-grpo-q4_k_m.gguf` (0.99 GB) runs on a CPU. It got 72 of our 119 questions right, against 67 for the full-size
model; that difference could easily be chance.

## Use

Use the prompt format from `src/prompts.py` in our repo, with temperature 0. Other formats were not tested.

## Limits

- It gets more than 4 in 10 questions wrong on databases it has not seen. Read each query, and run it with read-only access.
- Its most common mistakes are missing or wrong joins and wrong columns.
- It is much weaker in Hinglish: 34.5% on our 119 questions, against 55.5% for the same questions in English.
- SQLite only.

## Training

1,200 GRPO steps, 8 answers per question, on 4,508 questions from [Spider](https://yale-lily.github.io/spider)'s training set. LoRA rank 32, learning rate 5e-6.
