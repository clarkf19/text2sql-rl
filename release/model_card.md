---
license: apache-2.0
base_model: Qwen/Qwen2.5-Coder-1.5B-Instruct
base_model_relation: quantized
language: [en, hi]
pipeline_tag: text-generation
tags: [text-to-sql, hinglish, grpo, reinforcement-learning, sqlite, gguf]
datasets: [clarkfern/text2sql-hinglish-eval]
---

# Text-to-SQL in English and Hinglish: Qwen2.5-Coder-1.5B trained with GRPO

Turns a question and a SQLite schema into one query. It was trained with reinforcement learning (GRPO), where the reward came from running
each query, on English questions and Hinglish ones (Hindi in Roman script).

[Try the demo](https://huggingface.co/spaces/clarkfern/text2sql-demo) · [Our test questions](https://huggingface.co/datasets/clarkfern/text2sql-hinglish-eval)

Share of questions answered correctly by the full-size model, with 500 of Spider's dev questions and 119 of our own in both languages:

| | Spider (500), English | Spider (500), Hinglish | Ours (119), English | Ours (119), Hinglish |
|---|---|---|---|---|
| Before training | 53.0% | 35.2% | 34.5% | 23.5% |
| Fine-tuned (SFT), English only | 79.4% | 52.2% | 55.5% | 31.9% |
| GRPO, English only | 75.0% | 52.0% | 55.5% | 34.5% |
| **This model: GRPO, English and Hinglish** | 74.6% | **57.4%** | 57.1% | **40.3%** |

- The Hinglish training questions help in Hinglish: +5.4 points on Spider (p < 0.001) and +5.9 on ours (p = 0.016) over the same GRPO run
  without them, with no measurable loss in English.
- **We don't claim that reinforcement learning beats fine-tuning.** The two English-only models are level in Hinglish, and we did not
  fine-tune a model on the Hinglish questions.
- On all 1,034 Spider dev questions, this model gets 75.0%.
- One training run per model.

## The file

`text2sql-grpo-hinglish-q4_k_m.gguf` is the model shrunk to 4 bits (0.99 GB), so it runs on a CPU with llama.cpp.
On our 119 questions it got 61.3% right in English and 39.5% in Hinglish, against 57.1% and 40.3% for the full-size model. Both
differences could easily be chance (p = 0.23 and 1.0).

## Use

Use the prompt format from [`src/prompts.py`](https://huggingface.co/spaces/clarkfern/text2sql-demo/blob/main/src/prompts.py) in the demo,
with temperature 0. Other formats were not tested.

## Limits

- **It is often wrong** on databases it has not seen: about 4 in 10 questions in English and 6 in 10 in Hinglish. Read each query, and run it
  with read-only access.
- In the English-only GRPO model, the most common mistakes were missing or wrong joins and wrong columns.
- An LLM drafted the Hinglish questions, for training and for testing. People read all the test questions, but only a tenth of the training
  ones. Real users may type differently.
- SQLite only.

## Training

1,200 GRPO steps, 8 answers per question, LoRA rank 32, learning rate 5e-6. The questions come from the training set of
[Spider](https://yale-lily.github.io/spider) (CC BY-SA 4.0): 4,508 in English, and 1,500 of them also in Hinglish.
