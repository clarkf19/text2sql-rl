# SFT baseline: Qwen2.5-Coder-1.5B on Spider (step 15)

**Execution accuracy on Spider dev: 78.3%** (810 of 1034), up from 52.8% zero-shot. The official script
gives the same number. This is the score GRPO has to beat on Spider dev.

| Model | Spider dev |
|---|---|
| 1.5B zero-shot | 52.8% |
| **1.5B SFT** | **78.3%** |
| 7B-AWQ zero-shot (reference) | 80.8% |

By difficulty (official script): easy 92.3%, medium 83.6%, hard 67.2%, extra hard 54.8%.

Of the 224 misses, 151 ran but returned the wrong rows and 73 (7% of all questions) failed.

## Setup

`notebooks/04_sft.ipynb` with `MODE = "full"`, code at commit `b2417c3`, 17 December 2026, Kaggle T4 x2, seed and
other settings as in `src/train_sft.py`.

- LoRA rank 32, learning rate 2e-4, 2 epochs (about 816 steps of 16 questions).
- 6,530 training questions (27 skipped as too long) and 443 validation questions from held-out training databases.
- Took about 3.5 hours in total. Peak GPU memory was 11.4 GB.

## What happened in training

| Step | 100 | 200 | 300 | 400 | **500** | 600 | 700 | 800 |
|---|---|---|---|---|---|---|---|---|
| Validation loss | 0.152 | 0.157 | 0.154 | 0.148 | **0.147** | 0.151 | 0.158 | 0.157 |

Validation loss was lowest at step 500, then rose while training loss kept falling (to 0.037), so the model was
starting to overfit. The saved adapter is the step 500 checkpoint. More epochs are unlikely to help.

## Limits

- One run with one seed.
- Spider dev only. BIRD dev and the fresh test set haven't been scored yet.
- The model answers without `<think>`, because Spider has no written reasoning. This matters for step 23 (SFT → GRPO).
