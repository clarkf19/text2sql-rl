# First full 1.5B GRPO run (step 19)

`notebooks/05_grpo.ipynb` with `MODE = "full"`, commit `b7a4163`, Kaggle notebook `clarkfernandes/05-grpo` version 3,
run on 18 December 2026. W&B run `qwen1.5b-grpo-20261218-cf`:
https://wandb.ai/dalalyashvi8706-personal-use/text2sql-rl/runs/o6bhepwh. Full numbers in `grpo_full_result.json`.

Qwen2.5-Coder-1.5B-Instruct, **starting from the base model** (no SFT), on the 4,508 questions of `train_filtered.json`
(step 18). 250 steps, learning rate 5e-6, LoRA rank 32, execution reward only.

## Spider dev (1,034 questions)

| Model | Execution accuracy |
|---|---|
| 1.5B zero-shot | 52.8% |
| **1.5B GRPO (this run)** | **58.1%** |
| 1.5B SFT | 78.3% |

GRPO beats the base model by 5.3 points but is 20 points behind SFT. Of the 1,034 answers, 223 ran but returned wrong rows
and 210 failed to run.

## Training

| | First fifth of steps | Last fifth |
|---|---|---|
| Share of answers that are right | 49.2% | 63.1% |
| Share of answers that run | 68.8% | 78.9% |
| Groups with no signal (all answers scored the same) | 5% | 24% |

- The reward rose steadily and had not levelled off at step 250.
- 19.6 s per step, peak GPU memory 14.5 of 15.6 GB, no out-of-memory error. `GPU_MEMORY = 0.5` works.
- No answer was cut off (longest 631 of 768 tokens).
- Stopping and resuming from a checkpoint was tested before this run (`grpo_memory_test.md`).

## What this means for the next runs

- 250 steps at 2 questions each (8 answers per question) covers about 500 of the 4,508 questions, a small fraction. The run is short, not broken.
- Groups with no signal grew from 5% to 24% as the model improved on the questions it sees, so a longer run
  will lose more of each step to them.
- SFT's lead is large. The SFT → GRPO run in step 23 starts from the 78.3% adapter, which is the most likely way to beat SFT.
  The main GRPO run in step 23 should run for many more steps (a 12-hour session has room for about 1,500).
