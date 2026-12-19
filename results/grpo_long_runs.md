# The long GRPO runs (step 23)

`notebooks/05_grpo.ipynb` with `MODE = "full"` and 1,200 steps, commit `d17e7d9`, run on 18 December 2026. Both runs use the
4,508 questions of `train_filtered.json`, learning rate 5e-6, LoRA rank 32 and the execution reward only. They differ only in
the starting model.

| Run | Kaggle | W&B | Full numbers |
|---|---|---|---|
| GRPO from the base model | `clarkfernandes/05-grpo` version 4 | [ljxqq7hz](https://wandb.ai/dalalyashvi8706-personal-use/text2sql-rl/runs/ljxqq7hz) | `grpo_long_result_base.json` |
| SFT → GRPO | `clarkfernandes/05-grpo-sft` version 1 | [zigfr0eg](https://wandb.ai/dalalyashvi8706-personal-use/text2sql-rl/runs/zigfr0eg) | `grpo_long_result_sft.json` |

## Spider dev (1,034 questions)

| Model | Execution accuracy | Right | Wrong rows | Failed |
|---|---|---|---|---|
| 1.5B zero-shot | 52.8% | | | |
| 1.5B GRPO, 250 steps (step 19) | 58.1% | 601 | 223 | 210 |
| **1.5B GRPO, 1,200 steps** | **76.3%** | 789 | 175 | 70 |
| 1.5B SFT | 78.3% | 810 | | |
| **1.5B SFT → GRPO** | **78.7%** | 814 | 160 | 60 |

- **GRPO from the base model works:** 23.5 points above zero-shot, without training on the correct queries as targets.
  It is still 2 points behind SFT.
- **SFT → GRPO is level with SFT, not clearly better.** It gets 4 more questions right out of 1,034. The standard error of one
  score is about 1.3 points, so this is within noise. Don't report it as an improvement.

## Training

| | Base: first fifth | Base: last fifth | SFT: first fifth | SFT: last fifth |
|---|---|---|---|---|
| Share of answers that are right | 56.1% | 80.9% | 93.3% | 94.9% |
| Share of answers that run | 74.1% | 93.0% | 96.4% | 98.3% |
| Groups with no signal (all answers scored the same) | 14.6% | 58.5% | 76.2% | 89.0% |

- 1,200 steps cover 2,400 of the 4,508 questions (53%).
- **SFT → GRPO had little to learn from.** The SFT model was trained on Spider's training set and already got 93% of these
  questions right, so 84% of groups gave no signal. The step 18 filter measured difficulty with the base model, not this one.
- The base run's share of right answers rose quickly until about step 550 (80%) and then moved between 75% and 84%.
- 10.1 and 5.4 s per step, faster than the 20 s expected, because answers got shorter. The runs took 3.6 and 2.0 hours.
- Peak GPU memory 14.7 and 14.1 GB; no out-of-memory error, and no answer was cut off.

## Reward-hacking check

From the `src/check_samples.py` table that each run prints (19,200 answers per run) and 3 late answers from each run. **No sign of
hacking:**

- `LIMIT 1` where the correct query has none: at most 3% of answers in any 50 steps.
- Trivial queries: at most 2.4%. `SELECT *`: at most 2%. Several queries in one answer: 0% in late steps.
- The base run's answers shrank from about 650 to 190 characters. It kept the `<think>` tags (99.5%), but in the late answers
  printed, the text in them only restates the question. This is not cheating, but it is not reasoning either.
- Identical queries within a group rose from 0% to 20–29% (base) and from 44% to 51–72% (SFT), so there is less variety to learn from.

## What this means for the next runs

- For SFT → GRPO to gain more, it needs questions the SFT model gets wrong some of the time: rerun the step 18 filter with the
  SFT model. More steps on the current file are unlikely to help.
- The step 25 checkpoint question, whether GRPO beats the base model on Spider dev, is a clear yes.
- Step 24 should show whether GRPO holds up better than SFT on BIRD dev and the fresh set, which neither trained on.
