# Ablations (step 29)

Each run changes one thing in the 1,200-step GRPO run from the base model (`results/grpo_long_runs.md`).
All three score a little below the normal run, but with one run of each, none of the gaps is clearly more than chance.

| # | Ablation | Status | Spider dev |
|---|---|---|---|
| | The normal run | done | 76.3% |
| 1 | No 0.1 reward for queries that run but return wrong rows | done | 75.7% |
| 2 | 4 answers per question instead of 8 | done | 74.6% |
| 3 | No `<think>`: the prompt asks for the SQL only | done | 74.4% |

## 1. No 0.1 bonus

**The bonus makes no measurable difference.** Without it the model gets 783 of 1,034 questions right, with it 789. A gap of
0.6 points is well within noise: the standard error of one score is about 1.3 points, and there is only one run of each.

`notebooks/05_grpo.ipynb` with `RUNS_BONUS = False`, commit `a5f696d`, 19 December 2026, Kaggle
`clarkfernandes/05-grpo-nobonus` version 1, W&B [nllzyvpo](https://wandb.ai/dalalyashvi8706-personal-use/text2sql-rl/runs/nllzyvpo).
Took 3.2 hours. Full numbers: `ablation_no_bonus_result.json`.

| | With the bonus | Without |
|---|---|---|
| Spider dev, right | 789 (76.3%) | 783 (75.7%) |
| Spider dev, wrong rows | 175 | 173 |
| Spider dev, failed | 70 | 78 |
| Training answers right, first → last fifth | 56.1% → 80.9% | 60.7% → 82.4% |
| Training answers that run, first → last fifth | 74.1% → 93.0% | 76.8% → 93.6% |
| Groups with no signal, whole run | 43.7% | 53.9% |

- The model learned to write queries that run just as well without being paid for it, because a correct query has to run.
- More groups gave no signal without the bonus, as expected: wrong rows and failed queries now score the same. It didn't hurt.
- Reward-hacking check: no sign of it. In any 50 steps, trivial queries are at most 2.1% of answers, `SELECT *` at most 2.0%, and
  `LIMIT 1` where the correct query has none at most 3.1%.
- In the late answers printed, the `<think>` text is only a copy of the query. That makes ablation 3 worth running.

**Limits:** one run of each, scored on Spider dev only. The comparison uses totals, not a question-by-question test.

## 2. 4 answers per question instead of 8

**4 answers score a little lower, but the gap could be chance.** The model gets 771 of 1,034 questions right, against 789 with 8
answers: 1.7 points lower. The standard error of a difference between two such scores is about 1.9 points, and there is only
one run of each. Training took 40% less time per step. We keep 8 answers.

`notebooks/05_grpo.ipynb` with `NUM_ANSWERS = 4`, commit `78cd58f`, 20 December 2026, Kaggle
`clarkfernandes/05-grpo-4answers` version 1, W&B [u6jl14q7](https://wandb.ai/dalalyashvi8706-personal-use/text2sql-rl/runs/u6jl14q7).
Took 2.3 hours. Full numbers: `ablation_4answers_result.json`.

| | 8 answers | 4 answers |
|---|---|---|
| Spider dev, right | 789 (76.3%) | 771 (74.6%) |
| Spider dev, wrong rows | 175 | 179 |
| Spider dev, failed | 70 | 84 |
| Training answers right, first → last fifth | 56.1% → 80.9% | 57.6% → 80.4% |
| Training answers that run, first → last fifth | 74.1% → 93.0% | 75.1% → 90.9% |
| Groups with no signal, whole run | 43.7% | 57.7% |
| Seconds per step | 10.1 | 6.1 |

- More groups gave no signal, as expected: 4 answers are more likely to all score the same than 8.
- Reward-hacking check: no sign of it. In any 50 steps, trivial queries are at most 2.0% of answers, `SELECT *` at most 2.2%, and
  `LIMIT 1` where the correct query has none at most 3.0%.

**Limits:** one run of each, scored on Spider dev only. Both runs took 1,200 steps on 2 questions each, so this run trained on
half as many answers. It doesn't say how 4 answers would do with the same total number of answers (2,400 steps).

## 3. No `<think>`

**Without `<think>` the score is a little lower, but the gap could be chance.** The model gets 769 of 1,034 questions right,
against 789 with it: 1.9 points lower. The standard error of a difference between two such scores is about 1.9 points, and
there is only one run of each. Training took about 25% less time per step. We keep `<think>`.

`notebooks/05_grpo.ipynb` with `THINK = False`, commit `da92f6e`, 20 December 2026, Kaggle
`clarkfernandes/05-grpo-nothink` version 1, W&B [s29pyi8s](https://wandb.ai/dalalyashvi8706-personal-use/text2sql-rl/runs/s29pyi8s).
Took 2.7 hours. Full numbers: `ablation_no_think_result.json`. The prompt leaves out `<think>` in both training and scoring.

| | With `<think>` | Without |
|---|---|---|
| Spider dev, right | 789 (76.3%) | 769 (74.4%) |
| Spider dev, wrong rows | 175 | 193 |
| Spider dev, failed | 70 | 72 |
| Training answers right, first → last fifth | 56.1% → 80.9% | 65.1% → 83.3% |
| Training answers that run, first → last fifth | 74.1% → 93.0% | 80.3% → 94.8% |
| Groups with no signal, whole run | 43.7% | 54.2% |
| Seconds per step | 10.1 | 7.5 |

- The higher score on training answers didn't carry over to Spider dev.
- The prompt worked as intended: none of the training answers has a `<think>` block.
- Reward-hacking check: no sign of it. In any 50 steps, trivial queries are at most 2.2% of answers, `SELECT *` at most 2.0%, and
  `LIMIT 1` where the correct query has none at most 3.0%.

**Limits:** one run of each, scored on Spider dev only. The comparison uses totals, not a question-by-question test. The base
model was never scored with this shorter prompt, so we can't say how much of the result comes from the prompt alone.
