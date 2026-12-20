# Ablations (step 29)

Each run changes one thing in the 1,200-step GRPO run from the base model (`results/grpo_long_runs.md`).

| # | Ablation | Status | Spider dev |
|---|---|---|---|
| | The normal run | done | 76.3% |
| 1 | No 0.1 reward for queries that run but return wrong rows | done | 75.7% |
| 2 | 4 answers per question instead of 8 | not started | |
| 3 | With and without `<think>` | not started | |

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
