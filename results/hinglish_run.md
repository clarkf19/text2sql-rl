# GRPO with Hinglish training questions (step 28)

**Adding Hinglish questions makes no measurable difference on English.** The model gets 776 of 1,034 Spider dev questions
right (75.0%), against 789 (76.3%) for the normal run: 1.3 points lower. The standard error of a difference between two such
scores is about 1.9 points, and there is only one run of each. Whether it helps on Hinglish is not known yet: that is step 30.

`notebooks/05_grpo.ipynb` with `HINGLISH = True`, commit `52ad56b`, 22 December 2026, Kaggle
`clarkfernandes/05-grpo-hinglish` version 1, W&B [nm3mydm6](https://wandb.ai/dalalyashvi8706-personal-use/text2sql-rl/runs/nm3mydm6).
Took 3.3 hours. Full numbers: `hinglish_result.json`.

The only change from the normal run (`grpo_long_runs.md`) is the training data: the 1,500 Hinglish questions of step 27
(`hinglish_train.md`) are added to the 4,508 English ones. One prompt was too long, which leaves 6,007.

| | Normal run | With Hinglish |
|---|---|---|
| Training questions | 4,508 | 6,007 |
| Spider dev, right | 789 (76.3%) | 776 (75.0%) |
| Spider dev, wrong rows | 175 | 194 |
| Spider dev, failed | 70 | 64 |
| Training answers right, first → last fifth | 56.1% → 80.9% | 55.1% → 77.7% |
| Training answers that run, first → last fifth | 74.1% → 93.0% | 73.5% → 93.1% |
| Groups with no signal, whole run | 43.7% | 46.9% |
| Seconds per step | 10.1 | 9.2 |

- 1,200 steps cover 2,400 questions, drawn at random. So the model saw about 600 Hinglish and 1,800 English questions, where
  the normal run saw 2,400 English ones.
- Fewer training answers were right at the end. The two runs trained on different questions, so this doesn't show that the
  model learned less.
- Reward-hacking check: no sign of it. In any 50 steps, trivial queries are at most 3.2% of answers and `LIMIT 1` where the
  correct query has none at most 3.4%. `SELECT *` reached 4.6% once (steps 300–349) and stayed at or below 2.9% after that.
- As in the normal run, the `<think>` text in the late answers printed only restates the question.

**Limits:** one run of each, scored on Spider dev only, which is in English. The comparison uses totals, not a
question-by-question test. The saved training answers don't say which questions were Hinglish, so we can't tell how well the
model did on those during training.
