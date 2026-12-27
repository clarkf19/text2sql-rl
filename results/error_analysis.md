# Error analysis (step 32)

**Claude gave these labels, and a person checked only four of them.** A second Claude agent then labelled every failure without seeing the first
labels, and ran both queries for the fresh ones. The two agreed on 87 of the 100 GRPO failures (Cohen's kappa 0.84) and on 134 of all 153.
The first Claude went through the 19 differences and changed 12 labels. Clark then decided four cases that depend on how
the English is read: Spider 580 is a model mistake, and 772, 908 and 961 are defensible. Two models of the same kind can share the same mistakes, so this
does not replace a full check by a person.

100 failures of GRPO from the base model, using the predictions of step 24: all 52 on the fresh set, and 48 of its 243 on Spider dev,
picked with `random.Random(32).sample`. SFT's 53 failures on the fresh set are labelled too, so the two models can be
compared on the same questions. Each failure gets one label, for its main problem.

| Error | GRPO, fresh (52) | GRPO, Spider (48) | SFT, fresh (53) |
|---|---|---|---|
| Needed table not joined, or joined wrongly | 22 | 14 | 21 |
| Wrong or made-up column or table | 5 | 15 | 5 |
| Aggregation or GROUP BY | 8 | 4 | 9 |
| Condition missing, extra or wrong | 8 | 1 | 9 |
| Nested query, set logic or negation | 3 | 6 | 1 |
| Wrong value, such as a guessed id | 1 | 1 | 3 |
| Right idea, wrong output columns or no rounding | 2 | 1 | 1 |
| Syntax, or a function SQLite does not have | 2 | 0 | 2 |
| Defensible answer marked wrong | 1 | 6 | 2 |

## What it shows

- **Finding the right table is still the main problem.** Joins and wrong columns make up 56 of GRPO's 100 failures. A typical one
  is `WHERE player_name = 'CH Gayle'` on `batting`, which only has `player_id` (fresh 25).
- **GRPO and SFT fail in much the same way on the fresh set.** Joins are 22 against 21. The other differences are a few questions
  each, too few to say that one model is better at something.
- **Some failures are not the model's fault.** In 7 of the 100, the answer is defensible: the question is ambiguous (Spider 16,
  772, 908), Spider's own query looks wrong (961 takes the oldest dog as the youngest), or the scorer's `DISTINCT` rule rejects a
  right answer (fresh 17; Spider 969, 1021).

## The DISTINCT rule

Spider's official script removes `DISTINCT` from both queries before it runs them, and our scorer follows it. A right answer that
needs `DISTINCT` is then marked wrong if the correct query does the same job another way, as in fresh 17:
`SELECT COUNT(DISTINCT city) FROM venues`. Scoring the fresh set with `DISTINCT` kept gives:

| Model | Official rule | DISTINCT kept | Now also right |
|---|---|---|---|
| Zero-shot | 34.5% | 35.3% | 44 |
| SFT | 55.5% | 57.1% | 17, 85 |
| GRPO | 56.3% | 57.1% | 17 |
| SFT → GRPO | 55.5% | 57.1% | 17, 85 |

The conclusions stay the same: the trained models clearly beat zero-shot and are level with each other. `results/table.md` keeps the
official rule. The fresh questions are frozen and were not changed.

## Limits

- One label per failure hides second problems, and some choices between "join" and "column" are close.
- The Spider labels come from reading the queries, without running them. The fresh ones were run.

## Checking the labels

`python -m src.error_analysis --review` writes every question with both queries to `data/error_labels_review.md`. Change a wrong label in
`results/error_labels.json`, then run it again for new counts.
