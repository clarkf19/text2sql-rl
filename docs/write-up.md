# Teaching a small model to write SQL by running its queries

We trained Qwen2.5-Coder-1.5B-Instruct to turn questions into SQL with reinforcement learning (GRPO). The reward comes from running each
query on the real database. We compared it with ordinary fine-tuning (SFT) on Spider, on BIRD, and on 119 questions of our own about
two databases made for this project.

**What we found**

- **RL works on a 1.5B model.** GRPO raises accuracy from 53.1% to 76.5% on Spider dev and from 34.5% to 56.3% on our own databases.
- **It does not beat fine-tuning.** No gap between GRPO and SFT is statistically significant on any of the three English test sets.
- **RL after fine-tuning adds nothing we can measure.** The fine-tuned model already got most training questions right, so 84% of
  its groups of answers gave GRPO nothing to learn from.
- **Hinglish costs a lot of accuracy, and a few Hinglish training questions win some of it back.** GRPO drops from 75.0% to 52.0% when the
  same 500 Spider questions are asked in Hinglish. With 1,500 Hinglish questions in the training data it gets 57.4%, with no measurable loss in English.

## Method

- **Prompt:** the database's `CREATE TABLE` statements, a few example rows and the question. The model is asked to think briefly in
  `<think>` tags, then write one SQLite query.
- **Reward:** 1.0 if the query returns the same rows as the correct query, 0.1 if it runs but returns other rows, and 0 if it fails, takes
  too long or is missing. Queries run read-only, and only `SELECT` is allowed.
- **GRPO:** the model writes 8 answers per question and moves towards the ones that beat their group's average. 1,200 steps of 2 questions
  each, LoRA rank 32, learning rate 5e-6, about 3.6 hours on Kaggle's free T4 GPUs.
- **Training questions for GRPO:** 4,508 from Spider's training set. We left out questions the base model always or never got right,
  and those whose correct answer is empty, which a wrong query could match by luck.
- **SFT:** LoRA rank 32 on 6,530 Spider training questions with their correct queries, learning rate 2e-4, stopped where validation loss was lowest.

The two methods did not see the same amount of data, so this compares two full recipes, not one isolated change.

## Results in English

Share of questions whose query returns the right rows:

| Model | Spider dev (1,034) | BIRD dev (1,534) | Our databases (119) |
|---|---|---|---|
| Before training | 53.1% | 25.2% | 34.5% |
| SFT | 78.3% | 32.1% | 55.5% |
| GRPO | 76.5% | 33.8% | 56.3% |
| SFT → GRPO | 78.7% | 33.5% | 55.5% |

- **GRPO against the untrained model:** better on all three sets (p < 0.001 on each).
- **GRPO against SFT:** p = 0.15 on Spider, 0.15 on BIRD and 1.00 on our databases. We expected RL to cope better with unseen databases, and
  did not find that. With 119 questions we could only have seen a large difference.
- On the 500 Spider questions we also translated, SFT is ahead of GRPO by 4.4 points in English (p = 0.01). On all 1,034 the gap is 1.8, and we
  go by the full set.
- For scale, the 7B version of the same model gets 80.8% on Spider dev without training.

Our databases cover IPL cricket (62 questions) and invented train bookings (57). They were built for this project, so the exact
questions cannot be in the model's training data, while Spider and BIRD may be. The set was frozen before any model
was scored on it.

## What mattered in training

One change at a time, scored on Spider dev against the normal run's 76.3%:

| Change | Spider dev |
|---|---|
| No 0.1 reward for queries that only run | 75.7% |
| 4 answers per question instead of 8 | 74.6% |
| No `<think>` | 74.4% |
| 1,500 Hinglish questions added | 75.0% |

All are slightly lower, but none is clearly more than chance with one run each.

**The model does not really reason.** Late in training, the text in its `<think>` tags only restates the question or the query.

**No reward hacking found.** We counted trivial queries, `SELECT *` and unneeded `LIMIT 1` through training. All stayed rare.

## Results in Hinglish

The same questions, asked in English and in Romanized Hinglish ("10 se zyada weight wale kitne pets hain?"). The databases and the correct SQL
are unchanged.

| Model | Spider (500), English | Spider (500), Hinglish | Our databases (119), English | Our databases (119), Hinglish |
|---|---|---|---|---|
| Before training | 53.0% | 35.2% | 34.5% | 23.5% |
| SFT | 79.4% | 52.2% | 55.5% | 31.9% |
| GRPO | 75.0% | 52.0% | 55.5% | 34.5% |
| SFT → GRPO | 79.8% | 51.4% | 55.5% | 34.5% |
| **GRPO + Hinglish questions** | 74.6% | **57.4%** | 57.1% | **40.3%** |

- **Every model does worse in Hinglish:** by 17 to 28 points on Spider and 11 to 24 on our databases.
- **English training carries over in part.** GRPO trained only on English still beats the untrained model in Hinglish, by 16.8 points on Spider
  (p < 0.001) and 10.9 on ours (p = 0.02). It is level with SFT.
- **Hinglish training questions help.** They add 5.4 points on Spider (p < 0.001) and 5.9 on our databases (p = 0.02) over the same GRPO run
  without them. On ours that is 7 questions gained and none lost. In English the two are level, on BIRD dev too (34.7% and 33.8%, p = 0.17).
- **A large gap remains:** that model still loses about 17 points when the question is in Hinglish.

## Where it still fails

An LLM labelled 100 GRPO failures. A second one labelled them again without seeing the first labels, and they agreed on 87. A person
checked only four of the labels. Of the 100, 56 are about finding the right data: tables not joined
or joined wrongly, or the wrong column. GRPO and SFT fail in much the same way on our databases. In 7 of the 100, the model's answer is
defensible: the question is ambiguous, or the official scoring rule is too strict.

## Limits

- **One training run per setting.** Another seed could move each score by a point or two. The p-values cover the choice of questions, not this.
- **An LLM drafted the Hinglish, in training and in testing.** People read all 619 test questions and changed 9, but only a tenth of the training
  questions. Real users may type differently.
- **Scores move slightly between runs.** GRPO got 67 of our 119 questions right in one scoring run and 66 in the next. We scored Spider dev,
  BIRD dev and our databases twice, and every score came back within 1 point.
- **Our own test set is small.** 119 questions on two databases.
- **An LLM drafted most of our questions:** 103 of the 119, then checked by the two of us. We wrote the other 16.
- **Spider's scoring rule ignores `DISTINCT`.** Keeping it moves scores on our databases by at most 1.7 points and changes no conclusion.

## Earlier work

GRPO with execution rewards for SQL was already published for larger models, for example
[Arctic-Text2SQL-R1](https://arxiv.org/abs/2505.20315), whose simple reward we follow.
[Contrastive Rewards](https://arxiv.org/abs/2510.13827) used GRPO for text-to-SQL in several languages, but not Hindi or Hinglish. As far as our
search found, nobody had trained with RL on Hinglish questions. Details: [`prior-work.md`](prior-work.md).

## Reproducing it

Every number links to a notebook, a commit and a Kaggle version in [`results/`](../results/). Start with
[`results/table.md`](../results/table.md) and [`how-we-work.md`](how-we-work.md). The Kaggle and W&B pages themselves are private; the
notebooks' code is in [`notebooks/`](../notebooks/).
