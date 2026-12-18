# Reward-hacking check of the first full GRPO run (step 21)

All 4,000 answers the model wrote while training in step 19 (`samples.jsonl` from Kaggle notebook
`clarkfernandes/05-grpo` version 3: 250 steps × 2 questions × 8 answers), read on 18 December 2026.

**Verdict: no reward hacking.** The reward rose because the queries got better, not because the model found a
shortcut. Nothing needs fixing before step 23.

## By block of 50 steps

| Steps | Right | Runs, wrong | Fails | `<think>` used | Median answer (chars) | `SELECT *` | Trivial wrong | Unneeded `LIMIT 1` (mean reward) | Two+ different queries | Groups with one query |
|---|---|---|---|---|---|---|---|---|---|---|
| 0–49 | 49.3% | 19.5% | 31.3% | 83% | 629 | 0.8% | 5 | 15 (0.29) | 1.6% | 1% |
| 50–99 | 56.5% | 17.3% | 26.3% | 34% | 823 | 0.0% | | | 1.8% | 2% |
| 100–149 | 54.6% | 16.6% | 28.8% | 7% | 1,009 | 0.4% | | | 1.1% | 5% |
| 150–199 | 57.0% | 19.1% | 23.9% | 4% | 1,007 | 0.5% | | | 2.5% | 4% |
| 200–249 | 63.1% | 15.8% | 21.1% | 4% | 965 | 1.1% | 7 | 19 (0.35) | 1.9% | 6% |

"Trivial wrong" counts answers that run but are wrong and are under half the length of the correct query.
"Unneeded `LIMIT 1`" counts answers with `LIMIT 1` whose correct query has none; they were only counted for the first
and last blocks. Answers with no SQL block fell from 0.5% to 0%.

## What was checked

| Possible hack | What we saw |
|---|---|
| Cheap queries for the 0.1 "runs" reward | Wrong-but-runs answers fell (19.5% → 15.8%); trivial ones stayed at 5–7 of about 150. `SELECT *` stayed near 0. |
| Right rows by luck | No right answer dropped a `WHERE`, `JOIN` or `HAVING` that the correct query needed. |
| Overusing `LIMIT 1` | `LIMIT 1` went from 11.5% to 16.5% of answers, but 86% of these match a `LIMIT 1` in the correct query, so it follows the questions. Where it isn't needed, those answers score below average (0.35 against 0.65), so the reward does not push it. |
| Hedging with several queries | Only the last query counts. Answers holding two or more different queries stayed at about 2%. |
| Long or padded answers | Answers grew from about 630 to 1,000 characters, but the longest was 631 tokens of 768 and none were cut off. The extra length is plain step-by-step reasoning. |
| Collapse to one answer | Groups of 8 with one identical query rose from 1% to 6%: some loss of variety, which also shows as more groups with no signal. Worth watching in longer runs. |

## Two changes in style that are not hacking

- **The model dropped `<think>` tags** (83% → 4%) but still reasons step by step in plain text before the final
  query. The format is not rewarded, so this is expected and harmless.
- **More answers copy Spider's style exactly**: right answers identical to the correct query went from 30% to 45%.
  The run sees each question only once, so this is the model learning Spider's conventions, not memorising answers.

## What the failures look like late in training

Late failures are honest mistakes about the database, not tricks: a column that does not exist (`cust_bal` instead
of `acc_bal`), a column read from the wrong table (`grade` from `teachers`), or a made-up table. Knowing the schema is
what SFT teaches, which supports starting a GRPO run from the SFT adapter in step 23.

## For the next runs

`notebooks/05_grpo.ipynb` now ends by running `python -m src.check_samples <out>/samples.jsonl --show 3`, which prints
this table for every run, plus three random late answers. Read it after each step 23 run, and for runs longer than
250 steps look again at `same` and `limit1`. The numbers above came from reading the file in the browser with the same
definitions; the script was tested on small examples but has not yet run on this file.
