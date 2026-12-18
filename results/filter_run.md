# Training-set filter (step 18)

Run by Yashvi on 17 December 2026 with `notebooks/06_filter_train.ipynb` (`MODE = "full"`, code `abb4dc2`), on Kaggle with GPU T4 x2.
It took 74 minutes and printed `STEP 18 CHECK PASSED`.

**Result:** 4,508 of 6,557 questions kept (69%), from 132 databases. The file is `train_filtered.json` in the private
Kaggle dataset `yashviiidalal/spider-train-filtered`.

| Group | Questions |
|---|---|
| Kept (1 to 7 of 8 answers right) | 4,508 |
| Never right (0 of 8) | 1,082 |
| Always right (8 of 8) | 704 |
| Correct query returns no rows | 233 |
| Prompt too long | 27 |
| Correct query fails | 3 |

The base 1.5B model, answering at temperature 0.8, got 47.1% of single answers right, and at least one of 8 right for 82.8% of
the questions it answered. The kept questions are spread evenly: between 623 and 665 each for 1 to 7 right answers.

The 6,557 questions are Spider train without the 8 databases held out for validation, the same split as SFT and GRPO.
