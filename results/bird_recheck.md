# BIRD dev, scored a second time (step 31)

Run by Yashvi on Kaggle (GPU T4 x2) with `notebooks/07_score_all.ipynb`, `MODE = "recheck-bird"`, code at commit `a1c17fc`. Every
model answered all 1,534 questions again. It printed `BIRD CHECK PASSED`.

| Model | Right on 19 December | Right in this run | Accuracy | Questions that changed |
|---|---|---|---|---|
| 1.5B zero-shot | 387 | 387 | 25.2% | 0 |
| 1.5B SFT | 492 | 492 | 32.1% | 0 |
| 1.5B GRPO | 519 | 519 | 33.8% | 0 |
| 1.5B SFT → GRPO | 514 | 514 | 33.5% | 2 |
| 1.5B GRPO + Hinglish | not scored | 533 | 34.7% | – |

**The reported BIRD scores hold.** For SFT → GRPO, one question went from wrong to right and one the other way.

**GRPO + Hinglish** had not been scored on BIRD before. It is level with GRPO: 53 questions only it gets right against 39 only GRPO gets right,
p = 0.17. It beats the untrained model (p < 0.001).

Per-question outcomes are in `bird_recheck.json`.
