# The demo's model file (step 34)

Run on Kaggle on 24 December 2026 without a GPU: `notebooks/09_demo_model.ipynb`, notebook `clarkfernandes/09-demo-model` version 1,
code at commit `a82d797`. The whole run took 23 minutes.

The GRPO adapter (`05-grpo` version 4) was merged into the base model and shrunk to 4 bits (GGUF, `Q4_K_M`): 3.09 GB → 0.99 GB.

| Fresh English questions (119) | Right |
|---|---|
| Full-size model on a GPU (step 24) | 67 (56.3%) |
| 4-bit model on a CPU, with the demo's code | 72 (60.5%) |

**This does not show that the small model is better.** They disagree on 13 questions, 9 against 4, which could easily be chance
(exact McNemar test, p = 0.27). What it shows is no sign that shrinking hurt the model. The reported GRPO score stays 56.3%.

**Speed on Kaggle's 4 CPU cores:** half the answers took 5 seconds or less, and the slowest took 32. The first question on a database is
slow because the model has to read its tables. The Hugging Face free CPU may be slower; it has not been tried.
