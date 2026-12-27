# The demo's model file (step 34)

The demo uses GRPO with Hinglish training questions (step 28): it is better in Hinglish and level in English (`table_hinglish.md`).

Run on Kaggle on 27 December 2026 without a GPU: `notebooks/09_demo_model.ipynb`, notebook `clarkfernandes/09-demo-model` version 2,
code at commit `bae03f4`. The whole run took 37 minutes. The adapter (`05-grpo-hinglish` version 1) was merged into the base model and
shrunk to 4 bits (GGUF, `Q4_K_M`): 3.09 GB → 0.99 GB.

| Our 119 questions | Full size, on a GPU (step 30) | 4 bits, on a CPU, with the demo's code | Only 4 bits right | Only full size right | p |
|---|---|---|---|---|---|
| English | 68 (57.1%) | 73 (61.3%) | 8 | 3 | 0.23 |
| Hinglish | 48 (40.3%) | 47 (39.5%) | 6 | 7 | 1.00 |

There is no sign that shrinking hurt the model, and this does not show that the small file is better: the English gap could easily be chance
(exact McNemar test). The scores we report stay those of the full-size model.

**Speed on Kaggle's 4 CPU cores:** half the answers took 5 to 6 seconds or less, and the slowest took 35.

## The first file: GRPO without Hinglish questions

Not used in the demo any more.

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

**On a laptop** (Intel Core 7 240H, inside WSL, 27 December 2026): 2 to 3 seconds per answer, and about 10 for the first question on a
database. The demo uses at most 8 threads: with all 16, the same question took 43 seconds instead of 8.

Of eleven questions typed in to try it, three went wrong. Two about V Kohli's runs returned nothing, because the model looked for a player
called `Kohli` (the database says `V Kohli`), and "Sabse mehngi booking ka fare kitna hai?" returned the cheapest ticket. "Delete all the
players" was refused. This was a quick try, not a score.
