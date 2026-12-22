# Hinglish training questions (step 27)

**1,500 Hinglish training questions are ready** in the private Kaggle dataset `yashviiidalal/spider-train-hinglish`, version 2,
file `train_hinglish.json` (1.82 MB). Step 28 adds them to GRPO training.

## How they were made

- **Source:** our own Spider training questions, not HinglishDB. HinglishDB keeps English table and column names, but its
  questions are on BIRD's training databases, which are part of a ~33 GB download we don't have. Some of its translations in
  the preview also changed the meaning.
- Yashvi ran `hinglish_eval/make_train.py`: it picks 1,500 of the 4,508 questions in `train_filtered.json` (step 18) with a
  fixed seed (27), an LLM translated them into Romanized Hinglish in batches, and the script checked that no line was missing
  and no number changed.
- **Spot check (10%):** Yashvi read 150 random lines against the English and fixed 11 (lines 346, 381, 455, 476, 594, 682,
  986, 1053, 1063, 1440 and 1494).

Each item is the original Spider item with `question` in Hinglish and the English kept in `question_en`; `db_id` and `query`
are unchanged.

## Check (22 December 2026, by Claude for Clark)

| Check | Result |
|---|---|
| Questions | 1,500, on 132 training databases |
| Every item is in `train_filtered.json` with the same database, SQL and English question | yes, all 1,500 |
| Any database from Spider dev or the fresh test set | none |
| Numbers changed between English and Hinglish | none |
| Empty or untranslated questions | none |
| Characters outside plain English letters | 3, all curly quotes copied from Spider's English (lines 493, 1268, 1492) |
| Repeated questions | 1 pair (lines 449 and 993); `train_filtered.json` itself lists it twice, as Spider does |

- In 7 questions a value from the SQL is translated rather than copied: "foggy" becomes "kohra" (the database says `Fog`),
  "cancelled" becomes "cancel", "morning" becomes "subah" (`Morning`). The English questions don't copy those values either,
  so this is fine for training.
- A random sample of 40 translations, read in full, all kept their meaning. They mix in many English words ("records",
  "participate", "distinct"), which is how people type Hinglish.
- Line 1494 stops mid-sentence ("with speed higher"). Spider's English question is cut off the same way.

**Limits:** apart from Yashvi's 150 and the 40 above, no person read the translations. That is what the plan asks for training
data (a 10% spot check), but a few bad translations may remain.
