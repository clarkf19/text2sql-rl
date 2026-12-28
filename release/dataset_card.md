---
license: odc-by
language: [en, hi]
task_categories: [text-generation]
tags: [text-to-sql, hinglish, sqlite]
size_categories: [n<1K]
configs:
  - config_name: english
    data_files: [{split: test, path: english.json}]
  - config_name: hinglish
    data_files: [{split: test, path: hinglish.json}]
---

# Fresh text-to-SQL test set, English and Hinglish

119 questions with correct SQL on two SQLite databases made for this project: `ipl_cricket` (62) and `train_bookings` (57).
43 are easy, 50 medium and 26 hard.

**Only for testing. Please don't train on it.**

[The model](https://huggingface.co/clarkfern/text2sql-grpo-hinglish-1.5b-GGUF) · [Code and results](https://github.com/clarkf19/text2sql-rl) · [Write-up](https://github.com/clarkf19/text2sql-rl/blob/main/docs/write-up.md)

- **English:** an LLM drafted 103 questions and two people checked them; those two people wrote the other 16.
- **Hinglish (Roman script):** an LLM drafted all 119. The same two people read every one and changed 4.
- **`ipl_cricket`** comes from [Cricsheet](https://cricsheet.org) data, under the
  [Open Data Commons Attribution License 1.0](http://opendatacommons.org/licenses/by/1.0/). We added up its ball-by-ball records per
  player and innings. Player names are real.
- **`train_bookings`** is generated. Stations are real; trains, people and fares are invented.

## Files

`english.json` and `hinglish.json` hold the same questions with the same ids. The databases are in `database/<db_id>/<db_id>.sqlite`, laid
out like Spider's.

## Fields

`id`, `db_id`, `question`, `query`, `difficulty`; the Hinglish file also has `question_en` and `draft` (the text before the check).

## Scores

Share of the 119 questions answered correctly, from one scoring run:

| Model | English | Hinglish |
|---|---|---|
| Qwen2.5-Coder-1.5B, before training | 34.5% | 23.5% |
| Fine-tuned (SFT) | 55.5% | 31.9% |
| GRPO | 55.5% | 34.5% |
| GRPO + Hinglish training questions | 57.1% | 40.3% |
