# Prior work: Hinglish / Hindi text-to-SQL

Last checked: 8 December 2026

## Text-to-SQL work covering Hindi or Hinglish

| Title (link) | Year | Languages | RL or fine-tuning/prompting | Dataset released | What they found |
|---|---|---|---|---|---|
| [Makadi: A Large-Scale Human-Labeled Dataset for Hindi Semantic Parsing](https://aclanthology.org/2022.wildre-1.12.pdf) | 2022 | Hindi-English mix in Roman script (called "Hindi" in the title) | Supervised training of RAT-SQL; no RL used | Yes: [Makadi](https://github.com/neg-loss/Makadi), 9,693 questions translated from Spider | Exact match 21.85%, against 59.67% for English |
| [HinglishDB: Generalizing Data Retrieval through a Hinglish-to-SQL Framework](https://github.com/alex-24816/HinglishDB) | 2026 | Hinglish, English, Hindi | QLoRA fine-tuning (Qwen2.5-Coder-3B); no RL reported | Yes: [HinglishDB](https://huggingface.co/datasets/Alex-24816/HinglishDB), 6,141 pairs from BIRD, machine-translated | Training on English + Hindi + Hinglish gave the best BLEU and SQAM; English-only gave the best TSED. No execution accuracy reported |
| [IndicDBBench (first version: IndicDB)](https://arxiv.org/abs/2604.13686) | 2026 | English, Hinglish, Hindi, Marathi, Bengali, Tamil, Telugu | Prompting only (zero-shot, DIN-SQL) | Yes: [IndicDBBench](https://anonymous.4open.science/r/multilingualText2Sql-Indic--DDCC/), about 15.6k tasks | Indic languages trail English by about 9 points; Hinglish has the smallest gap (about 6 to 7 points) |
| [CricBench: A Multilingual Benchmark for Evaluating LLMs in Cricket Analytics](https://arxiv.org/pdf/2512.21877) | 2025 (revised 2026) | English, Hindi, Punjabi, Telugu (code-mixed; Hindi examples in Roman script) | Prompting only | Promised on acceptance: CricBench | No systematic drop for code-mixed questions; all models weak on cricket-specific logic |
| [Hindi Language Interface to Database](https://www.itm-conferences.org/articles/itmconf/pdf/2020/02/itmconf_icacc2020_01007.pdf) | 2020 | Hindi | Rule-based pipeline; no model training reported | None seen | Describes a system that turns spoken Hindi into SQL |

## Related work (no Hindi text-to-SQL)

| Title (link) | Year | Languages | RL or fine-tuning/prompting | Dataset | Why it matters |
|---|---|---|---|---|---|
| [Contrastive Rewards for Multilingual Text-to-SQL with GRPO](https://arxiv.org/abs/2510.13827) | 2025 | English, Vietnamese, Spanish, Japanese, German, Chinese, French | **RL (GRPO)** | Uses MultiSpider | Closest RL method. A contrastive reward raised semantic accuracy from 52.29% to 59.14% |
| [CST5: Data Augmentation for Code-Switched Semantic Parsing](https://aclanthology.org/2023.tllm-1.1/) | 2023 | Hinglish | Fine-tuning | Hinglish-TOP | Hinglish semantic parsing, but not SQL |

Caveats on the GRPO paper: it evaluates on only 50 examples per language, and its "execution accuracy" is defined as queries that run without errors, not queries that return the right answer.

## Follow-up checks (8 December 2026)

- **[YaarSQL](https://github.com/Rishi1228/YaarSQL): read, not a threat.** It is a college NLP coursework project (October 2026) that answers English, Hindi and Hinglish questions on one college database using classical NLP: n-gram models and HMM tagging. No neural training, no RL.
- **arXiv search done** with its own query API: abstracts mentioning text-to-SQL together with Hindi, Hinglish, Indic, code-mixed, code-switched or Marathi (38 results, all checked), plus text-to-SQL together with multilingual/cross-lingual and RL/GRPO (2 results). Two new relevant papers, both prompting-only:
  - [XRICL](https://arxiv.org/abs/2210.13693) (2022): cross-lingual prompting with retrieved English examples. Built XSpider and XKaggle-dbqa, with Hindi among the test languages.
  - [MoL-SQL](https://arxiv.org/abs/2611.22333) (November 2026): a benchmark that switches the language of the question, schema and stored values independently. Stored values in another language cost up to 23 points. The abstract does not name Hindi; prompting only.
- **Semantic Scholar:** its API refused unauthenticated searches (rate limit), so it is still not searched. **Google Scholar:** not searched (it blocks automated search).
- **[azharumo/indic-text-to-sql](https://huggingface.co/datasets/azharumo/indic-text-to-sql):** 213,044 rows in instruction format with a `language` column, but no dataset card. Check its languages and source before using it.

### What the two main datasets actually contain

- **[Makadi](https://github.com/neg-loss/Makadi)** has the same files as Spider (7,000 train, 1,034 dev), but it translates the **table and column names too**, e.g. `SELECT naam, country, aayu FROM singer ORDER BY aayu DESC`. Its SQL runs only on Makadi's own translated databases (stored with Git LFS), not on the original Spider databases. The questions are formal Hindi written in Roman script ("aayu ke avarohee kram mein…"), not casual Hinglish. The repo has **no license**, so we can use it for research but should not redistribute it. **Conclusion:** not a drop-in Hinglish version of Spider for our English-schema setting; at most an extra test set.
- **[HinglishDB](https://huggingface.co/datasets/Alex-24816/HinglishDB)** is MIT-licensed, with train/dev/test splits built from BIRD. It fine-tuned Qwen2.5-Coder-3B with QLoRA and reported BLEU, SQAM and TSED but **no execution accuracy**. This is our closest prior work: we should run our model on its test split and report execution accuracy.
- [Hindi Language Interface to Database using Semantic Matching](https://www.researchgate.net/publication/247159219_Hindi_Language_Interface_to_Database_using_Semantic_Matching): older work, title only.
- HinglishDB's README cites a paper in *Language Resources and Evaluation* (Singh and Bhagat, 2026). A title search did not turn up the paper itself.

## How this was searched

The searches used a general web search tool with the six queries or close variants of them. The search boxes of arXiv, Semantic Scholar, ACL Anthology and Google Scholar were **not** used directly, so some papers may be missing.

IndicDBBench's method was read in full from the first version; only parts of the revised version were checked.

## Verdict

**Hinglish datasets exist but nobody used RL** (as far as this search found).

- Datasets to use or compare against: HinglishDB (closest prior work, compare directly), the Hinglish part of IndicDBBench (extra test set), and Makadi (extra test set only, see above).
- RL has been used for multilingual text-to-SQL, but the paper found does not include Hindi or Hinglish. We should not claim to be first at multilingual RL for text-to-SQL.
- Our claim stays narrow: **first RL (GRPO) training for Hinglish text-to-SQL, measured by execution accuracy.**
- Still open: Semantic Scholar and Google Scholar searches (by hand, before writing the paper).
