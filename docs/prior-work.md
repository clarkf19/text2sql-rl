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

## Seen but not verified

- [YaarSQL](https://github.com/Rishi1228/YaarSQL): a GitHub repository that came up in search. **Not read** (the page could not be fetched), so its languages and method are unknown.
- [azharumo/indic-text-to-sql](https://huggingface.co/datasets/azharumo/indic-text-to-sql/tree/a64fa5f2537289f2bf9e674215cff7dcdb315118): a Hugging Face dataset. Its language list was not visible.
- [Hindi Language Interface to Database using Semantic Matching](https://www.researchgate.net/publication/247159219_Hindi_Language_Interface_to_Database_using_Semantic_Matching): older work, title only.
- HinglishDB's README cites a paper in *Language Resources and Evaluation* (Singh and Bhagat, 2026). A title search did not turn up the paper itself.

## How this was searched

The searches used a general web search tool with the six queries or close variants of them. The search boxes of arXiv, Semantic Scholar, ACL Anthology and Google Scholar were **not** used directly, so some papers may be missing.

IndicDBBench's method was read in full from the first version; only parts of the revised version were checked.

## Verdict

**Hinglish datasets exist but nobody used RL** (as far as this search found).

- Datasets to use or compare against: HinglishDB, Makadi, and the Hinglish part of IndicDBBench.
- RL has been used for multilingual text-to-SQL, but the paper found does not include Hindi or Hinglish. We should not claim to be first at multilingual RL for text-to-SQL.
- Before treating this as final: open YaarSQL, and run the six queries on Google Scholar and Semantic Scholar.
