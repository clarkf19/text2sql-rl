# text2sql-rl: Project Plan

**Goal:** train a small open LLM (~1.5B parameters) to turn questions, in English and Hinglish, into correct SQL. We use reinforcement learning (GRPO) with rewards computed by actually running the queries, and we measure honestly whether RL beats plain fine-tuning, especially on databases the model has never seen.

**Team:** Partner A: Yashvi (environment & evaluation) · Partner B: Clark Fernandes (training)
**Start date:** 7 December 2026 · **Length:** 6 weeks (+2 optional weeks for a paper)

**Where to start:** follow "Exact order of steps" in §10, step by step.

---

## 1. The idea

We give the model a question and the database schema. For each question it writes 8 candidate SQL queries, and we run each one on the real SQLite database:

- result rows match the correct query's rows → reward **1.0**
- query runs but returns the wrong rows → reward **0.1**
- no SQL, error or timeout → reward **0**

GRPO (Group Relative Policy Optimization, the RL method behind DeepSeek-R1) compares each candidate with the average of its group and moves the model toward the above-average ones. We only need correct answers, not written-out reasoning.

## 2. Research questions

| # | Question | How we answer it |
|---|---|---|
| RQ1 | Does GRPO improve a 1.5B model over its base version and over SFT on the same data? | Execution accuracy on Spider dev and BIRD dev |
| RQ2 | Does RL handle databases the model has never seen better than SFT? | Our own fresh test set (English), which no model has seen |
| RQ3 | Does the recipe work for Hinglish questions? Does English-only training carry over, or do we need Hinglish training data? | Hinglish versions of the fresh test set and of a Spider dev subset |

RQ3 is the new part. The basic recipe (RQ1) is already published for larger models (see §4).

## 3. What "done" looks like

| Level | Outcome |
|---|---|
| **Minimum (by Week 4)** | GRPO pipeline works; the 1.5B model beats its base version on Spider dev; every number is reproducible from the repo |
| **Target (Week 6)** | RQ1–RQ3 answered; model and Hinglish test set on Hugging Face; live demo; blog-style write-up |
| **Stretch (Weeks 7–8)** | arXiv preprint; the 1.5B model matches a 7B model; a second training seed for the main results |

We set numeric targets after the Week 1 baselines, once we know where the base model starts.

## 4. Prior work (read in Week 1)

GRPO with execution rewards for text-to-SQL was published several times in 2025, mostly on 7B+ models. Our angles: a small model, fresh databases, and Hinglish.

| Paper | Why read it |
|---|---|
| [DeepSeekMath](https://arxiv.org/abs/2402.03300) | Introduces GRPO (read the RL section) |
| [DeepSeek-R1](https://arxiv.org/abs/2501.12948) | GRPO at scale |
| [Arctic-Text2SQL-R1](https://arxiv.org/abs/2505.20315) | Shows a simple execution reward is enough; our reward follows it |
| [Reasoning-SQL](https://arxiv.org/abs/2503.23157) | The alternative: partial rewards |
| [SQL-R1](https://arxiv.org/abs/2504.08600) | Another GRPO text-to-SQL recipe |
| [Think2SQL](https://arxiv.org/abs/2504.15077) | RL and reasoning for smaller models |
| [OmniSQL](https://arxiv.org/abs/2503.02240) | Strong fine-tuning baseline from synthetic data |
| [SFT Memorizes, RL Generalizes](https://arxiv.org/abs/2501.17161) | Why we expect RQ2 to favour RL |
| [DAPO](https://arxiv.org/abs/2503.14476) | Dropping all-right / all-wrong groups |
| [Tulu 3](https://arxiv.org/abs/2411.15124) | "RL with verifiable rewards" |
| [Spider](https://arxiv.org/abs/1809.08887), [BIRD](https://arxiv.org/abs/2305.03111) | The benchmarks |
| [Test-suite evaluation](https://arxiv.org/abs/2010.02840) | The right way to score Spider |

**Week 0 check (done 8 Dec 2026, see [`docs/prior-work.md`](docs/prior-work.md)):** Hinglish text-to-SQL datasets exist, but nobody has trained with RL on Hinglish, so **RQ3 stays as planned.** What it changed:
- **[HinglishDB](https://huggingface.co/datasets/Alex-24816/HinglishDB)** (2026, MIT) is our closest prior work: QLoRA fine-tuning of Qwen2.5-Coder-3B on Hinglish questions from BIRD, with no execution accuracy reported. We compare against it on its test split.
- **[IndicDBBench](https://arxiv.org/abs/2604.13686)** (2026) has a Hinglish split we can use as an extra test set (prompting-only paper).
- **Makadi** (2022) is *not* a ready-made Hinglish Spider for us: it translates table and column names too, so its SQL doesn't run on the original Spider databases.
- **[Contrastive Rewards … with GRPO](https://arxiv.org/abs/2510.13827)** (2025) already did GRPO for multilingual text-to-SQL (no Hindi). So our claim is narrow: first RL training for *Hinglish* text-to-SQL, measured by execution accuracy.

## 5. Data

| Dataset | Use | Notes |
|---|---|---|
| [Spider 1.0](https://yale-lily.github.io/spider) | Training (~7,000 questions) + eval (dev, 1,034) | SQLite; dev databases never appear in train |
| [BIRD](https://bird-bench.github.io/) dev | Harder eval (1,534 questions) | Full BIRD is ~33 GB: use dev (or the 500-question mini-dev) only |
| Fresh test set (ours) | RQ2 + RQ3, our honest number | 100–150 questions on 2–3 databases no model has seen |
| Hinglish versions (ours) | RQ3 | Fresh test set, ~500-question Spider dev subset, and a 1–2k Hinglish training subset if needed |
| [HinglishDB](https://huggingface.co/datasets/Alex-24816/HinglishDB) test split | RQ3 + comparison with prior work | 6,141 BIRD questions machine-translated to Hinglish (all splits), MIT license. Its train split is a candidate source of Hinglish training data. Check which BIRD databases it needs first: BIRD's train databases are part of the ~33 GB |
| [IndicDBBench](https://arxiv.org/abs/2604.13686) Hinglish split | Extra RQ3 test set | Real Indian open-data schemas |

**Fresh databases (pick 2–3, ~50 questions each):**
- IPL cricket stats built from Cricsheet's open ball-by-ball data (check its licence before publishing). Hinglish questions are natural here.
- IRCTC-style train bookings with synthetic data we generate.
- The hotel-reservation database from an earlier project, exported to SQLite.

**Rules for the fresh test set:**
- One partner writes the question and correct SQL; the other checks that it runs and returns what the question asks. Fix or drop disagreements.
- Mix: ~40% easy (one table), ~40% medium (joins, aggregates), ~20% hard (nested, multi-step).
- No question whose correct answer is empty.
- Freeze it before any training run, and never tune on it.

**Hinglish rules:**
- Main script: Romanized Hinglish ("Mumbai Indians ne 2023 mein kitne match jeete?"). Devanagari is optional.
- Keep database values exactly as stored (team names, cities) so the SQL can match them.
- An LLM drafts each translation and a human fixes it. Count how many needed fixing. For the training subset, spot-check 10%.

## 6. Method

**Models:** Qwen2.5-Coder-1.5B-Instruct (main), Qwen2.5-Coder-0.5B-Instruct (debugging), Qwen2.5-Coder-7B-Instruct (zero-shot reference only, in 4-bit or split across both T4s). In Week 1, check whether a newer small coder model is better zero-shot, and switch before training if so.

**Prompt:** schema as `CREATE TABLE` statements (+3 example rows per table if it fits), the question, then an instruction to think briefly inside `<think>…</think>` and answer in a ```sql block. Keep prompts under ~1,500 tokens; if a schema is too big, keep only the relevant tables and say so in the write-up.

**Reward (start simple):**

| Outcome | Reward |
|---|---|
| Result rows match the correct query's rows (order ignored unless it has `ORDER BY`) | 1.0 |
| Runs, wrong rows | 0.1 |
| No SQL / syntax error / timeout (>5 s) / not a `SELECT` | 0.0 |

**Training-set filters:**
- Drop questions whose correct answer is empty: a wrong query that returns nothing would "match".
- Sample 8 answers per question from the base model once. Drop questions it always gets right or always gets wrong, because GRPO learns nothing from them.

**Runs to compare:**
1. Base model zero-shot (0.5B, 1.5B, 7B)
2. SFT: LoRA fine-tune of 1.5B on Spider train
3. GRPO from the base model (main result)
4. SFT, then GRPO
5. GRPO with 1–2k Hinglish training questions added (RQ3)
6. Comparison with prior work: our best model vs HinglishDB's QLoRA 3B approach on HinglishDB's test split, by execution accuracy

**Starting hyperparameters** (Unsloth's GRPO notebook defaults; tune from there): LoRA rank 32–64, learning rate ≈ 5e-6, 8 samples per question, completions capped at 512 tokens, temperature ≈ 1.0, 250–500 steps. Log every run to Weights & Biases.

**Ablations (if GPU time allows, in this order):** no 0.1 "runs" bonus, then 4 vs 8 samples per question, then with vs without `<think>`.

### Interfaces between A and B

Agree on these in Week 1 so both partners can build in parallel:

```python
# src/sql_runner.py (Partner A)
def run_sql(db_path: str, sql: str, timeout_s: float = 5.0) -> tuple[list[tuple] | None, str | None]:
    """Read-only, SELECT-only. Returns (rows, None) or (None, error_message)."""

# src/rewards.py (Partner A), used by the GRPO trainer (Partner B)
def extract_sql(completion: str) -> str | None: ...
def execution_reward(completion: str, gold_sql: str, db_path: str) -> float:  # 1.0 / 0.1 / 0.0

# src/evaluate.py (Partner A)
def execution_accuracy(predictions: list[str], examples: list[dict]) -> float: ...
```

The timeout needs a subprocess or sqlite3's progress handler, because sqlite3 has no built-in query timeout.

## 7. Evaluation

- **Metric:** execution accuracy, the share of questions whose predicted query returns the correct rows. Use the official test-suite script for Spider and BIRD's official script for BIRD.
- **Decoding:** greedy (temperature 0) for every eval, so the numbers are deterministic.
- **Results table:** every run × {Spider dev, BIRD dev, fresh EN, fresh Hinglish, Spider subset Hinglish}.
- **Contamination:** Spider (2018) and BIRD (2023) are probably in the models' pretraining data, so the fresh set is the headline number for RQ2 and RQ3.
- **Error analysis:** label 100 failures of the best model (wrong table/column, join, aggregation/GROUP BY, nested query, wrong value, syntax) and compare SFT vs GRPO.
- **Rule:** the partner who did not produce a number re-runs it before it goes in the write-up.

## 8. Compute

| Item | Budget |
|---|---|
| Kaggle free GPU | 30 h/week per account × 2 = 60 h/week |
| Total needed | ~80–120 GPU-hours (about 2 weeks of combined quota) |
| One full 1.5B GRPO run | ~half a day on a T4 |
| Debug run on 0.5B | ~30 min |

**Kaggle setup:**
- Verify your phone number on Kaggle; it unlocks GPUs and internet access.
- Choose **GPU T4 x2**, not P100. vLLM and Unsloth need compute capability 7.0+, and the P100 is 6.0.
- For long runs use **Save Version → Save & Run All (Commit)**, so they run with the browser closed.
- Sessions stop at 12 h. Save a checkpoint to `/kaggle/working` every ~50 steps and make runs resumable.
- T4s have no bf16, so use fp16 (Unsloth handles this).
- Run two experiments at once, one per account.
- **Fallback:** rent one GPU for a weekend (~$20–50) if Kaggle becomes the bottleneck.
- **Local machines:** on Windows, run Python inside WSL.

## 9. Who does what

| Partner A (Yashvi): environment & evaluation | Partner B (Clark): training |
|---|---|
| Download data; schema → prompt formatting | SFT baseline (LoRA) |
| Safe SQL runner (read-only, 5 s timeout, `SELECT` only) | GRPO notebooks (Unsloth/TRL + vLLM) |
| Reward functions + unit tests | Checkpoint/resume, W&B logging |
| Evaluation harness (official scripts) | Ablations |
| Zero-shot baselines (0.5B / 1.5B / 7B) | Hinglish-augmented training run (RQ3) |
| Leads the fresh test set and Hinglish translations | Hugging Face model card + Gradio demo |
| Error analysis | |

**Shared:** reading, writing and cross-checking test questions, the write-up.

## 10. Timeline

| Week | Partner A (Yashvi) | Partner B (Clark) | Check at end of week |
|---|---|---|---|
| 0 (2–3 days) | Prior-work search for Hinglish text-to-SQL | Kaggle phone verification; HF + W&B accounts; run Unsloth's GRPO example notebook unchanged | Both accounts can run a GPU notebook |
| 1 | Download Spider + BIRD dev; prompt formatter; zero-shot baselines | Read the RL papers; repo setup (`.gitignore` for `data/` and `checkpoints/`, `requirements.txt`); training notebook skeleton | Baseline table for 0.5B / 1.5B / 7B; interfaces agreed |
| 2 | SQL runner, rewards, eval harness with tests; start the fresh databases | SFT baseline; first GRPO run on 0.5B | SFT number on Spider dev; GRPO loop runs end to end |
| 3 | Training-set filters; fresh test set ~50% written | First full GRPO run on 1.5B; watch for reward hacking | Reward rises and outputs still look sane |
| 4 | Fresh test set (EN) finished and frozen | Main GRPO run; SFT → GRPO | ✅ **Checkpoint: GRPO beats the base model on Spider dev** |
| 5 | Hinglish translations (fresh set + Spider subset) | Hinglish-augmented run; ablations | RQ3 numbers |
| 6 | Final evals on every set; error analysis | Hugging Face release; demo | Results table, demo link, write-up draft |
| 7–8 (optional) | Paper: data and evaluation sections | Paper: method and results; second seed | arXiv submission |

### Exact order of steps

Do these in order and tick each box when it is done. **A** = Yashvi, **B** = Clark. Steps marked ⟂ run at the same time as the step before them. Don't start a step until the steps it depends on are done.

**Week 0: get set up**

- [x] **1.** **Both:** fill in names and start date at the top of this plan; Partner B accepts the GitHub invite.
- [x] **2.** **Both:** create Kaggle accounts and verify phone numbers; create Hugging Face accounts; create one shared W&B project.
- [x] **3.** **A:** prior-work search for Hinglish text-to-SQL (§4). Write findings in `docs/prior-work.md`.
- [x] **4.** ⟂ **B:** run Unsloth's GRPO example notebook on Kaggle (GPU T4 x2) without changes. Done when it trains for a few steps without errors.
- [x] **5.** **Both:** 30-minute kickoff: settle the open decisions (§16), agree on the interfaces (§6), and confirm or sharpen RQ3 based on step 3.

**Week 1: baselines**

- [x] **6.** **B:** set up the repo: folders from §14, `.gitignore` (`data/`, `checkpoints/`), and `requirements.txt` with the exact library versions from the notebook that worked in step 4.
- [x] **7.** **A:** download Spider and BIRD dev into `data/`.
- [x] **8.** **A:** write `src/prompts.py` (schema + question → prompt).
- [x] **9.** **A:** zero-shot baselines with vLLM for 0.5B, 1.5B and 7B on Spider dev, scored with the official test-suite script. Save to `results/baselines.json`.
- [x] **10.** ⟂ **B:** read the RL section of DeepSeekMath, then Arctic-Text2SQL-R1 and DAPO; build the GRPO notebook skeleton on 0.5B with a placeholder reward.
- [x] **11.** **Both:** pick the base model from the baseline table.

**Week 2: scoring and first training**

- [x] **12.** **A:** `src/sql_runner.py` + tests (timeout, read-only, `SELECT` only).
- [x] **13.** **A:** `src/rewards.py` + tests (matching rows, row order, wrong rows → 0.1, errors → 0, no SQL → 0).
- [x] **14.** **A:** `src/evaluate.py`. Done when it gives the same numbers as the official script on the step 9 outputs.
- [x] **15.** ⟂ **B:** SFT baseline: LoRA fine-tune of the 1.5B model on Spider train, scored with `evaluate.py` once step 14 is done.
- [x] **16.** **B:** plug `rewards.py` into the GRPO notebook; do a ~30-minute 0.5B run end to end and check the reward appears in W&B.
- [x] **17.** ⟂ **Both:** build the 2–3 fresh SQLite databases in `fresh_eval/`.

**Week 3: full training run**

- [x] **18.** **A:** training-set filters: drop questions with empty answers; sample 8 answers per question from the base 1.5B; drop always-right and always-wrong questions. Save the filtered training file.
- [x] **19.** **B:** first full 1.5B GRPO run on the filtered file. Test that stopping and resuming from a checkpoint works.
- [x] **20.** ⟂ **Both:** write fresh test questions (A writes for one database, B for another), then check each other's.
- [x] **21.** **B:** every ~50 steps, read a few model outputs to catch reward hacking; fix and restart if needed.

**Week 4: main results (checkpoint)**

- [x] **22.** **Both:** finish and cross-check the fresh test set, then freeze it with the git tag `fresh-eval-v1`.
- [x] **23.** **B:** main GRPO run and the SFT → GRPO run at the same time, one per Kaggle account.
- [x] **24.** **A:** score every run on Spider dev, BIRD dev and fresh EN; fill in `results/table.md`.
- [x] **25.** **Both:** ✅ checkpoint: does GRPO beat the base model on Spider dev? If not, debug before moving on. **Yes:** 76.5% against 53.1% (p < 0.001).

**Week 5: Hinglish**

- [x] **26.** **A:** Hinglish versions of the fresh test set (every item fixed by a human) and of a 500-question Spider dev subset; freeze with the tag `hinglish-eval-v1`.
- [x] **27.** **A:** 1–2k Hinglish training questions; spot-check 10%. First check whether HinglishDB's train split can supply them (check that it keeps BIRD's English schemas); translate Spider questions ourselves only if it can't.
- [ ] **27b.** **A:** download HinglishDB's test split and IndicDBBench's Hinglish split as extra test sets (§5).
- [x] **28.** **B:** Hinglish-augmented GRPO run.
- [x] **29.** **B:** ablations, in the order listed in §6.
- [x] **30.** **A:** score every run on the Hinglish sets.

**Week 6: wrap up**

- [x] **31.** **A:** final scoring of every run on every set; **B** re-runs the headline numbers to confirm them. **Spider dev and our own set confirmed** within 1 point. **BIRD was not re-run:** three tries on 27 Dec 2026 never left Kaggle's queue, so its scores come from one run.
- [x] **32.** **A:** error analysis on 100 failures.
- [x] **33.** ⟂ **B:** publish the model and test set on Hugging Face with cards.
- [x] **34.** **B:** Gradio demo on HF Spaces. **Changed (27 Dec 2026):** a recorded video, [`demo/demo.mp4`](demo/demo.mp4), because hosting a Gradio Space needs a paid plan. `demo/app.py` runs it locally.
- [x] **35.** **Both:** write-up; results in the README; fill in the resume line.

**Weeks 7–8 (optional):** second training seed, then write and submit the arXiv preprint.

## 11. Time budget

| Work | Hours (both partners combined) |
|---|---|
| Setup, reading, baselines | 15–25 |
| SQL runner, rewards, tests | 15–20 |
| Training (SFT, GRPO, debugging, ablations) | 35–55 |
| Fresh test set + Hinglish versions | 20–40 |
| Error analysis, demo, write-up | 25–40 |
| **Total** | **110–180 (≈55–90 each, ~10–15 h/week each)** |
| Paper (optional) | +30–40 |

## 12. Risks

Chances are judgement calls, not measurements.

| Risk | Chance | Impact | Mitigation |
|---|---|---|---|
| Runs past 6 weeks (exams, other commitments) | 60% | Medium | The Week 4 checkpoint guarantees something to show |
| Fresh test set / Hinglish versions take longer | 50% | Medium | Start in Week 2; LLM drafts, humans check; 100 clean questions beat 300 sloppy ones |
| Kaggle setup trouble / slow training | 45% | Medium | Start from Unsloth's notebook; pin versions; checkpoints; rent a GPU if stuck |
| RL beats SFT by too little to headline | 30% | High | An honest small gain is still a result; difficulty filter; try SFT → GRPO |
| Training unstable / reward hacking | 30% | Medium | Watch reward and completion length in W&B; keep the filters; lower the learning rate |
| Hinglish angle already published | ~35% (unchecked) | Low for resume, high for a paper | Week 0 search; sharpen RQ3 if needed |
| Scoring bug found late | 25% | High | Official scripts; unit tests; the other partner re-runs every number |

**Overall odds:** finished model + real number + repo + demo ≈ 80% · headline-worthy gain ≈ 55% · done in 6 weeks ≈ 40% (in 10 weeks ≈ 75%) · arXiv preprint if we aim for one ≈ 45% · accepted workshop paper ≈ 20–25%.

## 13. How we work

- Tasks are GitHub Issues with one owner each. Hold a 30-minute sync on the same day every week and update this plan there.
- Work on branches and merge through pull requests the other partner reviews.
- Every result must be reproducible from a commit hash plus a config file. Name W&B runs `<model>-<method>-<date>-<initials>`.
- Never commit datasets, big databases or checkpoints. They live in `data/` and `checkpoints/` (git-ignored) or on Hugging Face. Our small fresh-test databases can be committed.

## 14. Planned repo layout

```
text2sql-rl/
├── PROJECT_PLAN.md
├── README.md
├── requirements.txt
├── src/
│   ├── prompts.py       # schema + question → prompt
│   ├── sql_runner.py    # safe execution with timeouts
│   ├── rewards.py       # GRPO reward functions
│   └── evaluate.py      # execution accuracy per test set
├── notebooks/           # Kaggle: baselines, sft, grpo, eval
├── tests/               # unit tests for runner and rewards
├── fresh_eval/          # our databases + questions (EN + Hinglish)
├── results/             # metrics JSON and plots (small files only)
└── data/, checkpoints/  # git-ignored
```

## 15. Deliverables

- [ ] Clean, reproducible repo
- [x] Model on Hugging Face with a model card
- [x] Fresh test set (EN + Hinglish) on Hugging Face with a dataset card
- [x] Live demo: Gradio on HF Spaces (4-bit model on CPU), or a recorded video if that's too slow (we made the video)
- [x] Write-up: blog post or arXiv preprint
- [x] Resume line, filled in after results:

> Trained a 1.5B LLM to write SQL using GRPO with execution-based rewards; raised execution accuracy from 53.1% to 76.5% on Spider dev and from 25.2% to 33.8% on BIRD dev, on par with supervised fine-tuning; 1,500 Hinglish training questions raised accuracy on Hinglish questions from 52.0% to 57.4%; released the model and a new Hinglish text-to-SQL test set.

## 16. Decisions (kickoff, 8 Dec 2026)

- [x] Hinglish script: **Romanized only.** It's how people type, and it halves the test-set work.
- [x] Base model: **Qwen2.5-Coder-1.5B-Instruct**, final (step 11, 15 Dec 2026). Zero-shot on Spider dev: 0.5B 34.5%, 1.5B 52.8%, 7B-AWQ 80.8%. 0.5B stays for debugging, 7B as a reference only.
- [x] Paid API model as a reference: **not for now**; maybe one cheap run at the end.
- [x] Aim for an arXiv preprint? **No** (27 Dec 2026). We finish with the write-up.
- [x] Interfaces in §6 accepted as written (`run_sql`, `extract_sql`, `execution_reward`, `execution_accuracy`).
- [x] RQ3 (Hinglish) stays: the prior-work check found no RL work on Hinglish text-to-SQL.
- [x] Weekly sync: **Sunday evening, 30 minutes.**
- [x] Pull requests: each partner reviews the other's; nobody merges their own without the other looking.
