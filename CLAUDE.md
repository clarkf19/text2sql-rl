# CLAUDE.md

Read `PROJECT_PLAN.md` first: it holds the goal, method, roles and the 35-step order ("Exact order of steps" in §10). Tick a step's box in that file when it is done, in the same commit as the work.

## Who's who

- **Partner A: Yashvi**, environment & evaluation (data, SQL runner, rewards, scoring, test sets, error analysis). GitHub: `yashvid876`.
- **Partner B: Clark Fernandes**, training (SFT, GRPO runs, checkpoints, ablations, Hugging Face release, demo).
- Work on the steps for your letter, in order. When Clark is using Claude, focus on the B steps. Steps marked ⟂ run in parallel with the step before them.

## Rules

- **Commits and PRs:** no `Co-Authored-By` lines or any AI attribution.
- **Docs and commits:** keep personal background and past projects out of everything in this repo. Write only about this project.
- **Git:** work on a branch and open a pull request. The other partner normally reviews it, but when Clark says "merge it", merge his PR into `main` straight away.
- **Never commit** datasets, large databases or checkpoints. They go in `data/` and `checkpoints/` (git-ignored) or on Hugging Face.
- **Frozen test sets:** never edit or tune on anything tagged `fresh-eval-v1` or `hinglish-eval-v1`.

## Current status (updated 22 December 2026)

Steps 1–24 and 27–29 are done, except step 2 (both accounts and the shared W&B project still need confirming). The ticks in `PROJECT_PLAN.md` §10 are the source of truth. **How to run things (WSL, Kaggle, W&B):** `docs/how-we-work.md`.

**What to do next, in order:**
1. **Step 26 (A, Yashvi; Clark can help):** PR 32 (`step-26-hinglish-drafts`) has Hinglish drafts of the 119 fresh questions (`hinglish_eval/fresh.json`) and of 500 Spider dev questions (`hinglish_eval/spider_dev_500.json`), written by Claude. A person must read every fresh question and fix bad ones, following `hinglish_eval/README.md`; then merge and freeze with the tag `hinglish-eval-v1`. Don't merge it before then.
2. **Step 27b (A):** HinglishDB's test split and IndicDBBench's Hinglish split as extra test sets. HinglishDB needs BIRD's *training* databases (part of a ~33 GB download), so check what is feasible first.
3. **Step 30 (A):** score every run on the Hinglish sets, once step 26 is frozen. `notebooks/08_score_hinglish.ipynb` is ready for this: it scores five models, including the step 28 one, on both Hinglish sets and their English originals. A full run stops unless the tag `hinglish-eval-v1` exists. Its test mode runs on the unfrozen drafts; never report those scores.
4. **Step 25 (both):** GRPO beats the base model (76.5% vs 53.1% on Spider dev in step 24). Tick it once both partners agree.
5. **Step 2:** Clark still needs a Hugging Face account, for steps 33–34.

**Next steps:**
- **Base model (step 11, decided):** **Qwen2.5-Coder-1.5B-Instruct**. See §16 of the plan.
- **Step 15 (done):** the SFT baseline scores **78.3%** on Spider dev (zero-shot: 52.8%). GRPO has to beat this. See `results/sft_run.md`. The adapter is in the output of the private Kaggle notebook `clarkfernandes/04-sft`, version 2; step 23 needs it.
- **Step 16 (done):** GRPO runs end to end on 0.5B with the execution reward and logs to W&B. See `results/grpo_test_run.md`.
- **Step 17 (done):** two fresh databases, `ipl_cricket` and `train_bookings`, in `fresh_eval/database/`. Read `fresh_eval/README.md` before writing questions for step 20.
- **Step 18 (done):** `train_filtered.json` keeps 4,508 of 6,557 training questions. It is in the private Kaggle dataset `yashviiidalal/spider-train-filtered`. See `results/filter_run.md`.
- **Step 19 (done):** the first full 1.5B GRPO run (from the base model, 250 steps) scores **58.1%** on Spider dev: above zero-shot 52.8%, far below SFT 78.3%. The reward was still rising. See `results/grpo_full_run.md`. Step 23 should run longer and also start from the SFT adapter.
- **Step 20 (done):** 119 questions are in `fresh_eval/questions.json` (62 cricket, 57 trains), and all pass `fresh_eval/check_questions.py`. Claude drafted 103; cricket was checked by Claude against published records or second queries and reviewed by Clark, trains was checked by Yashvi, and no SQL needed changing. They added 16 more (ids 201–210 and 301–306).
- **Step 21 (done):** no reward hacking in step 19’s 4,000 training answers; see `results/reward_hacking_check_1.md`. `notebooks/05_grpo.ipynb` now ends with `src/check_samples.py`, so every step 23 run prints the same check.
- **Step 22 (done):** the fresh test set was cross-checked by both partners and frozen on 19 December 2026 with the tag `fresh-eval-v1` (commit `9baacc8`). **Never edit `fresh_eval/questions.json` or the two databases again.** To check that nothing changed, run `git diff fresh-eval-v1 -- fresh_eval/questions.json fresh_eval/database`; it should print nothing. Step 24 can now score on it.
- **Step 23 (done):** with 1,200 steps, GRPO from the base model scores **76.3%** on Spider dev and SFT → GRPO scores **78.7%** (SFT alone: 78.3%, so the gain is within noise). No reward hacking. See `results/grpo_long_runs.md`. SFT → GRPO had little to learn from: 84% of its groups gave no signal. Both adapters are in the outputs of the private Kaggle notebooks `clarkfernandes/05-grpo` version 4 and `clarkfernandes/05-grpo-sft` version 1; step 24 needs them.
- **Step 24 (done):** four models scored on three sets; see `results/table.md`. GRPO from the base model gets 76.5% on Spider dev, 33.8% on BIRD dev and 56.3% on the fresh set; SFT gets 78.3%, 32.1% and 55.5%; zero-shot gets 53.1%, 25.2% and 34.5%. GRPO clearly beats zero-shot on all three, but no gap between GRPO and SFT, or between SFT → GRPO and SFT, is significant. **Don’t claim that RL beats SFT.** Run with `notebooks/07_score_all.ipynb`; predictions are in `results/predictions/step24/`.
- **Step 27 (done):** 1,500 Hinglish training questions, translated from our own Spider training questions (HinglishDB needs BIRD training databases we don't have). Yashvi spot-checked 150 and fixed 11. They are in the private Kaggle dataset `yashviiidalal/spider-train-hinglish` (version 2, `train_hinglish.json`). Claude checked that all 1,500 come from `train_filtered.json` with unchanged SQL and that none use a test database. See `results/hinglish_train.md`; the script is `hinglish_eval/make_train.py`.
- **Step 28 (done):** GRPO with the 1,500 Hinglish questions added scores 75.0% on Spider dev against 76.3% without them, which is within noise. Whether it helps on Hinglish is not known until step 30. See `results/hinglish_run.md`.
- **Step 29 (done):** without the 0.1 bonus for queries that run, GRPO scores 75.7% on Spider dev against 76.3% with it, which is within noise. With 4 answers per question instead of 8 it scores 74.6%, lower but also not a significant gap; we keep 8. Without `<think>` it scores 74.4%, again lower but not a significant gap; we keep `<think>`. See `results/ablations.md`.

**Where things are:**
- `src/prompts.py` + `tests/test_prompts.py`: prompt builder (step 8). Run the tests with `python -m pytest` from the repo root.
- `results/baselines.json`, `results/predictions/`, `results/error_analysis_1.5B.md`: zero-shot baselines (step 9). Spider dev: 0.5B 34.5%, 1.5B 52.8%, 7B-AWQ 80.8%.
- `notebooks/01_baselines.ipynb`: the baseline run.
- `notebooks/02_grpo_skeleton.ipynb`: the GRPO pipeline (Unsloth + vLLM + TRL 0.22.2) with a placeholder reward, run on Kaggle with outputs. Step 16 swaps in `rewards.execution_reward`.
- `docs/reading-notes.md`: GRPO / Arctic-Text2SQL-R1 / DAPO notes and the chosen GRPO settings.
- `results/grpo_skeleton_run.md`: what the skeleton run showed.
- `docs/kaggle-setup.md`: the install cell, the `packaging` fix and the T4 `TRITON_ATTN` fix. All three are required.

**Lessons that change the next runs** (details in `results/grpo_skeleton_run.md`):
- The 0.5B model ignores `<think>` tags, so **don't reward the format**; reward execution only (`extract_sql` just needs the sql block).
- Answers hit 512 tokens 6–31% of the time, so use `max_completion_length=768` for real runs.
- Many groups had identical rewards, giving zero gradient. Step 18's difficulty filter addresses this.
- 0.5B ran at about 10 s/step with 11.8 of 15 GB used. Expect 1.5B to be 3–4× slower.
- Kaggle loads the private repo through a `GITHUB_TOKEN` secret (a read-only fine-grained token).
- Kaggle mounts the data at `/kaggle/input/datasets/yashviiidalal/spider-text-2-sql/spider_data`; the notebooks find it with `glob`. Kaggle datasets: `yashviiidalal/spider-text-2-sql` and `yashviiidalal/bird-dev`.

## Environment

- Clark's Windows machine: run all Python inside **WSL**, because Windows Smart App Control blocks packages like PyTorch and pandas. Git and `gh` work from Windows.
- GPU training runs on **Kaggle** (GPU T4 x2, not P100). See §8 of the plan.
- Answer Clark's quick questions briefly, in a few lines.
