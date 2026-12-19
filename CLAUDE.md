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

## Current status (updated 17 December 2026)

Steps 1–19 and 21 are done (step 20 is in progress), except step 2 (both accounts and the shared W&B project still need confirming). The ticks in `PROJECT_PLAN.md` §10 are the source of truth.

**Next steps:**
- **Base model (step 11, decided):** **Qwen2.5-Coder-1.5B-Instruct**. See §16 of the plan.
- **Step 15 (done):** the SFT baseline scores **78.3%** on Spider dev (zero-shot: 52.8%). GRPO has to beat this. See `results/sft_run.md`. The adapter is in the output of the private Kaggle notebook `clarkfernandes/04-sft`, version 2; step 23 needs it.
- **Step 16 (done):** GRPO runs end to end on 0.5B with the execution reward and logs to W&B. See `results/grpo_test_run.md`.
- **Step 17 (done):** two fresh databases, `ipl_cricket` and `train_bookings`, in `fresh_eval/database/`. Read `fresh_eval/README.md` before writing questions for step 20.
- **Step 18 (done):** `train_filtered.json` keeps 4,508 of 6,557 training questions. It is in the private Kaggle dataset `yashviiidalal/spider-train-filtered`. See `results/filter_run.md`.
- **Step 19 (done):** the first full 1.5B GRPO run (from the base model, 250 steps) scores **58.1%** on Spider dev: above zero-shot 52.8%, far below SFT 78.3%. The reward was still rising. See `results/grpo_full_run.md`. Step 23 should run longer and also start from the SFT adapter.
- **Step 20 (in progress):** 103 draft questions are in `fresh_eval/questions.json` (52 cricket, 51 trains), drafted by Claude, every query passing `fresh_eval/check_questions.py`. Each partner checks one database and adds 5–10 questions of their own; see `fresh_eval/REVIEW.md`. **Cricket is done** (Clark): all 52 answers checked against published records or a second query, none needed changes, and 10 own questions were added (ids 201–210). **Trains (ids 53–103) is Yashvi’s.** Tick step 20 only after both checks.
- **Step 21 (done):** no reward hacking in step 19’s 4,000 training answers; see `results/reward_hacking_check_1.md`. `notebooks/05_grpo.ipynb` now ends with `src/check_samples.py`, so every step 23 run prints the same check.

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
