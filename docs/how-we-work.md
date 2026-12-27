# How we work on this project

Practical notes for whoever picks up the work, person or AI assistant. `CLAUDE.md` has the current status; this file has
the how-to.

## Local machine (Clark's Windows laptop)

- Run all Python inside **WSL**: Windows Smart App Control blocks packages like PyTorch and pandas. Git and `gh` work from
  Windows.
- Run the tests from WSL:

      cd /mnt/c/Users/clark/text2sql-rl && ~/.local/bin/uv run --no-project -p 3.12 --with pytest python -m pytest -q -p no:cacheprovider

- Plain-Python scripts with no packages (like `hinglish_eval/check_hinglish.py`) also run with Windows `python`.
- Local copies of data go in `data/` (git-ignored). `data/spider/dev.json` is Spider's dev set, downloaded on 20 December 2026.

## Kaggle

- Accounts: Clark is `clarkfernandes`, Yashvi is `yashviiidalal`. GPU: **T4 x2**, about 30 hours a week per account.
- Datasets (Yashvi's, private, shared with Clark): `spider-text-2-sql` (Spider with databases), `bird-dev`,
  `spider-train-filtered` (`train_filtered.json`, step 18), `spider-train-hinglish` (`train_hinglish.json`, step 27).
- Notebooks hold the trained models in their outputs, so later notebooks add them as inputs:

  | Notebook (Clark's account) | What it holds |
  |---|---|
  | `04-sft` version 2 | SFT adapter (78.3% on Spider dev) |
  | `05-grpo` version 4 | GRPO from the base model, 1,200 steps (76.3%) |
  | `05-grpo-sft` version 1 | SFT → GRPO (78.7%) |
  | `05-grpo-nobonus`, `05-grpo-4answers`, `05-grpo-nothink` version 1 | the three step 29 ablations |
  | `05-grpo-hinglish` version 1 | GRPO with Hinglish questions added, step 28 (75.0%) |

  `04-sft`, `05-grpo` and `05-grpo-sft` are shared with Yashvi.

### Starting a run from a notebook in this repo

1. Copy the notebook and edit its settings cell (for `05_grpo.ipynb`: `MODE`, `START`, `BRANCH` and the ablation switches).
   `BRANCH` is the git branch the notebook clones, so push your code first.
2. On Kaggle: **Create → Notebook**, then **File → Import Notebook** and upload the copy. Rename it.
3. **Add Input**: the datasets the notebook's first cell names (usually `spider-text-2-sql` and `spider-train-filtered`).
4. **Add-ons → Secrets**: tick `GITHUB_TOKEN` (read-only token for this private repo) and `WANDB_API_KEY`.
5. **Settings → Accelerator → GPU T4 x2**.
6. **Save Version → Save & Run All (Commit)**. It runs in the background; the laptop can be closed.

Read a run's progress at `https://www.kaggle.com/code/<user>/<notebook>/log`. The last cell prints a result JSON (search the
log for `"mode": "full"`), the Spider dev score and the reward-hacking table. A 1,200-step 1.5B GRPO run takes 2.5–3.5 hours
plus about 8 minutes of setup.

### Things that go wrong

- **"We can't find that page" on our own notebooks or datasets** means the browser is signed out. Sign in at
  `https://www.kaggle.com/account/login`.
- The T4 needs the fixes in `docs/kaggle-setup.md` (install cell, `packaging`, `TRITON_ATTN`).
- The big **Download** button on a dataset downloads the whole dataset (1.83 GB for Spider). To get one file, open it in the
  Data Explorer and use the small download icon next to its name.

## Weights & Biases

Both partners log runs with **Yashvi's W&B key**, on purpose, so every run lands in one project:
`dalalyashvi8706-personal-use/text2sql-rl`. The key lives only in Kaggle secrets. Never put a key in the repo or in chat.

## Conventions

- One branch and one pull request per piece of work. Clark merges his own PRs when he says "merge it".
- Tick a step in `PROJECT_PLAN.md` §10 in the same commit as the work, and update the status in `CLAUDE.md`.
- Each run gets a write-up in `results/` with its Kaggle notebook and version, W&B run, commit and a result JSON.
- Compare scores honestly: one run each, so a gap under about 2 points on Spider dev is within noise.
- No AI attribution in commits or PRs, and nothing about anyone's background outside this project.
