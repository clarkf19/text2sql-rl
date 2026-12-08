# CLAUDE.md

Read `PROJECT_PLAN.md` first: it holds the goal, method, roles and the 35-step order ("Exact order of steps" in §10). Tick a step's box in that file when it is done, in the same commit as the work.

## Who's who

- **Partner A: Yashvi**, environment & evaluation (data, SQL runner, rewards, scoring, test sets, error analysis). GitHub: ______.
- **Partner B: Clark Fernandes**, training (SFT, GRPO runs, checkpoints, ablations, Hugging Face release, demo).
- Work on the steps for your letter, in order. When Clark is using Claude, focus on the B steps. Steps marked ⟂ run in parallel with the step before them.

## Rules

- **Commits and PRs:** no `Co-Authored-By` lines or any AI attribution.
- **Docs and commits:** keep personal background and past projects out of everything in this repo. Write only about this project.
- **Git:** work on a branch, open a pull request, and the other partner reviews it before merging to `main`.
- **Never commit** datasets, large databases or checkpoints. They go in `data/` and `checkpoints/` (git-ignored) or on Hugging Face.
- **Frozen test sets:** never edit or tune on anything tagged `fresh-eval-v1` or `hinglish-eval-v1`.

## Environment

- Clark's Windows machine: run all Python inside **WSL**, because Windows Smart App Control blocks packages like PyTorch and pandas. Git and `gh` work from Windows.
- GPU training runs on **Kaggle** (GPU T4 x2, not P100). See §8 of the plan.
- Answer Clark's quick questions briefly, in a few lines.
