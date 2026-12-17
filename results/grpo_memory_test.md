# Memory and resume test for the 1.5B GRPO run (before step 19)

`notebooks/05_grpo.ipynb` with `MODE = "test"`, commit `eb95810`, run on Kaggle (one T4) on 17 December 2026:
Qwen2.5-Coder-1.5B-Instruct on the 40 longest training prompts, 6 steps, then a resume up to step 10.

| | Result |
|---|---|
| Fits in memory | yes, at the first setting tried (`--gpu-memory 0.6`) |
| Peak GPU memory | 13.5 GB before the resume, **14.7 GB** after it, of 15.6 GB |
| Speed | **26 s per step**, so about 1.8 hours for 250 steps, plus about 30 minutes for setup and scoring |
| Resume | continued from `checkpoint-6`; steps 1–10 were all logged |
| Longest answer | 636 of 768 tokens; none were cut off |

The scores of this test mean nothing: it is far too short.

## Settings for the full run

- **`GPU_MEMORY = 0.5`**, not 0.6. At 0.6 less than 1 GB was free, which is risky over hundreds of steps. vLLM had room for
  281,616 tokens and one step needs at most about 37,000, so a smaller share should cost no speed. The value 0.5 itself has not been run yet.
- **Keep `MAX_STEPS` the same when resuming.** The learning rate follows a curve that ends at `MAX_STEPS`. This test raised it from
  6 to 10, so step 7 ran with a learning rate of 0.
- A 12-hour Kaggle session has room for far more than 250 steps if the reward is still rising.
