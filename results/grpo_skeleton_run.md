# GRPO skeleton run (step 10)

`notebooks/02_grpo_skeleton.ipynb`, run on Kaggle (one T4) by Clark.

**Setup:** Qwen2.5-Coder-0.5B-Instruct, LoRA rank 32, 200 Spider train questions, 30 steps, 8 answers per question,
16 completions per step, max 512 new tokens. Placeholder reward: format (0.5 for `<think>`, 0.5 for a sql block)
plus parses (1.0). DAPO-style settings: beta 0, epsilon_high 0.28, `dapo` loss, truncated completions masked.

## Result: the pipeline works

- Trained 30 steps with no errors. **About 10 s per step** (311 s of training in total).
- Unsloth accepted `epsilon_high=0.28` and `mask_truncated_completions=True`; nothing had to be removed.
- **GPU memory:** 11.8 of 15.4 GB used on GPU 0 (peak reserved 12.9 GB). The second T4 was unused, as intended.
- The LoRA adapter saved and loaded; greedy generation on 50 dev questions works with and without it.

| | format reward | parses reward |
|---|---|---|
| Before training (50 dev, greedy) | 0.50 | 1.00 |
| After 30 steps | 0.50 | 1.00 |

No change was expected. The placeholder reward is the same for nearly every answer, so there is almost nothing to learn.

## What we learned for the real runs

1. **The 0.5B model ignores the `<think>` tags.** Format reward stayed at about 0.5 in every step: the model writes a
   ```sql block but reasons in plain text instead of inside `<think>…</think>`. It isn't a problem for scoring,
   because `extract_sql` only needs the sql block. But it means **don't make `<think>` part of the reward**,
   or GRPO will spend its effort on the tags instead of the SQL.
2. **Most groups gave zero gradient.** In 13 of 30 steps every answer got the same reward (reward_std 0), so the loss
   was 0. This is the problem DAPO's dynamic sampling targets, and the reason for the step 18 difficulty filter.
   With the execution reward (1 / 0.1 / 0) there should be far more spread.
3. **Answers get cut off at 512 tokens.** 6–12% of answers hit the limit in a typical step, and 31% in step 30.
   Unsloth warns that over 10% destabilises RL. For the real runs: **raise `max_completion_length` to 768**
   (about 3.5 GB of GPU memory is still free) and watch `completions/clipped_ratio`.
4. **Reward hacking to watch for:** one sample selected every column of the table to get a parseable query. The
   execution reward punishes that (the rows won't match), but it's the kind of output step 21 should check for.
5. **Speed estimate:** about 10 s per step for 0.5B with 16 completions. Expect roughly 3–4× that for 1.5B,
   so about 100 steps per hour. Measure it in step 16.
