# GRPO test run with the execution reward (step 16)

`notebooks/05_grpo.ipynb` at commit `b5f7c04`, run on Kaggle (one T4) on 17 December 2026.

**Setup:** Qwen2.5-Coder-0.5B-Instruct, LoRA rank 32, learning rate 5e-6, 100 steps, 2 questions × 8 answers per step,
at most 768 new tokens, Spider train without the 8 validation databases. No difficulty filter yet (step 18).

## Result: the pipeline works with the real reward

- All 100 steps ran without errors, and all 100 reward values were read back from W&B.
- **12.6 s per step**, 21 minutes of training and 33 minutes in total. Peak GPU memory was 12.8 GB.
- The saved adapter loads in vLLM and answers questions.
- **The model did not improve, and no improvement was expected from such a short run.** First 100 Spider dev questions: 33% before,
  32% after. That is a difference of one question, so it means nothing.

| Average over all answers | First 20 steps | Last 20 steps | All steps |
|---|---|---|---|
| Reward | 0.381 | 0.367 | 0.316 |
| Correct | 36.6% | 35.3% | 29.6% |
| Query runs | 52.2% | 48.7% | 49.3% |
| Questions where all 8 rewards are equal | 15.0% | 22.5% | 16.0% |

With only 2 questions per step, the reward jumps between 0 and 1 depending on how hard the questions are. Judge the real run
by a moving average and a held-out score, not by single steps.

## What this means for step 19

1. **The execution reward gives far more signal than the placeholder.** 16% of questions taught nothing, against 13 of 30
   whole steps with zero loss in the skeleton run. Step 18's filter should lower this further.
2. **768 tokens is enough.** Only 0.3% of answers were cut off (6–31% at 512).
3. **Half of the 0.5B model's queries don't run at all**, so there is clear room to improve before set logic matters.
4. **Memory is tight for 1.5B.** 0.5B already peaked at 12.8 of about 15 GB. Do a short memory test first, and lower
   `gpu_memory_utilization` if it runs out.
5. **Time:** if 1.5B is 3–4× slower, 250 steps take about 3–3.5 hours.
6. **Not tested yet:** stopping and resuming, which is part of step 19.
