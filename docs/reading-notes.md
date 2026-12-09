# Reading notes for step 10: GRPO, Arctic-Text2SQL-R1, DAPO

What each paper says that matters for **our** run (Qwen2.5-Coder-0.5B/1.5B, Spider + BIRD, free Kaggle T4s, TRL 0.22.2).
Numbers marked "paper" come from the papers; anything marked "our choice" is ours and still needs testing.

Papers:
- DeepSeekMath, Shao et al., 2024. arXiv:2402.03300. GRPO is defined in Section 4.1, and the RL insights are in Section 5.2.
- Arctic-Text2SQL-R1: Simple Rewards, Strong Reasoning in Text-to-SQL, Yao et al. (Snowflake), 2025. arXiv:2505.20315.
- DAPO: An Open-Source LLM Reinforcement Learning System at Scale, Yu et al., 2025. arXiv:2503.14476.

---

## 1. GRPO in one page (DeepSeekMath)

**Why not PPO:** PPO needs a value model about as big as the policy, which doubles memory. GRPO drops it and uses
the other answers to the same question as the baseline.

**One training step:**
1. For each question, sample a **group** of G answers from the current model.
2. Score each answer with the reward. Ours is execution: 1 if the rows match, 0.1 if the query runs, 0 otherwise.
3. **Advantage** = (reward − group mean) / group std. Every token of answer i gets the same advantage.
   Answers better than their group are pushed up, and worse ones are pushed down.
4. Update with a PPO-style clipped ratio, `min(ratio·A, clip(ratio, 1−ε, 1+ε)·A)`, averaged over tokens.
   Optionally subtract β·KL(policy ‖ reference). The KL goes **into the loss**, not into the reward, using the
   estimator `x − log x − 1` with x = π_ref/π_θ.

**Paper settings:** lr 1e-6, β = 0.04, max length 1024, batch 1024, one update per sampling round.

**Key insight for our write-up:** RL improved **Maj@K but not Pass@K**. The paper's reading is that RL makes the
model pick its already-reachable correct answers more reliably, rather than teaching it new skills. For us, this
means **Pass@K of the untrained model is roughly the ceiling** for GRPO. It's cheap to measure and makes a good
"why it works" plot (RQ material). Online sampling, from the current model, beat offline sampling.

**A direct consequence:** if all G answers to a question get the same reward, the advantage is 0 and that question
teaches nothing. Too-easy and too-hard questions are wasted compute (see DAPO's dynamic sampling below).

---

## 2. Arctic-Text2SQL-R1: the closest paper to ours

**Reward (paper):** 1 if the execution result matches, **0.1** if the SQL is valid and runs, 0 otherwise. This is
exactly our `execution_reward`. They tried finer-grained rewards (partial overlap, schema matching, and so on), and
these **didn't help or caused "lazy" behaviour**. Keep the reward simple; this is a good citation for our design choice.

**RL settings (paper):** GRPO, temperature **0.8**, **16** rollouts per question (16, 24 and 32 were no different),
256 rollouts per batch (16 questions × 16), 128 per update, β = **0.001**, ε = 0.2. Online RL beat batch/offline RL.
The paper doesn't report the learning rate or step count.

**Data filtering (paper), worth copying:** drop training examples whose **gold SQL returns an empty result**, or
whose gold SQL **takes more than 5 s** to run. This removed about 1,400 BIRD and 1,700 Spider training examples. Empty
gold results are a problem because a wrong query that also returns nothing gets full reward.
→ We should do the same in our data loader (step 12/13).

**Prompt (paper):** a system prompt plus schema, with reasoning in `<think>` and the final SQL in `<answer>`. Prompt format
made a big difference (67.9 → 70.5 BIRD dev on 32B, from switching to an OmniSQL-style prompt). Our prompt
(`src/prompts.py`) uses a ```sql block instead of `<answer>`, which is fine, but prompt changes are a real lever.

**What else helped:**
- Starting from a **stronger model** matters most. Their best runs start from OmniSQL SFT checkpoints, not plain Qwen.
- Mixing datasets (BIRD + Spider + filtered synthetic data) beats training on BIRD alone.
- Majority voting over 8 samples adds about +1 point at test time.
- Response length first **drops, then rises** during training (U-shaped). That's normal; don't panic.

**Their numbers (paper):** only 7B, 14B and 32B models; no 0.5B/1.5B, and no Spider dev, only Spider test.
- Qwen2.5-Coder-7B-Instruct with their GRPO, no SFT: BIRD dev **63.9**, Spider test **85.0** (greedy).
- The same base model without RL: BIRD dev 50.9, Spider test 82.2.
- Arctic-R1-7B (from OmniSQL-7B): BIRD dev 68.9, Spider test 88.8.

→ **Our gap to fill:** nobody reports GRPO on 0.5B/1.5B text-to-SQL, or on Hinglish. This is our contribution.

Note that their Spider dev, after filtering, has **985** examples, not 1,034. If we compare with papers that use the
filtered set, say so.

---

## 3. DAPO: four fixes to plain GRPO

Ablation on AIME (paper, Qwen2.5-32B): naive GRPO 30 → +overlong filtering 36 → +clip-higher 38 →
+soft overlong penalty 41 → +token-level loss 42 → +dynamic sampling **50**.

| Fix | What it does | Why | In TRL 0.22.2 |
|---|---|---|---|
| **Clip-Higher** | ε_low = 0.2, **ε_high = 0.28** | Symmetric clipping stops rare tokens from growing, so entropy collapses and all G answers become identical | `epsilon=0.2, epsilon_high=0.28` (default: ε_high = ε) |
| **Dynamic sampling** | Drop groups where all answers are right or all wrong; refill the batch | Those groups have advantage 0 and give no gradient. Largest single gain (+8) | Not built in as a config option. Our version: **pre-filter questions** the model always or never solves (see plan below) |
| **Token-level loss** | Average the loss over all tokens in the batch, not per answer | Long rambling answers get properly penalised; more stable length | `loss_type="dapo"`, **already the default** |
| **Overlong handling** | Don't train on truncated answers; mild length penalty near the limit | A truncated but correct line of reasoning shouldn't be punished as wrong | `mask_truncated_completions=True` (default False) |

**KL:** DAPO removes it (β = 0). TRL 0.22.2's default is also `beta=0.0`, which means **no reference model is loaded**.
That saves a full copy of the model in GPU memory, which matters on a T4.

**What to watch while training (paper):**
- **Entropy:** should stay steady or rise slowly. A collapse means every sample is the same, so exploration is gone.
  Entropy that is too high means gibberish.
- **Reward:** should rise steadily. The paper warns train reward can rise while validation stalls (overfitting),
  so **always watch a held-out score**.
- **Share of all-correct groups:** if it climbs, the data is getting too easy and should be refreshed or filtered.
- **Response length:** not monotonic; read it together with accuracy.

---

## 4. What this means for our run: proposed starting config (our choice)

TRL 0.22.2 `GRPOConfig` values for the first real 0.5B run. TRL's own defaults are in brackets.

```python
GRPOConfig(
    learning_rate=5e-6,             # [1e-6] papers used 1e-6 at 7B-32B with full fine-tuning; small LoRA runs usually need more. Try 1e-6 / 5e-6 / 2e-5 on 0.5B
    num_generations=8,              # [8] papers use 16; 8 fits T4 memory. RQ: try 16 on 0.5B if time allows
    temperature=0.8,                # [1.0] Arctic's value, same task
    max_completion_length=512,      # [256] Yashvi's baselines used 512 with no "no SQL" failures on 1.5B/7B
    beta=0.0,                       # [0.0] DAPO; no reference model = less memory. Arctic used 0.001
    epsilon=0.2, epsilon_high=0.28, # [0.2, None] DAPO clip-higher
    loss_type="dapo",               # [dapo] token-level loss
    mask_truncated_completions=True,# [False] DAPO overlong filtering
    scale_rewards="group",          # [group] standard GRPO advantage
)
```

**Data plan, from Arctic + DAPO:**
1. Drop training examples whose gold SQL returns no rows or runs longer than 5 s (Arctic).
2. **Difficulty filter (our version of dynamic sampling):** sample 8 answers per training question with the
   base model once (vLLM, cheap). Drop questions where all 8 are right or all 8 are wrong, since they give zero
   gradient anyway. Yashvi's baselines suggest roughly half of Spider is already solved by 1.5B, so this could
   save a lot of the scarce T4 hours.
   This also gives us **Pass@8 of the base model** for free, the DeepSeekMath "ceiling" number.
3. Train on Spider train + BIRD train together (Arctic: mixing beats a single dataset).

**What to log in W&B:** reward mean, the share of answers that run (≥ 0.1), entropy, completion length, the share of
all-right/all-wrong groups, and a Spider-dev subset score every N steps.

**Expected effect, from Yashvi's error analysis:** about 25% of 1.5B queries don't run at all (`no such column`,
mixed-up aliases). These get reward 0 against 0.1+ for runnable siblings, so GRPO should fix them first.
Set-logic mistakes (INTERSECT / EXCEPT / NOT IN) run but return wrong rows, which is harder. Track them separately.

---

## Open questions for the skeleton (step 10, second half)
- Does Unsloth's GRPO patch support `epsilon_high` and `mask_truncated_completions` in this TRL version? Check this
  once the notebook runs.
- What learning rate works for 0.5B with LoRA? Try a quick sweep of 3 values × 50 steps.
- How much T4 memory does 8 generations × 512 tokens use with vLLM colocated? This decides whether 16 fits.
