# text2sql-rl

Teaching a 1.5B open model to turn questions into SQL, with reinforcement learning (GRPO) and a reward that comes from running each query.

| Model | Spider dev | BIRD dev | Our own databases |
|---|---|---|---|
| Qwen2.5-Coder-1.5B, before training | 53.1% | 25.2% | 34.5% |
| Fine-tuned (SFT) | 78.3% | 32.1% | 55.5% |
| **GRPO** | **76.5%** | **33.8%** | **56.3%** |
| SFT, then GRPO | 78.7% | 33.5% | 55.5% |

*Share of questions whose query returns the right rows.*

**GRPO clearly beats the untrained model on all three sets. It is level with fine-tuning, not better:** none of those gaps is
statistically significant. Each model was trained once.

**In Hinglish every model gets worse**, and 1,500 Hinglish training questions win some of that back. The same questions, in both languages:

| Model | Spider (500), English → Hinglish | Our own (119), English → Hinglish |
|---|---|---|
| Before training | 53.0% → 35.2% | 34.5% → 23.5% |
| GRPO | 75.0% → 52.0% | 55.5% → 34.5% |
| **GRPO + Hinglish questions** | 74.6% → **57.4%** | 57.1% → **40.3%** |

- **Read more:** [write-up (draft)](docs/write-up.md) · [English results](results/table.md) · [Hinglish results](results/table_hinglish.md) · [the model](https://huggingface.co/clarkfern/text2sql-grpo-hinglish-1.5b-GGUF) · [our test questions](https://huggingface.co/datasets/clarkfern/text2sql-hinglish-eval) · [ablations](results/ablations.md)
- **Our test set:** 119 questions on IPL cricket and train bookings, in [English](fresh_eval/README.md) and [Hinglish](hinglish_eval/README.md)
- **Plan and progress:** [PROJECT_PLAN.md](PROJECT_PLAN.md)
- **Run it:** [how we work](docs/how-we-work.md). Tests: `python -m pytest`

By Yashvi (data and evaluation) and Clark Fernandes (training).
