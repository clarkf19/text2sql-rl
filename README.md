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

Hinglish test sets are being checked; those results come next.

- **Read more:** [write-up (draft)](docs/write-up.md) · [all results](results/table.md) · [ablations](results/ablations.md)
- **Our test set:** 119 questions on IPL cricket and train bookings, in [`fresh_eval/`](fresh_eval/README.md)
- **Plan and progress:** [PROJECT_PLAN.md](PROJECT_PLAN.md)
- **Run it:** [how we work](docs/how-we-work.md). Tests: `python -m pytest`

By Yashvi (data and evaluation) and Clark Fernandes (training).
