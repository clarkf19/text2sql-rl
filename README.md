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

- **See it work:** [demo video](demo/demo.mp4) (93 seconds, no sound), or run [`demo/app.py`](demo/app.py) on your own machine
- **Read more:** [write-up](docs/write-up.md) · [English results](results/table.md) · [Hinglish results](results/table_hinglish.md) · [the model](https://huggingface.co/clarkfern/text2sql-grpo-hinglish-1.5b-GGUF) · [our test questions](https://huggingface.co/datasets/clarkfern/text2sql-hinglish-eval) · [ablations](results/ablations.md)
- **Our test set:** 119 questions on IPL cricket and train bookings, in [English](fresh_eval/README.md) and [Hinglish](hinglish_eval/README.md)
- **Plan and progress:** [PROJECT_PLAN.md](PROJECT_PLAN.md)
- **Run it:** [how we work](docs/how-we-work.md). Tests: `python -m pytest`
- **Private links:** our Kaggle notebooks, Kaggle datasets and W&B runs are private, so links to them won't open for other people. The notebooks' code is in [`notebooks/`](notebooks/) and the scores are in [`results/`](results/).

## Licences

- **Our code:** [Apache 2.0](LICENSE).
- **Cricket data** (`fresh_eval/database/ipl_cricket`): from [Cricsheet](https://cricsheet.org), under the [Open Data Commons Attribution License 1.0](http://opendatacommons.org/licenses/by/1.0/). See [`fresh_eval/README.md`](fresh_eval/README.md).
- **Our 119 questions and the invented train bookings:** the same licence as the cricket data, as on [Hugging Face](https://huggingface.co/datasets/clarkfern/text2sql-hinglish-eval).
- **Spider questions and queries** (`hinglish_eval/spider_dev_500.json`, and those quoted in `results/`): from [Spider](https://yale-lily.github.io/spider), under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We translated the 500 questions into Hinglish, and the translations are under the same licence.

By Yashvi (data and evaluation) and Clark Fernandes (training).
