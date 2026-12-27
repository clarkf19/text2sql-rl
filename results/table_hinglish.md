# Results on Hinglish questions: execution accuracy

Step 30, `notebooks/08_score_hinglish.ipynb`, code at commit `bae03f4`, questions `hinglish-eval-v1`, 27 December 2026.

The English and Hinglish columns hold the same questions.

| Model | Spider dev subset (500), English | Spider dev subset (500), Hinglish | Fresh (119), English | Fresh (119), Hinglish |
|---|---|---|---|---|
| 1.5B zero-shot | 53.0% | 35.2% | 34.5% | 23.5% |
| 1.5B SFT | 79.4% | 52.2% | 55.5% | 31.9% |
| 1.5B GRPO | 75.0% | 52.0% | 55.5% | 34.5% |
| 1.5B SFT → GRPO | 79.8% | 51.4% | 55.5% | 34.5% |
| 1.5B GRPO + Hinglish | 74.6% | 57.4% | 57.1% | 40.3% |

## What does Hinglish cost?

The same model on the same questions, Hinglish minus English. Above p = 0.05, the gap could easily be chance.

| Test set | Model | Gap (points) | Only Hinglish is right | Only English is right | p |
|---|---|---|---|---|---|
| Spider dev subset | 1.5B zero-shot | -17.8 | 28 | 117 | < 0.001 |
| Spider dev subset | 1.5B SFT | -27.2 | 9 | 145 | < 0.001 |
| Spider dev subset | 1.5B GRPO | -23.0 | 11 | 126 | < 0.001 |
| Spider dev subset | 1.5B SFT → GRPO | -28.4 | 8 | 150 | < 0.001 |
| Spider dev subset | 1.5B GRPO + Hinglish | -17.2 | 17 | 103 | < 0.001 |
| Fresh | 1.5B zero-shot | -10.9 | 10 | 23 | 0.035 |
| Fresh | 1.5B SFT | -23.5 | 3 | 31 | < 0.001 |
| Fresh | 1.5B GRPO | -21.0 | 4 | 29 | < 0.001 |
| Fresh | 1.5B SFT → GRPO | -21.0 | 3 | 28 | < 0.001 |
| Fresh | 1.5B GRPO + Hinglish | -16.8 | 3 | 23 | < 0.001 |

## Which model is better?

| Test set | Comparison | Gap (points) | Only the first is right | Only the second is right | p |
|---|---|---|---|---|---|
| Spider dev subset, Hinglish | 1.5B GRPO + Hinglish vs 1.5B GRPO | +5.4 | 39 | 12 | < 0.001 |
| Spider dev subset, Hinglish | 1.5B GRPO vs 1.5B SFT | -0.2 | 64 | 65 | 1.000 |
| Spider dev subset, Hinglish | 1.5B GRPO vs 1.5B zero-shot | +16.8 | 106 | 22 | < 0.001 |
| Spider dev subset, Hinglish | 1.5B GRPO + Hinglish vs 1.5B zero-shot | +22.2 | 129 | 18 | < 0.001 |
| Spider dev subset, English | 1.5B GRPO + Hinglish vs 1.5B GRPO | -0.4 | 15 | 17 | 0.860 |
| Spider dev subset, English | 1.5B GRPO vs 1.5B SFT | -4.4 | 24 | 46 | 0.012 |
| Spider dev subset, English | 1.5B GRPO vs 1.5B zero-shot | +22.0 | 134 | 24 | < 0.001 |
| Spider dev subset, English | 1.5B GRPO + Hinglish vs 1.5B zero-shot | +21.6 | 136 | 28 | < 0.001 |
| Fresh, Hinglish | 1.5B GRPO + Hinglish vs 1.5B GRPO | +5.9 | 7 | 0 | 0.016 |
| Fresh, Hinglish | 1.5B GRPO vs 1.5B SFT | +2.5 | 11 | 8 | 0.648 |
| Fresh, Hinglish | 1.5B GRPO vs 1.5B zero-shot | +10.9 | 20 | 7 | 0.019 |
| Fresh, Hinglish | 1.5B GRPO + Hinglish vs 1.5B zero-shot | +16.8 | 25 | 5 | < 0.001 |
| Fresh, English | 1.5B GRPO + Hinglish vs 1.5B GRPO | +1.7 | 4 | 2 | 0.688 |
| Fresh, English | 1.5B GRPO vs 1.5B SFT | +0.0 | 11 | 11 | 1.000 |
| Fresh, English | 1.5B GRPO vs 1.5B zero-shot | +21.0 | 31 | 6 | < 0.001 |
| Fresh, English | 1.5B GRPO + Hinglish vs 1.5B zero-shot | +22.7 | 33 | 6 | < 0.001 |

## How it was scored

- Greedy decoding, one query per question, at most 512 new tokens, prompts up to 1,500 tokens.
- Our scorer, which follows Spider's official script.
- Only the question is in Hinglish. The schema, the instructions and the correct SQL are the same as in English.
- To compare models in English, use all of Spider dev in results/table.md, not this subset of 500.
- One training run per model, so small gaps between models may not repeat.
