# Results: execution accuracy

Step 24, `notebooks/07_score_all.ipynb`, code at commit `48cf2c9`, 19 December 2026.

| Model | Spider dev (1,034) | BIRD dev (1,534) | Fresh EN (119) |
|---|---|---|---|
| 1.5B zero-shot | 53.1% | 25.2% | 34.5% |
| 1.5B SFT | 78.3% | 32.1% | 55.5% |
| 1.5B GRPO | 76.5% | 33.8% | 56.3% |
| 1.5B SFT → GRPO | 78.7% | 33.5% | 55.5% |

## Are the differences real?

Each line compares two models on the same questions. Above p = 0.05, the gap could easily be chance.

| Test set | Comparison | Gap (points) | Only the first is right | Only the second is right | p |
|---|---|---|---|---|---|
| Spider dev | 1.5B GRPO vs 1.5B zero-shot | +23.4 | 284 | 42 | < 0.001 |
| Spider dev | 1.5B GRPO vs 1.5B SFT | -1.8 | 69 | 88 | 0.151 |
| Spider dev | 1.5B SFT → GRPO vs 1.5B SFT | +0.4 | 24 | 20 | 0.652 |
| BIRD dev | 1.5B GRPO vs 1.5B zero-shot | +8.6 | 257 | 125 | < 0.001 |
| BIRD dev | 1.5B GRPO vs 1.5B SFT | +1.8 | 173 | 146 | 0.145 |
| BIRD dev | 1.5B SFT → GRPO vs 1.5B SFT | +1.4 | 75 | 53 | 0.063 |
| Fresh EN | 1.5B GRPO vs 1.5B zero-shot | +21.8 | 32 | 6 | < 0.001 |
| Fresh EN | 1.5B GRPO vs 1.5B SFT | +0.8 | 12 | 11 | 1.000 |
| Fresh EN | 1.5B SFT → GRPO vs 1.5B SFT | +0.0 | 2 | 2 | 1.000 |

## Fresh EN by database

| Model | ipl_cricket (62) | train_bookings (57) |
|---|---|---|
| 1.5B zero-shot | 32.3% | 36.8% |
| 1.5B SFT | 51.6% | 59.6% |
| 1.5B GRPO | 54.8% | 57.9% |
| 1.5B SFT → GRPO | 54.8% | 56.1% |

## Fresh EN by difficulty

| Model | easy (43) | medium (50) | hard (26) |
|---|---|---|---|
| 1.5B zero-shot | 55.8% | 30.0% | 7.7% |
| 1.5B SFT | 86.0% | 48.0% | 19.2% |
| 1.5B GRPO | 86.0% | 54.0% | 11.5% |
| 1.5B SFT → GRPO | 86.0% | 48.0% | 19.2% |

## BIRD dev by difficulty

| Model | simple (925) | moderate (464) | challenging (145) |
|---|---|---|---|
| 1.5B zero-shot | 31.9% | 15.3% | 14.5% |
| 1.5B SFT | 41.0% | 20.0% | 13.8% |
| 1.5B GRPO | 44.3% | 18.5% | 15.9% |
| 1.5B SFT → GRPO | 43.8% | 19.8% | 11.7% |

## How it was scored

- Greedy decoding, one query per question, at most 512 new tokens.
- Spider dev and Fresh EN: our scorer, which follows Spider's official script. BIRD dev: the rule of BIRD's official script.
- BIRD prompts include its hint, and may be up to 6,000 tokens long (1,500 elsewhere), because its schemas are larger.
- None of the models were trained on BIRD or on the fresh databases.
