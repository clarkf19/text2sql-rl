"""Turn the outcomes of every model on every test set into results/table.md (step 24).

Outcomes are lists with "correct", "wrong_rows" or "failed" per question, as written by ``src.evaluate --out``.
"""

import math

from src.rewards import CORRECT

MODELS = {
    "base": "1.5B zero-shot",
    "sft": "1.5B SFT",
    "grpo": "1.5B GRPO",
    "sft-grpo": "1.5B SFT → GRPO",
}
SETS = {"spider": "Spider dev", "bird": "BIRD dev", "fresh": "Fresh EN"}
PAIRS = [("grpo", "base"), ("grpo", "sft"), ("sft-grpo", "sft")]


def accuracy(outcomes: list[str]) -> float:
    return outcomes.count(CORRECT) / len(outcomes)


def compare(new: list[str], old: list[str]) -> tuple[int, int, float]:
    """(questions only new got right, questions only old got right, p-value of the exact McNemar test).

    The p-value is how often a split this uneven would happen by chance if the models were equally good.
    """
    if len(new) != len(old):
        raise ValueError("the two models must answer the same questions")
    won = sum(n == CORRECT != o for n, o in zip(new, old))
    lost = sum(o == CORRECT != n for n, o in zip(new, old))
    total = won + lost
    tail = sum(math.comb(total, k) for k in range(min(won, lost) + 1))
    return won, lost, min(1.0, 2 * tail / 2**total)


def group_accuracy(outcomes: list[str], examples: list[dict], key: str) -> dict[str, float]:
    """Accuracy per value of a question field, such as "difficulty" or "db_id"."""
    groups: dict[str, list[str]] = {}
    for outcome, ex in zip(outcomes, examples, strict=True):
        groups.setdefault(ex[key], []).append(outcome)
    return {name: accuracy(group) for name, group in groups.items()}


def _p(value: float) -> str:
    return "< 0.001" if value < 0.001 else f"{value:.3f}"


def make_table(outcomes: dict[str, dict[str, list[str]]], examples: dict[str, list[dict]], note: str = "") -> str:
    """The Markdown of results/table.md. outcomes[set][model] and examples[set] are in the same order."""
    out = ["# Results: execution accuracy", ""]
    if note:
        out += [note, ""]
    out += ["| Model | " + " | ".join(f"{SETS[s]} ({len(examples[s]):,})" for s in SETS) + " |",
            "|---|" + "---|" * len(SETS)]
    for model, name in MODELS.items():
        out.append(f"| {name} | " + " | ".join(f"{accuracy(outcomes[s][model]):.1%}" for s in SETS) + " |")

    out += ["", "## Are the differences real?", "",
            "Each line compares two models on the same questions. Above p = 0.05, the gap could easily be chance.", "",
            "| Test set | Comparison | Gap (points) | Only the first is right | Only the second is right | p |", "|---|---|---|---|---|---|"]
    for s in SETS:
        for new, old in PAIRS:
            won, lost, p = compare(outcomes[s][new], outcomes[s][old])
            gap = 100 * (won - lost) / len(examples[s])
            out.append(f"| {SETS[s]} | {MODELS[new]} vs {MODELS[old]} | {gap:+.1f} | {won} | {lost} | {_p(p)} |")

    for s, key, title in (("fresh", "db_id", "Fresh EN by database"), ("fresh", "difficulty", "Fresh EN by difficulty"),
                          ("bird", "difficulty", "BIRD dev by difficulty")):
        names = list(dict.fromkeys(ex[key] for ex in examples[s]))
        counts = {n: sum(ex[key] == n for ex in examples[s]) for n in names}
        out += ["", f"## {title}", "", "| Model | " + " | ".join(f"{n} ({counts[n]})" for n in names) + " |",
                "|---|" + "---|" * len(names)]
        for model, name in MODELS.items():
            by = group_accuracy(outcomes[s][model], examples[s], key)
            out.append(f"| {name} | " + " | ".join(f"{by[n]:.1%}" for n in names) + " |")

    out += ["", "## How it was scored", "",
            "- Greedy decoding, one query per question, at most 512 new tokens.",
            "- Spider dev and Fresh EN: our scorer, which follows Spider's official script. BIRD dev: the rule of BIRD's official script.",
            "- BIRD prompts include its hint, and may be up to 6,000 tokens long (1,500 elsewhere), because its schemas are larger.",
            "- None of the models were trained on BIRD or on the fresh databases."]
    return "\n".join(out) + "\n"
