"""Turn the outcomes on the English and Hinglish test sets into results/table_hinglish.md (step 30).

Outcomes are lists with "correct", "wrong_rows" or "failed" per question, as written by ``src.evaluate --out``.
Every Hinglish question has the same "id" as its English original, so the two are compared question by question.
"""

from src.results_table import MODELS as STEP_24_MODELS
from src.results_table import _p, accuracy, compare

MODELS = {**STEP_24_MODELS, "grpo-hinglish": "1.5B GRPO + Hinglish"}
ENGLISH = {"spider_hi": "spider", "fresh_hi": "fresh"}  # Hinglish set -> the set with its English originals
NAMES = {"spider_hi": "Spider dev subset", "fresh_hi": "Fresh"}
PAIRS = [("grpo-hinglish", "grpo"), ("grpo", "sft"), ("grpo", "base"), ("grpo-hinglish", "base")]


def english_outcomes(outcomes: list[str], english: list[dict], hinglish: list[dict]) -> list[str]:
    """The outcomes on the English originals of the Hinglish questions, in the order of the Hinglish set."""
    by_id = {ex["id"]: (ex, outcome) for ex, outcome in zip(english, outcomes, strict=True)}
    found = []
    for question in hinglish:
        original, outcome = by_id[question["id"]]
        if (original["db_id"], original["query"]) != (question["db_id"], question["query"]):
            raise ValueError(f"id {question['id']} is a different question in the English set")
        found.append(outcome)
    return found


def _row(new: list[str], old: list[str]) -> str:
    won, lost, p = compare(new, old)
    return f"{100 * (won - lost) / len(new):+.1f} | {won} | {lost} | {_p(p)} |"


def make_table(outcomes: dict[str, dict[str, list[str]]], examples: dict[str, list[dict]], note: str = "") -> str:
    """The Markdown of results/table_hinglish.md. outcomes[set][model] and examples[set] are in the same order."""
    pairs = {}  # (Hinglish set, model) -> (outcomes in English, outcomes in Hinglish)
    for hi, en in ENGLISH.items():
        for model in MODELS:
            pairs[hi, model] = english_outcomes(outcomes[en][model], examples[en], examples[hi]), outcomes[hi][model]

    out = ["# Results on Hinglish questions: execution accuracy", ""]
    if note:
        out += [note, ""]
    out += ["The English and Hinglish columns hold the same questions.", "",
            "| Model | " + " | ".join(f"{NAMES[s]} ({len(examples[s])}), {lang}" for s in ENGLISH for lang in ("English", "Hinglish")) + " |",
            "|---|" + "---|" * 2 * len(ENGLISH)]
    for model, name in MODELS.items():
        out.append(f"| {name} | " + " | ".join(f"{accuracy(o):.1%}" for s in ENGLISH for o in pairs[s, model]) + " |")

    out += ["", "## What does Hinglish cost?", "",
            "The same model on the same questions, Hinglish minus English. Above p = 0.05, the gap could easily be chance.", "",
            "| Test set | Model | Gap (points) | Only Hinglish is right | Only English is right | p |", "|---|---|---|---|---|---|"]
    for s in ENGLISH:
        for model, name in MODELS.items():
            english, hinglish = pairs[s, model]
            out.append(f"| {NAMES[s]} | {name} | {_row(hinglish, english)}")

    out += ["", "## Which model is better?", "",
            "| Test set | Comparison | Gap (points) | Only the first is right | Only the second is right | p |", "|---|---|---|---|---|---|"]
    for s in ENGLISH:
        for i, lang in ((1, "Hinglish"), (0, "English")):
            for new, old in PAIRS:
                out.append(f"| {NAMES[s]}, {lang} | {MODELS[new]} vs {MODELS[old]} | {_row(pairs[s, new][i], pairs[s, old][i])}")

    out += ["", "## How it was scored", "",
            "- Greedy decoding, one query per question, at most 512 new tokens, prompts up to 1,500 tokens.",
            "- Our scorer, which follows Spider's official script.",
            "- Only the question is in Hinglish. The schema, the instructions and the correct SQL are the same as in English.",
            "- To compare models in English, use all of Spider dev in results/table.md, not this subset of 500.",
            "- One training run per model, so small gaps between models may not repeat."]
    return "\n".join(out) + "\n"
