"""Check the Hinglish test questions against the English ones before they are frozen (step 26).

    python -m hinglish_eval.check_hinglish                    # checks fresh.json against fresh_eval/questions.json
    python -m hinglish_eval.check_hinglish --show 1 20        # also prints ids 1 to 20, English above Hinglish

It fails if an id, database or SQL query differs from the English set, if the text isn't plain English letters, or if
a number or a value used in the SQL was changed. It can't tell whether a translation means the same: a person must.
It also counts how many drafts a person changed, for the write-up.
"""

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
TRANSLATED = {"win"}  # SQL values that are ordinary words in the question, not names to copy
LITERAL = re.compile(r"'((?:[^']|'')*)'|\"([^\"]*)\"")


def problems(english: dict, hinglish: dict) -> list[str]:
    """What is wrong with one translated question, compared with its English original."""
    found = [f"{k} differs from the English set" for k in ("db_id", "query") if english[k] != hinglish[k]]
    en, hi = english["question"], hinglish["question"]
    if hinglish["question_en"] != en:
        found.append("question_en differs from the English set")
    if not hi.strip() or hi.strip() == en.strip():
        found.append("not translated")
    if not hi.isascii():
        found.append("has characters outside plain English letters")
    if sorted(NUMBER.findall(en)) != sorted(NUMBER.findall(hi)):
        found.append(f"numbers changed: {NUMBER.findall(en)} -> {NUMBER.findall(hi)}")
    for a, b in LITERAL.findall(english["query"]):
        value = (a or b).replace("''", "'").strip("% ")
        if value in TRANSLATED:
            continue
        if value and value.lower() in en.lower() and value.lower() not in hi.lower():
            found.append(f"value {value!r} from the SQL is missing")
    return found


def compare(english: list[dict], hinglish: list[dict]) -> dict:
    """Problems per id. The Hinglish set must have the same questions in the same order."""
    if [q["id"] for q in english] != [q["id"] for q in hinglish]:
        return {"all": ["ids or their order differ from the English set"]}
    return {e["id"]: p for e, h in zip(english, hinglish) if (p := problems(e, h))}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--english", default=HERE.parent / "fresh_eval" / "questions.json")
    parser.add_argument("--hinglish", default=HERE / "fresh.json")
    parser.add_argument("--show", nargs=2, type=int, metavar=("FIRST", "LAST"), help="print these ids")
    args = parser.parse_args()
    english, hinglish = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (args.english, args.hinglish))

    if args.show:
        for q in hinglish:
            if args.show[0] <= q["id"] <= args.show[1]:
                print(f"{q['id']:>4}  EN  {q['question_en']}\n      HI  {q['question']}\n")
    bad = compare(english, hinglish)
    for i, found in bad.items():
        print(f"FAIL {i}: " + "; ".join(found))
    changed = sum(q["question"] != q["draft"] for q in hinglish)
    print(f"{len(hinglish)} questions | {changed} drafts changed by a person")
    print(f"{len(bad)} PROBLEMS" if bad else "ALL CHECKS PASSED")
    raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()
