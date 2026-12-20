"""Check the Hinglish test questions against the English ones before they are frozen (step 26).

    python -m hinglish_eval.check_hinglish                    # checks fresh.json against fresh_eval/questions.json
    python -m hinglish_eval.check_hinglish --show 1 20        # also prints ids 1 to 20, English above Hinglish
    python -m hinglish_eval.check_hinglish --spider           # checks spider_dev_500.json instead

For the Spider set, an id is the question's position in Spider's dev.json, counted from 0. If you have that file, add
`--english <spider>/dev.json` to compare with it; without it, only the copies inside spider_dev_500.json are compared.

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


def pick(english: list[dict], hinglish: list[dict]) -> list[dict]:
    """Spider's dev.json has no ids: use each question's position, and keep the ones in the Hinglish set."""
    if "id" in english[0]:
        return english
    return [{**english[q["id"]], "id": q["id"]} for q in hinglish]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spider", action="store_true", help="check the Spider dev subset, not the fresh set")
    parser.add_argument("--english", help="the English questions; default: the frozen fresh set")
    parser.add_argument("--show", nargs=2, type=int, metavar=("FIRST", "LAST"), help="print these ids")
    args = parser.parse_args()
    hinglish = json.loads((HERE / ("spider_dev_500.json" if args.spider else "fresh.json")).read_text(encoding="utf-8"))
    if args.spider and not args.english:
        english = [{**q, "question": q["question_en"]} for q in hinglish]
    else:
        path = Path(args.english or HERE.parent / "fresh_eval" / "questions.json")
        english = pick(json.loads(path.read_text(encoding="utf-8")), hinglish)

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
