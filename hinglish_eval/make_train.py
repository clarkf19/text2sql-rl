"""Make the Hinglish training questions (step 27). Run from the repo root, twice.

    python hinglish_eval/make_train.py

1. With data/train_filtered.json (step 18) in place, it picks 1,500 questions and writes data/to_translate.txt.
2. Translate each line into data/translated.txt, keeping the number and | at the start. Run it again: it checks that no
   line is missing and no number changed, writes data/train_hinglish.json and prints 150 line numbers to check by hand.

This is the script Yashvi ran for the Kaggle dataset yashviiidalal/spider-train-hinglish.
"""

import json
import os
import random
import re

read = lambda p: open(p, encoding="utf-8").read()
train = json.loads(read("data/train_filtered.json"))
picked = random.Random(27).sample(train, 1500)
if not os.path.exists("data/translated.txt"):
    with open("data/to_translate.txt", "w", encoding="utf-8") as f:
        for i, q in enumerate(picked, 1):
            f.write(f"{i}|{' '.join(q['question'].split())}\n")
    print("Now translate data/to_translate.txt into data/translated.txt")
else:
    hi = dict(l.split("|", 1) for l in read("data/translated.txt").splitlines() if "|" in l)
    nums = lambda s: sorted(re.findall(r"\d+", s))
    bad = [i for i, q in enumerate(picked, 1)
           if not hi.get(str(i), "").strip() or nums(hi[str(i)]) != nums(q["question"])]
    print("missing, or numbers changed:", bad)
    if not bad:
        out = [{**q, "question_en": q["question"], "question": hi[str(i)].strip()} for i, q in enumerate(picked, 1)]
        with open("data/train_hinglish.json", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)
        print("wrote data/train_hinglish.json:", len(out))
        print("read and check these:", sorted(random.Random(1).sample(range(1, 1501), 150)))
