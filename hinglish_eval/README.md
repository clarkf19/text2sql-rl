# Hinglish test questions (step 26)

| File | Questions | English source |
|---|---|---|
| `fresh.json` | 119 | `fresh_eval/questions.json`, same ids |
| `spider_dev_500.json` | 500 | Spider 1.0 `dev.json`; `id` is the position in that file, counted from 0 |

**Source and licence:** `spider_dev_500.json` comes from [Spider](https://yale-lily.github.io/spider) (Yu et al., 2018), under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We changed it: 500
of its dev questions are translated into Hinglish. The file is shared under the same licence; keep this notice with it.

The databases and SQL are the same as in English. An LLM (Claude) drafted both files. Clark and Yashvi read all 119
questions in `fresh.json` on 24 December 2026 and changed 4 (ids 17, 22, 86 and 96). In
`spider_dev_500.json`, 5 drafts were changed on 27 December 2026 (ids 397, 537, 947, 1011 and 1027): Claude suggested the new wording and
Clark agreed. On the same day Clark confirmed that both had read the other 495 and
found nothing to change. **Frozen since 27 December 2026** (tag `hinglish-eval-v1`): never edit either file, and never train or tune on them. The 500 were picked with `sorted(random.Random(26).sample(range(1034), 500))`.

Each question has `question` (the Hinglish text the models will see), `draft` (the first version, kept to count fixes) and
`question_en` (the English original).

## How they were checked

Every question needs a person to read it.

1. Print a batch, English above Hinglish (ids are 1–103, 201–210 and 301–306):

       python -m hinglish_eval.check_hinglish --show 1 20
       python -m hinglish_eval.check_hinglish --spider --show 0 50

2. For each question, ask:
   - **Does it mean exactly the same?** Watch "at least" (kam se kam), "more than" (se zyada), and whether cancelled bookings,
     ties and no results count.
   - **Does it ask for the same columns, in the same order?** The scorer compares whole rows.
   - **Would someone really type it this way?** Romanized Hinglish only. Everyday English words (match, booking, total) are fine.
   - **Are names and values unchanged?** Team, player, station and city names stay as they are in the database.
3. Fix a question by editing `question` only. Leave `draft`, `question_en`, `query` and `id` alone.
4. Run `python -m hinglish_eval.check_hinglish`, and again with `--spider`. Both must end with `ALL CHECKS PASSED`. It also prints how many drafts were
   changed, which goes in the write-up.
5. Say in the pull request who checked which ids.

**Never edit `fresh_eval/questions.json`.** It is frozen. If an English question looks wrong, write it down and tell the other
partner.

**Spider's own English has odd questions**, such as id 642 ("tv channels that have more than 2 TV channels") and id 1032 ("belonging
to that code"). Keep them odd: fixing the meaning would make the Hinglish score unfair to compare with the English one.

## Freezing

Both files are frozen with the tag `hinglish-eval-v1`. To check that nothing changed, run
`git diff hinglish-eval-v1 -- hinglish_eval/fresh.json hinglish_eval/spider_dev_500.json`; it should print nothing.
