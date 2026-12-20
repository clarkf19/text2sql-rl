# Hinglish test questions (step 26)

`fresh.json` holds Hinglish versions of the 119 questions in `fresh_eval/questions.json`, with the same ids, databases and
SQL. An LLM (Claude) drafted them. **No person has checked them yet**, and the set is not frozen.

Each question has `question` (the Hinglish text the models will see), `draft` (the first version, kept to count fixes) and
`question_en` (the English original).

## How to check

Every question needs a person to read it.

1. Print a batch, English above Hinglish (ids are 1–103, 201–210 and 301–306):

       python -m hinglish_eval.check_hinglish --show 1 20

2. For each question, ask:
   - **Does it mean exactly the same?** Watch "at least" (kam se kam), "more than" (se zyada), and whether cancelled bookings,
     ties and no results count.
   - **Does it ask for the same columns, in the same order?** The scorer compares whole rows.
   - **Would someone really type it this way?** Romanized Hinglish only. Everyday English words (match, booking, total) are fine.
   - **Are names and values unchanged?** Team, player, station and city names stay as they are in the database.
3. Fix a question by editing `question` only. Leave `draft`, `question_en`, `query` and `id` alone.
4. Run `python -m hinglish_eval.check_hinglish`. It must end with `ALL CHECKS PASSED`. It also prints how many drafts were
   changed, which goes in the write-up.
5. Say in the pull request who checked which ids.

**Never edit `fresh_eval/questions.json`.** It is frozen. If an English question looks wrong, write it down and tell the other
partner.

## Still to do before freezing

The 500-question Spider dev subset. After both sets are checked and merged, freeze them with the tag `hinglish-eval-v1`.
