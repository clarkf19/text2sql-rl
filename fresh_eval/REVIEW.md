# Checking the fresh test questions (step 20)

`questions.json` holds 103 draft questions: 52 for `ipl_cricket` and 51 for `train_bookings`, each with its correct SQL.
An LLM (Claude) drafted them, and every query passes `check_questions.py`. **Both partners have since checked them** and added 16 more,
and the set was frozen on 19 December 2026 (see `README.md`). This page is the guide we used. A wrong answer in a frozen test set quietly spoils every score after it, so this check is the step that matters.

Split the work: one partner checks `ipl_cricket` (ids 1–52), the other checks `train_bookings` (ids 53–103).
Write down who checked which database in the pull request.

## How to check

1. Read the notes for your database in `README.md` first.
2. Print every question with its SQL and answer:

       python -m fresh_eval.check_questions --show-all > answers.txt

3. For each question, ask:
   - **Does the SQL answer exactly this question?** Check the filters, joins and what is counted. "How many matches
     did X play" and "how many matches did X win" need different SQL.
   - **Does the question have one right answer?** If a careful person could read it two ways, reword it. Check:
     cancelled bookings, ties and no results, two stations in Mumbai, renamed teams.
   - **Does the answer look right?** Spot-check a few against what you know or a quick query of your own.
   - **Does the question name the columns to return?** The scorer compares whole rows, so "give the name and the
     total" must match the SQL's two columns.
4. Fix a question by editing its `question` or `query` in `questions.json`, or delete it if it can't be saved.
   Keep `id`s as they are; gaps are fine.
5. Add 5–10 questions of your own, the kind a real user of the database would ask. Give each a new `id` and a
   `difficulty`: `easy` (one table), `medium` (joins or aggregates) or `hard` (nested or multi-step).
6. Run `python -m fresh_eval.check_questions` again. It must end with `ALL CHECKS PASSED`.

## Rules the checker enforces

The checker runs each query the way the scorer does, so:
- **No `DISTINCT`.** The scorer deletes the word, even inside `count(DISTINCT x)`. Use
  `SELECT count(*) FROM (SELECT x FROM t GROUP BY x)` instead.
- **No empty answers, and no answers that are only 0 or NULL.**
- **No ties under `ORDER BY ... LIMIT`.** If two rows tie for first place, "which X has the most Y" has two right
  answers. Use a `HAVING count(*) = (SELECT max(...))` query that returns all of them, or change the question.
- **At most 50 rows.**
- **Decimals:** ask for "rounded to 2 decimal places" and use `ROUND(x, 2)`.

## After both databases are checked

Step 22 freezes the file with the git tag `fresh-eval-v1`. After that, nobody edits it or tunes anything on it.
