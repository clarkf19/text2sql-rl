# Error analysis: Qwen2.5-Coder-1.5B-Instruct (zero-shot, Spider dev)

Execution accuracy 0.528 (about 546 of 1034 questions). The 20 examples below were sampled at random
from questions the model got wrong (17 with seed 0, 3 more with seed 1, because 3 of the first sample
were only column-order differences that the official scorer counts as correct) and labelled by hand.
In a rough check, about 25% of all 1.5B queries (262 of 1034) fail to execute, mostly with `no such column`.

| # | DB | Question (short) | Error type | What went wrong |
|---|----|------------------|------------|-----------------|
| 161 | car_1 | Countries with more than 2 car makers | Wrong table / JOIN | Joined `continents` instead of `countries`; returned 0 rows |
| 165 | car_1 | Model with largest horsepower (4 cylinders) | Wrong table / column | Joined `model_list` instead of `car_names`; `T1.Model` doesn't exist on `cars_data` |
| 252 | flight_2 | Flights leaving Aberdeen | Alias mix-up | Selected `T2.FlightNo`, but `FlightNo` is in `flights` (T1), not `airports` |
| 253 | flight_2 | Flights arriving at Aberdeen | Alias mix-up + wrong column | Same alias mistake, and joined on `SourceAirport` instead of `DestAirport` |
| 448 | wta_1 | Players who won in both 2013 and 2016 | Wrong set logic | `IN (2013, 2016)` returns winners of either year; needs INTERSECT. Also returned two name columns |
| 505 | battle_death | Battles with no ships lost in English Channel | Wrong negation | Used `JOIN ... AND T2.id IS NULL`, which is always empty; needs EXCEPT / NOT IN |
| 529 | student_transcripts | Semester with most registrations | Alias mix-up + wrong table | Joined `Students` instead of `Semesters`, then asked `Student_Enrolment` for `semester_name` |
| 559 | student_transcripts | Permanent address differs from current | Hallucinated columns / over-complicated | Joined `Addresses` and used `T1.line_1` etc. (not in `Students`); only needed `current_address_id != permanent_address_id` |
| 601 | tvshow | Package option of channel "Sky Radio" | Unneeded JOIN | Joined `TV_series`; `series_name` is a column of `TV_Channel` |
| 612 | tvshow | Titles of cartoons on channel "Sky Radio" | Alias mix-up | Swapped aliases, so `T2.Title` pointed at `TV_Channel` |
| 721 | world_1 | Asian country with lowest life expectancy | Wrong table | Took `LifeExpectancy` from `countrylanguage`; it is in `country` |
| 766 | world_1 | People living in nations not using English | Wrong negation | Row-level `Language != 'English'` instead of excluding whole countries (NOT IN) |
| 819 | world_1 | Countries where Spanish is predominant | Extra condition / misread question | Added `IsOfficial = 'T'` and no GROUP BY; gold groups by `CountryCode` and also returns `max(Percentage)` |
| 955 | dog_kennels | Dogs of the rarest breed + treatment dates | Extra JOIN / ORDER BY | Added a `Breeds` join and an extra ORDER BY instead of using `breed_code` |
| 970 | dog_kennels | Professionals in a city containing 'West' | Unneeded JOIN / hallucinated column | Joined `Owners` via a non-existent `owner_id`; `city` is already in `professionals` |
| 1018 | singer | Song titles and singer names | Alias mix-up | `FROM song AS T1 JOIN singer AS T2`, then `T2.Title` (`Title` is in `song`) |
| 1033 | real_estate_properties | Houses, or apartments with more than 1 room | Invalid SQL / wrong logic | `HAVING` without GROUP BY; the `room_count > 1` condition should apply only to apartments |
| 132 | car_1 | Largest horsepower for 3-cylinder models, and the make | Wrong table / hallucinated column | Joined `model_list` and used `T2.Cylinders`, which doesn't exist there; gold joins `car_names` to `cars_data` |
| 621 | tvshow | Weekly rank of series with a given episode | Unneeded JOIN / wrong table | Joined `TV_Channel` and took `Weekly_Rank` from it; the column is in `TV_series`, no join needed |
| 926 | dog_kennels | First names of professionals or owners not used as dog names | Wrong set logic | Did `Professionals EXCEPT Owners` instead of combining both and excluding `Dogs.name`; missed the UNION and the third table |

## Most common mistakes

The categories overlap (one query can have two problems), so the counts don't add up to 20.

1. **Column from the wrong table, or swapped aliases: about 11 of 20** (#165, #252, #253, #529, #559, #612,
   #721, #970, #1018, #132, #621). The model builds a plausible JOIN but then references a column that
   lives in a different table, so SQLite returns `no such column` and the query doesn't run at all.
   This is the biggest loss, and it happens even on simple 2-table questions.
2. **Unneeded or wrong JOINs: 7 of 20** (#161, #165, #601, #955, #970, #621, #132). The answer sits in one
   table, but the model joins another (`TV_series`, `Owners`, `Breeds`, `continents`, `model_list`).
3. **Set logic and negation: 5 of 20** (#448, #505, #766, #926, #1033). "Both X and Y", "not used as" and
   "no ..." need INTERSECT, EXCEPT, UNION or NOT IN. The model uses `IN`, `!=` or `IS NULL`, which
   gives a different answer.

## What GRPO should fix

An execution-based reward gives 0 to every query that fails to run, which covers the largest group (1)
directly. Set-logic errors (3) are different: those queries run and return a wrong result, so the reward
there only comes from matching the gold result.
