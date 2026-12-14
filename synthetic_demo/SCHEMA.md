# How to read the demonstration files

[Return to the worked example](README.md)

## From a sample to a decision

The generator creates **810 fictional visits** at 27 stations. Each station has 30 visits. Its first sample starts its history, leaving 29 pairs of consecutive visits per station and **783 pairs** in all. A pair links what was known after one visit to what happened at the next.

| Period | How the code uses the data |
|---|---|
| 2010–2011 | Train the first models using development stations |
| 2012 | Choose the logistic setting by mean squared probability error and the two ridge penalties by mean squared error on the log scale. Keep the two forecast errors from each visit together |
| 2013–2014 | Refit annually on development results available by the preceding 31 December. Score 162 visits per year across both networks |

For each pair, the model uses 35 predictors from the station's history plus one indicator per development station. Transfer stations supply their own histories. Their indicator columns are all zero, and their data stay out of training, standardisation and model selection.

## Generated measurements

Each row of `synthetic_visits.csv` represents a sample. The generator gives each station a baseline, carries part of its previous variation forward and lets stations in a basin share a weather effect. It reads no external records.

| Field | Meaning |
|---|---|
| `network` | `development` or `transfer` |
| `station` | Fictional identifier belonging to one network and one basin |
| `basin` | Group used for minimum review coverage and station resampling |
| `date` | Sampling date in YYYY-MM-DD format, unique within a station |
| `nh3_n_mg_l` | Ammoniacal nitrogen in mg/L |
| `ss_mg_l` | Suspended solids in mg/L |
| `do_mg_l` | Dissolved oxygen in mg/L |
| `bod_mg_l` | Biochemical oxygen demand in mg/L |
| `cod_mg_l` | Chemical oxygen demand in mg/L |
| `ph` | pH, dimensionless |

Measurements must be finite and nonnegative. A value such as `<0.08` means the laboratory reports only an upper limit. The code uses half that value, 0.04, and records a flag. It rejects limits that could hide a high result.

## How to trace a record

Join `scores.csv` and `choices.csv` on `network`, `year`, `station` and `visit`. Each of the 324 test visits has one score row and eight choice rows, one per calendar. Select a single calendar before counting reviews.

| Field | What it tells you |
|---|---|
| `previous`, `release` | The earlier sample date and the first date its score can be used. Release occurs seven days after sampling or at the annual opening on the preceding 31 December, whichever comes later |
| `day`, `target` | The review decision date and the next sample date. Daily decisions occur on release. Weekly decisions wait for the chosen weekday, keeping the score fixed. All calendars honour the annual opening. Every decision precedes sampling |
| `prior_high`, `high` | Whether the previous or next sample exceeded 0.9 mg/L of ammoniacal nitrogen or 150 mg/L of suspended solids. Equality counts as within limits |
| `transition` | 1 when `prior_high = 0` and `high = 1`. The code checks the next measurements (`nh`, `ss`) only when evaluating a choice |
| `history`, `logistic`, `concentration` | Recent high rate, direct probability and risk derived from concentration forecasts |
| `base_high`, `base_transition` | Station rates for reserving future reviews. Each rate includes the equivalent of four extra observations at its network's historical average |
| `pick_<rule>` | 1 if the rule selected this record independently |
| `<allocation>__<ranking>` | 1 if the ranking selected the record using the number of places assigned by the allocation |

The three main rules triple the score after a result within limits. For future records, they use `base_high + 2 × base_transition`. The `equal` rule uses unweighted logistic risk and `base_high`. The `waiting` rule gives future records priority over all current ones. All rules meet the same annual review counts and basin minimums.

## Summary files

| File | What to look for |
|---|---|
| `prediction.csv` | Prediction accuracy after samples within limits. Higher ROC area and average precision indicate better ranking. Lower Brier scores indicate smaller probability errors |
| `independent.csv` | Annual reviews, distinct stations, transitions and all highs for each network, calendar and rule |
| `matched.csv` | Outcomes after holding review counts fixed by day, basin and previous status. Includes the lowest and highest possible counts and the mean under random selection |
| `opportunities.csv` | Groups after a result within limits. `none`, `full` and `partial` count groups with zero, all or some records reviewed. `mixed_partial` counts partial groups containing both outcomes. Compare `different_lists` with `different_counts` |
| `reservations.csv` | Daily results after multiplying the provisional scores for future records. A multiplier of 1.05 raises them by 5%. A value of 1 reproduces the original choices |
| `matching.csv` | Daily results with counts fixed by day, basin and previous status (`date_basin_status`) or by day and basin alone (`date_basin`). The latter keeps triple priority after a result within limits |
| `draws.csv` | Transition counts for concentration forecasts minus recent history, summed over both years. Each draw resamples stations within basins with replacement, holds forecasts fixed and repeats daily selection |
| `intervals.csv` | The 2.5th and 97.5th percentiles of those differences for independent selections and each fixed allocation |
| `run.json` | Input and pair counts, selected model settings and resamples per network |
