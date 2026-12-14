# How to reproduce the river monitoring study

If you want to learn the method without the monitoring workbook, start with the [three-station walkthrough](../synthetic_demo/README.md). This folder reproduces the paper with the original data.

**Keep the workbook and all study outputs private.** Some results contain station identifiers, dates and individual readings. In the commands below, `private-study` sits beside the software folder. Always supply `--output` for the main study. Omitting it uses `study/results` inside the software folder. Git ignore rules do not protect files when you manually compress a directory.

## Follow one record through the code

A station has six sampling visits per year. Each review decision concerns the *next* visit. In the main simulation, results from the preceding visit become available after seven days. Reviews for a new year can start on 31 December of the preceding year.

1. **Build the history.** [`pairs()` in models.py](src/models.py) creates one row for two consecutive visits. It uses observations up to the earlier visit to build 35 predictors. The next sample supplies the outcome used for training or checking the predictions.
2. **Estimate risk.** Recent history gives more weight to recent high readings. Logistic regression estimates the probability that either indicator will exceed its limit. Two ridge regressions predict concentrations. Adding the two errors observed together at each of the 300 validation visits gives 300 possible pairs. The proportion with either indicator above its limit gives the forecast risk.
3. **Choose what to review.** [`alloc()` in replay.py](src/primary/code/replay.py) gives a record three times its risk score when the last sample was within both limits. This is a priority for ranking, so it can exceed one. [`solve()`](src/models.py) reserves places for later visits using historical rates and makes final choices only for the records available today. The main allocation reserves at least two reviews per basin per year.
4. **Compare the rankings.** [`rematch()`](src/primary/code/replay.py) keeps the number of reviews in each group fixed and changes the order of its records. A group shares a decision date, basin and previous high or within-limit status. This comparison helps explain what changed in the simulation.
5. **Check the next measurement.** A high sample exceeds 0.9 mg/L for ammoniacal nitrogen or 150 mg/L for suspended solids. If both readings were within the limits at the previous visit, the new high is a transition. The analysis counts how many transitions the selected records include.

### Read a row in `primary/tables/decisions.csv`

| Column | Meaning |
|---|---|
| `previous_date`, `release`, `target_date` | Previous sample, simulated decision date and next sample |
| `prior_high` | 1 if either indicator was high at the previous visit |
| `history_score`, `logit`, `ridge` | Recent-history score, direct probability and risk from the concentration forecasts |
| `history`, `priority`, `concentration` | Selection flags for those three rules. A 1 means the record was selected |
| `history__concentration` | The history rule sets the number of places in this group. The concentration forecasts rank its records |
| `high`, `new`, `other` | High next sample, high after a sample within limits, or high after an earlier high |

For example, if `history` is 1 and `history__concentration` is 0, the forecast ranking left this record out when given the same number of places. Check `new` to learn whether that particular record was a transition. Then check the replacement record before deciding whether the **count** changed.

## 1. Rebuild the study results

Run the commands in order from the `study` directory in a macOS or Linux terminal. If you are at the top of the software folder, run `cd study` first. Change the workbook path to your authorised copy. Run the driver once. It sets up the working folders and runs the component scripts in the required order.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B run.py --workbook "../../private-study/workbook.xlsx" --output "../../private-study/results"
```

The tested environment used CPython 3.13.13. Leave assertions enabled. They check the inputs, decision timing, fitted scores and review totals. The driver works on a temporary copy of the workbook. It compares results if the output directory already exists and never replaces the earlier results. A successful reference run prints `69 of 69 reference files matched` and confirms eight independent checks.

### What data does it expect?

The workbook has five annual sheets for 2021–2025 with 27 ordered fields each. The 6th, 10th, 16th and 18th columns describe station ID, sampling date, suspended solids and ammoniacal nitrogen. See `prepare_inputs()` in [run.py](run.py) for the full schema. The file fingerprint identifies the exact workbook. A reformatted copy will fail this check even if the measurements are unchanged.

| Period | Use |
|---|---|
| 2021–2022 | Build the initial training history |
| 2023 | Select model settings and record paired forecast errors |
| 2024–2025 | Refit each year using results available at the previous year-end. Simulate review decisions as earlier results become available |

The 50 primary stations have 300 visits and 60 review places per year. The 12 additional stations have 72 visits and 14 places per year. The additional stations supply their own histories but stay out of model fitting and model selection. Across both years the study checks 744 possible review decisions.

## 2. Repeat the additional comparisons

Keep the same environment and working directory. Use the output folder from step 1.

```sh
python -B extensions/run.py --workbook "../../private-study/workbook.xlsx" --results "../../private-study/results" --out "../../private-study/extra"
```

This step replays 744 decisions and generates the [additional comparisons and case studies](extensions/README.md). Keep both JSON files private. Table S4 distinguishes the fraction of groups with a choice from the fraction of reviews that fell in those groups. The filename `r12_analysis.json` is retained for compatibility with earlier runs.

## 3. Render the seven figures if needed

The optional renderer uses Python 3.12. Stay in the same directory. If the analysis environment is still active, run `deactivate` before creating the figure environment.

```sh
python3.12 -m venv .figures
. .figures/bin/activate
python -m pip install -r figures/requirements.txt
python -B figures/run.py --results "../../private-study/results" --out "../../private-study/figures"
```

The [figure guide](figures/README.md) explains font selection. This step generates seven pairs of PNG and SVG files. The five earlier diagnostic plots produced during step 1 have different numbering. Use step 3 for manuscript artwork.

## How to find each result

Paths below are relative to `results` unless labelled `extra`. The output files contain calculations behind the tables, without the Word layout or manuscript text.

| Question | Main output or code |
|---|---|
| What went into each prediction? | [Model inputs](src/models.py), training logic and `primary/tables/fold_scores.csv` |
| Did a high reading in the recent past matter? | `primary/recurrence/history_contrasts.csv` and `baseline_standardised.csv` in the same folder |
| How well did the scores predict transitions? | `primary/tables/score_diagnostics.csv`, `transfer/tables/scores.csv` and `capacity/tables/ranking_concordance.csv` |
| Which transitions and repeat highs did each shortlist include? | `primary/tables/policy_summary.csv`, `transfer/tables/coverage.csv` and both networks’ `decisions.csv` files |
| What if the number of places is fixed within each group? | `calendar/tables/matched_bounds.csv` and `capacity/tables/capacity_paired.csv` |
| How often was a choice possible? How sensitive were the findings? | Tables S4–S6 in `extra/r12_analysis.json`, under `opportunities`, `reservations`, `matched` and `relaxed` |
| How do timing, capacity and priorities affect the decisions? | `capacity/tables/` and `calendar/tables/` include schedule comparisons, indicator counts and relative values |
| Which records appeared in the two examples? | Figure 7 and Tables S11–S12 use `extra/case_analysis.json`. The two examples were selected retrospectively. Each shows the original ranks, selection decisions and transition outcomes. |

## What the checks establish

The driver runs a separate allocation check, independently refits the models for eight network, year and reporting-delay combinations and checks full-precision scores. Station resampling for the principal allocation comparisons uses 10,000 draws per network. The [reference file](expected.json) contains SHA-256 fingerprints of 64 CSV files and five diagnostic PNGs. The run also creates a manifest recording inputs, scripts, package versions and output hashes.

Comparisons are byte-for-byte checks against the tested environment. If they fail, inspect the filenames and versions. Changing numerical libraries or CSV formatting can affect hashes. Fonts and graphics backends can affect rendering. If only PNGs differ, repeat step 1 with `--allow-plot-differences` to record the deviations in the manifest while retaining every numerical check. Exact rendering used Arial and the Agg backend. No empirical data can be reconstructed from the synthetic example.
