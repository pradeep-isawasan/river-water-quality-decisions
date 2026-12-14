# Additional comparisons and historical examples

Run these checks only with authorised access to the study workbook. The checks use NumPy and openpyxl from the main study environment. They require the same workbook and results from a successful study run. The synthetic demonstration runs separately.

From the `study` directory, replace the example paths with private local paths. Set `--results` to the directory passed to the main workflow as `--output`. Choose a new directory for `--out` outside the main results and the software package.

```sh
python -B extensions/run.py --workbook "../../private-study/workbook.xlsx" --results "../../private-study/results" --out "../../private-study/extra"
```

The program checks the workbook and three result tables against the main run's manifest. It then fits the concentration models, reconstructs the recent-history scores and checks 744 simulated decisions. Leave Python assertions enabled. An existing output directory is never overwritten.

| Local file | What to inspect |
|---|---|
| `r12_analysis.json` | `opportunities` reports the group counts and review places in Table S4. `reservations` varies the priority of future visits by up to 10% (Table S5). `matched` and `relaxed` compare two ways of fixing review counts (Table S6). `timing` covers risk, release and compulsory reviews. The filename is retained for compatibility with earlier runs. |
| `case_analysis.json` | Matched review totals and two historical examples selected after observing the outcomes. `cases.A.stations` and `cases.B.stations` give the lettered rows in Tables S11 and S12 and Figure 7. |

**Keep both reports private.** Only the authorised workflow uses the original monitoring records. The case tables show ranks, selections and outcome categories. The review rules are study simulations and do not describe the data provider’s operating procedures.

## Read the comparisons

- **Table S4.** Use `primary.opportunities`. A group offers a choice when the team can review some of its records but cannot review them all. The fraction `partial / groups` counts groups with a choice. The fraction `reviews_in_partial / reviews` counts the review places in those groups. Both denominators cover only records following a sample within both limits. `replaced_places` counts each substitution once when the ranking changes.
- **Figure 7 and Tables S11 and S12.** Find each group by its size and two independent allocations. The table gives each ranking the same two places. A smaller rank means higher priority. Scenario A shows the union of the two shortlists, with ranks calculated over the full group. Scenario B shows all eligible records. Compare `matched` with `independent` to see what changes when each rule sets its own review count.

## Test the case tables with fictional data

From the study directory, run `python -B extensions/test_cases.py -v` in the study environment. These tests use invented records to check that each table retains ranks in the full group, handles different allocations, excludes private fields and stops when the example is ambiguous. They require no workbook.

## Follow the calculation

Begin in [run.py](run.py). The input fingerprints confirm that the workbook and the three result tables belong to the same study run. Then follow these two paths.

- In [sensitivity.py](sensitivity.py), start at `analyse_network()`. It changes the value assigned to future reviews, reruns the allocation and compares different ways of grouping the records. A multiplier of 1.00 recovers the original allocation. A multiplier of 1.10 raises the provisional score for later records by 10%. The score for an available record stays the same.
- In [cases.py](cases.py), start at `report()`. It rebuilds the primary decisions before looking up the two historical groups. The checks at the end compare calculated outcomes with the saved results. The observed outcomes never determine the original shortlists.

[Return to the study guide](../README.md)
