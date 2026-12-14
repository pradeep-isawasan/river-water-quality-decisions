# Additional comparisons and historical examples

Run these checks only with authorised access to the study workbook. The checks use NumPy and openpyxl from the main study environment. They require the same workbook and results from a successful study run. The synthetic demonstration runs separately.

From the `study` directory, replace the example paths with private local paths. Set `--results` to the directory passed to the main workflow as `--output`. Choose a new directory for `--out` outside the main results and the software package.

```sh
python -B extensions/run.py --workbook "../../private-study/workbook.xlsx" --results "../../private-study/results" --out "../../private-study/extra"
```

The program checks the workbook and three result tables against the main run's manifest. It then fits the concentration models, reconstructs the recent-history scores and checks 744 simulated decisions. Leave Python assertions enabled. An existing output directory is never overwritten.

| Local file | What to inspect |
|---|---|
| `r12_analysis.json` | `opportunities` counts groups in which a choice was possible (Table S4). `reservations` varies the priority of future visits by up to 10% (Table S5). `matched` and `relaxed` compare the two ways of fixing review counts (Table S6). `timing` covers risk, release and compulsory reviews. |
| `case_analysis.json` | Matched review totals for the primary stations and the Muar and Langat examples (Figure 7 and Tables S11 and S12). The examples were selected after observing the outcomes. The code locates them by basin, eligible group size and the two review counts. |

**Keep both files private.** The second file uses letters for stations but contains actual sample dates and concentrations. These reports are generated locally and must stay outside the public release. The decision rules describe a simulation. They do not describe the data provider’s operating procedures.


## Follow the calculation

Begin in [run.py](run.py). The input fingerprints confirm that the workbook and the three result tables belong to the same study run. Then follow these two paths.

- In [sensitivity.py](sensitivity.py), start at `analyse_network()`. It changes the value assigned to future reviews, reruns the allocation and compares different ways of grouping the records. A multiplier of 1.00 recovers the original allocation. A multiplier of 1.10 raises the provisional score for later records by 10%. The score for an available record stays the same.
- In [cases.py](cases.py), start at `report()`. It rebuilds the primary decisions before looking up the two historical groups. The checks at the end compare calculated outcomes with the saved results. The observed outcomes never determine the original shortlists.

[Return to the study guide](../README.md)
