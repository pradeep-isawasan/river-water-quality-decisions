# River water quality review decisions

Your team can review one station record today. Three stations are eligible. Would you choose the station with the most frequent recent high readings, or the one with the highest forecast risk?

[Try the three-station example](synthetic_demo/walkthrough.py) with fictional measurements. It prints the available scores, the two decisions and the next samples in that order. No research data or notebook software is needed.

This software accompanies *Evaluating the Decision Value of Machine Learning Predictions in River Water Quality Monitoring*. Version 1.0.1 · Pradeep Isawasan · [MIT licence](LICENSE).

## 1. Run your first example

Open the folder containing this README in VS Code. Choose **Terminal → New Terminal**. You should see `study` and `synthetic_demo` when you list the folder's contents. Use Python 3.13 for the demonstration.

On macOS or Linux, run these lines in order. The first two create and activate a local Python environment. The third installs the packages for the example.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r synthetic_demo/requirements.txt
python -B synthetic_demo/walkthrough.py
```

On Windows, use PowerShell.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r synthetic_demo/requirements.txt
.\.venv\Scripts\python.exe -B synthetic_demo/walkthrough.py
```

**What to look for.** Recent history gives one review to this group. Keep that number fixed. Reading down the history column selects `sim-d-002`. Reading down the forecast column selects `sim-d-017`. Only the first station has a newly high sample at the next visit. This example illustrates a comparison. One case cannot establish which method performs better overall.

## 2. Understand the decision

A **review** means selecting a station record for attention before its next sample. A sample is **high** if ammoniacal nitrogen exceeds 0.9 mg/L or suspended solids exceed 150 mg/L. A **transition** is a high sample immediately after one where both indicators were within those limits.

A score estimates risk. A shortlist also depends on how many places are available. The code asks two questions.

| Comparison | What changes? | What stays the same? |
|---|---|---|
| Independent schedules | Each method chooses when and where to spend its reviews and which records to select. | The annual number of reviews and basin coverage rules for the methods being compared. |
| Matched rankings | Each method puts the records in its preferred order. | The number selected on each decision date, in each basin, for each previous sample status. |

If a group gets zero reviews or every record is reviewed, changing the order cannot change the shortlist. Even when the lists differ, they may include the same number of transitions.

## 3. Explore more than one decision

In the same terminal, run the full fictional example and its eight tests. In PowerShell replace `python` with `.\.venv\Scripts\python.exe`.

```sh
python -B synthetic_demo/run_demo.py --out example
python -B -m unittest discover -s synthetic_demo -p 'test_*.py' -v
```

The demonstration creates 810 fictional visits at 27 stations. The tests should end with `OK`. The demonstration keeps existing results intact. For another run choose a new folder, such as `--out example_2`.

Open `example/opportunities.csv` and find the row for `development`, `2013` and `history`. Of 49 groups, 11 offered a choice. The rankings selected different lists in five groups and the transition count changed in one. These are **fictional results**. The [worked example](synthetic_demo/README.md) and [field guide](synthetic_demo/SCHEMA.md) explain how to check them.

## 4. Follow the Python code

Start with [walkthrough.py](synthetic_demo/walkthrough.py). Its `main()` function follows one decision. Then follow these functions in order. The links in the final column show where the corresponding research calculation lives.

| Question | Fictional example | Research workflow |
|---|---|---|
| How are consecutive visits paired? | [`make_pairs()`](synthetic_demo/prediction.py) | [`pairs()`](study/src/models.py) |
| What could the models know at the time? | [`fold()` and `score()`](synthetic_demo/prediction.py) | [`prepare()`, `tune()` and `score()`](study/src/models.py) |
| How are places assigned? | [`allocate()` and `replay()`](synthetic_demo/allocation.py) | [`alloc()`](study/src/primary/code/replay.py) and [`solve()`](study/src/models.py) |
| Did a different ranking change the result? | [`opportunities()`](synthetic_demo/comparisons.py) | [`rematch()`](study/src/primary/code/replay.py) and [`match()`](study/extensions/sensitivity.py) |

## Reproduce the paper with authorised data

The [study guide](study/README.md) explains the full study, the [additional analyses](study/extensions/README.md) and the [seven figures](study/figures/README.md). These use a separate implementation, the original 2021–2025 monitoring workbook and different review capacities. The eight demonstration tests cover the fictional example only.

Version 1.0.1 presents the sampling occasions in chronological order in Figure 5. Figure 7 and the two historical case tables use lettered stations, ranks, selections and outcomes. Table S4 counts both the groups that offered a choice and the review places in those groups. The prediction models and decision rules are unchanged.

The Department of Environment Malaysia (Jabatan Alam Sekitar, JAS) supplied the measurements. Reproducing the article requires separate authorisation to use the exact workbook. Keep that file and all empirical outputs outside the software folder. The study scripts include scientific thresholds, aggregate checks, study settings and file fingerprints. They exclude the workbook, station records, fitted models and empirical outputs.

The authors designed the simulated procedures, workloads and decision rules for research. They do not describe JAS operating practices or represent JAS findings. Selection in a simulation does not show that an officer detected or prevented pollution.

## Citation and reuse

The [citation file](CITATION.cff) identifies the creator, title, ORCID and version. When citing a published release, use its version DOI and publication year from Zenodo. Cite the article separately for the study findings. For a synthetic run, report the generator seed and number of resampling draws.

The MIT licence covers this software and included documentation. It grants no rights to the JAS data, third-party software or fonts.
