# Reproduce Figures 1 to 7

These optional scripts read the private output of the full study workflow. Run the analysis first with the authorised workbook. The synthetic demonstration uses a different design and cannot reproduce the paper's figures.

1. Start in the `study` directory. Activate a separate Python environment for the figures if needed. The renderer was tested with Python 3.12.16 and the versions in `figures/requirements.txt`.
2. Replace the example paths below. Point `--results` to the directory that contains `primary`, `transfer`, `calendar` and `capacity`. Choose a new, private output directory outside the results and software folders.
3. Run both commands with Python assertions enabled.

```sh
python -m pip install -r figures/requirements.txt
python -B figures/run.py --results "../../private-study/results" --out "../../private-study/figures"
```

The script checks the plotting tables against the underlying decisions and writes seven 600 dpi PNG files and seven editable SVG files.

- Figure 5 groups transitions by sampling date within each river. Each column shows one occasion with at least one transition. The numbers show their order in time, starting at one for each river. Only those numbers appear in the figure and its SVG labels.
- Figure 7 uses two historical examples selected after the outcomes were known. Each method ranks the entire eligible group and selects its top two records. Scenario A shows only the stations selected by either method. Scenario B shows every candidate. Positions reflect the full rankings even when some stations are hidden. Letter labels, selection marks and outcome categories replace station identifiers, scores and measurements.

**Keep generated figures private pending disclosure review.** Figure 5 retains river names and the number of transitions on each occasion. The two examples in Figure 7 omit dates and locations. The code archive contains no rendered figures or font files.

## Fonts

The renderer looks for Arial in ReportLab’s font search directories. To use a specific local copy, append `--fonts "font-directory"`. The directory must contain `Arial.ttf` and `Arial Bold.ttf`, or `arial.ttf` and `arialbd.ttf`.

If Arial is unavailable, the renderer automatically uses standard Helvetica. Append `--helvetica` to select it explicitly. Typeface changes can alter pixel values and text placement. SVG viewers also use the fonts available on the viewing system.

## Follow the code

Start with [run.py](run.py). It compares the numbers read from summary tables with a [separate calculation](check_plot_data.py) from the saved decisions. If they disagree, it stops before drawing. Three scripts then create the figures.

| Figure | Where to look |
|---|---|
| 1 | [workflow.py](workflow.py) verifies how many stations, visits and reviews the design diagram should show. |
| 2–6 | [charts.py](charts.py) collects the display values in `aggregate()`. The `PLOTS` list maps the figure numbers to drawing functions. |
| 7 | [examples.py](examples.py) reconstructs the two groups of stations and shows which records the methods chose. |

The renderer checks that all 14 files exist before moving the new directory into place. [Return to the study guide](../README.md).
