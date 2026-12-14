"""Plot when the annual total made reviews compulsory on the additional rivers.

Read the selected visits from timing_decisions.csv and show the six visit rounds over both
years. Each panel represents a different selection rule. The PNG and PDF are diagnostic
plots. Use the separate figure renderer for the manuscript artwork.
"""

from pathlib import Path
import csv
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mp

root = Path(__file__).resolve().parents[1]
out = root / "figures"
out.mkdir(exist_ok=True)
with (root / "tables" / "timing_decisions.csv").open() as f:
    chosen = [
        r
        for r in csv.DictReader(f)
        if r["network"] == "transfer" and r["schedule"] == "annual" and int(r["selected"])
    ]
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9,
        "pdf.fonttype": 42,
        "text.color": "#162831",
    }
)
fig, axes = plt.subplots(1, 3, figsize=(6, 2.55))
fig.subplots_adjust(left=0.07, right=0.983, bottom=0.21, top=0.74, wspace=0.23)
colors = ["#006372", "#A54800"]
for i, (ax, (key, name)) in enumerate(
    zip(
        axes,
        [("history", "History"), ("concentration", "Concentrations"), ("waiting", "Waiting")],
    )
):
    data = [r for r in chosen if r["policy"] == key]
    assert len(data) == 28
    ax.set_title(name, fontsize=10.5, weight="bold", pad=6)
    ax.set_xlim(0, 29)
    ax.set_ylim(6.5, 0.5)
    ax.set_xticks([0, 8, 16, 24])
    ax.set_yticks(range(1, 7))
    ax.tick_params(axis="both", length=0, labelsize=8.5, colors="#34464e", pad=3)
    ax.tick_params(axis="y", labelleft=not i)
    if not i:
        ax.set_ylabel("Visit round", labelpad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce3e5", linewidth=0.6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for j in range(1, 7):
        files = [r for r in data if int(r["round"]) == j]
        total = len(files)
        # When the number of reviews left equals the number of pending visits, every visit
        # must be taken. This panel counts that annual constraint alone.
        compulsory = sum(int(r["annual_forced"]) for r in files)
        free = total - compulsory
        ax.barh(j, free, height=0.68, color=colors[0])
        ax.barh(j, compulsory, left=free, height=0.68, color=colors[1])
        if total:
            ax.text(total + 0.65, j, str(total), ha="left", va="center", fontsize=8.5)
fig.text(0.53, 0.025, "Reviews over two years", ha="center", fontsize=9.5)
fig.legend(
    handles=[
        mp.Patch(color=c, label=s)
        for c, s in zip(
            colors,
            ["Before the annual total became binding", "Compulsory to fill the annual total"],
        )
    ],
    frameon=False,
    fontsize=9,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.017),
    ncol=2,
    handlelength=1.2,
    handletextpad=0.5,
    columnspacing=1.4,
)
fig.savefig(out / "fig4_timing.png", dpi=600)
fig.savefig(out / "fig4_timing.pdf", metadata={"CreationDate": None, "ModDate": None})
plt.close(fig)
