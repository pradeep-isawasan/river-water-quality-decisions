"""Draw the calendar diagnostic from decision_calendar.csv.

The left panel shows how often the model orders comparable visits correctly relative to
history. The right panel compares transition counts under two schedules that fix each
group's workload for both rankings. This script produces the earlier diagnostic PNG and PDF.
The manuscript graphics have a separate rendering step.
"""

from pathlib import Path
import csv
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parents[1]
with (root / "tables/decision_calendar.csv").open() as f:
    rows = list(csv.DictReader(f))
out = root / "figures"
out.mkdir(exist_ok=True)
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9,
        "pdf.fonttype": 42,
        "text.color": "#15252d",
    }
)
fig = plt.figure(figsize=(6, 4.16))
dark = "#15252d"
color = "#006372"
alt = "#A54800"
fig.text(
    0.337,
    0.979,
    "A   Concordance difference",
    ha="center",
    va="top",
    fontsize=10,
    weight="bold",
)
fig.text(
    0.780, 0.979, "B   Change in transitions", ha="center", va="top", fontsize=10, weight="bold"
)
fig.text(0.337, 0.929, "Percentage points", ha="center", va="top", fontsize=9)
fig.legend(
    handles=[
        Line2D([], [], marker="o", markersize=5, lw=0, color=color, label="History slots"),
        Line2D(
            [],
            [],
            marker="s",
            markersize=5,
            mfc="white",
            lw=0,
            mec=alt,
            mew=1.2,
            label="Model slots",
        ),
    ],
    frameon=False,
    ncol=2,
    loc="upper center",
    bbox_to_anchor=(0.78, 0.952),
    columnspacing=1,
    handlelength=0.9,
    handletextpad=0.4,
    fontsize=9,
)
for g, (area, lab, lower) in enumerate(
    [("primary", "Primary network", 0.51), ("transfer", "Additional rivers", 0.105)]
):
    rr = [r for r in rows if r["network"] == area]
    assert len(rr) == 8 and rr[0]["calendar"] == "daily"
    fig.text(0.009, lower + 0.303, lab, va="bottom", weight="bold", fontsize=9.7)
    for c, (left, wid, lo, hi, ticks) in enumerate(
        [
            (0.148, 0.375, -10.5, 10.5, [-10, -5, 0, 5, 10]),
            (0.585, 0.39, -3.55, 2.55, [-3, -2, -1, 0, 1, 2]),
        ]
    ):
        ax = fig.add_axes([left, lower, wid, 0.295])
        ax.set(xlim=(lo, hi), ylim=(7.55, -0.55), yticks=range(8), xticks=ticks)
        ax.set_yticklabels(["Daily"] + [r["calendar"][:3] for r in rr[1:]])
        ax.set_xticklabels([str(t) if t == 0 else f"{t:+}".replace("-", "−") for t in ticks])
        ax.tick_params(
            length=0,
            pad=2,
            labelsize=8.6,
            colors=dark,
            labelleft=(c == 0),
            labelbottom=(g == 1),
        )
        ax.spines[:].set_visible(False)
        ax.axhspan(-0.5, 0.5, color="#e5eff2", lw=0, zorder=-2)
        for x in ticks:
            ax.axvline(
                x, lw=1 if not x else 0.6, color=("#738892" if not x else "#d9e2e5"), zorder=-1
            )
        for i, r in enumerate(rr):
            if c == 0:
                # A difference of 0.01 is one percentage point.
                val = float(r["gap"]) * 100
                ax.barh(i, val, height=0.47, color=color)
                if not val:
                    ax.plot(0, i, "o", ms=3, color=color)
            else:
                # Each marker uses a different source for the group sizes. Both show model
                # minus history, so a positive value means the model flagged more transitions.
                h, m = [int(r[k + "_slots_delta"]) for k in ("history", "concentration")]
                if h != m:
                    ax.hlines(i, min(h, m), max(h, m), color="#94a7ae", lw=0.9)
                ax.plot(
                    m, i, "s", mfc="white", mec=alt, mew=1.1, ms=6 if h == m else 5, zorder=3
                )
                ax.plot(h, i, "o", mfc=color, mec=color, ms=2.7 if h == m else 4.5, zorder=4)
fig.text(0.337, 0.012, "Model minus history", ha="center", va="bottom", fontsize=9)
fig.text(0.780, 0.012, "Model minus history", ha="center", va="bottom", fontsize=9)
fig.savefig(out / "fig5_calendar.png", dpi=600)
fig.savefig(out / "fig5_calendar.pdf", metadata={"CreationDate": None, "ModDate": None})
plt.close(fig)
