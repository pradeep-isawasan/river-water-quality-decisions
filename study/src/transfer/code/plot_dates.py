"""Plot which shortlists included each transition on the additional rivers.

Read the private decisions table. Each marker represents one transition at a station.
Stacked markers share a river and sampling date. Separate sampling dates are evenly spaced
so the graphic shows counts and overlap without encoding elapsed time.
"""

from collections import Counter, defaultdict
from pathlib import Path
from datetime import date
import csv
import tempfile
import os

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "water_quality_mpl"))
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
INK = "#172730"
TEAL = "#006372"
OCHRE = "#A54800"
KEYS = [(1, 1), (1, 0), (0, 1), (0, 0)]
LEGEND = ["Both", "History only", "Concentration only", "Neither"]
MARKERS = ["s", "o", "^", "x"]
COLORS = [INK, TEAL, OCHRE, "#586471"]
FONT = next(
    f
    for f in ("Arial", "Liberation Sans", "DejaVu Sans")
    if f in {n.name for n in fontManager.ttflist}
)


def transitions():
    """Group selection flags by river and sample date after checking the review totals."""
    with (ROOT / "tables" / "decisions.csv").open(encoding="utf-8-sig", newline="") as fp:
        data = list(csv.DictReader(fp))
    groups = defaultdict(list)
    for year in ["2024", "2025"]:
        rows = [r for r in data if r["year"] == year]
        for method in ["history", "concentration"]:
            assert len(rows) == 72 and sum(int(r[method]) for r in rows) == 14
    for r in data:
        if int(r["new"]):
            assert int(r["high"]) and not int(r["prior_high"])
            key = (r["river"], date.fromisoformat(r["target_date"]))
            groups[key].append((int(r["history"]), int(r["concentration"])))
    assert sum(map(len, groups.values())) == 23 and len(groups) == 16
    assert max(map(len, groups.values())) == 5
    assert sum(len(v) == 5 for v in groups.values()) == 1
    return groups


def plot():
    """Draw both rivers and save the PNG diagnostic in the transfer figures folder."""
    groups = transitions()
    freq = Counter(k for group in groups.values() for k in group)
    fig = plt.figure(figsize=(6, 207 / 72), facecolor="white")
    a = fig.add_axes([0, 0, 1, 1], xlim=(0, 432), ylim=(207, 0))
    a.set_axis_off()

    def text(x, y, value, size=8.75, bold=False, align="center", col=INK):
        """Place a label in the common figure coordinate system."""
        a.text(
            x,
            y,
            value,
            fontfamily=FONT,
            fontsize=size,
            fontweight="bold" if bold else "normal",
            ha=align,
            va="center",
            color=col,
        )

    def symbol(x, y, k):
        """Choose a marker from the two selection flags, history first and forecast second."""
        j = KEYS.index(k)
        a.plot(
            [x],
            [y],
            marker=MARKERS[j],
            ms=[8.1, 8.3, 9.4, 8][j],
            color=COLORS[j],
            mfc="white" if j == 1 else COLORS[j],
            mew=[0.4, 1.65, 0.5, 1.6][j],
            ls="none",
        )

    def line(x, y, u, v, color="#A6B3BA", weight=0.7):
        """Draw a guide or separator behind the data markers."""
        a.plot([x, u], [y, v], color=color, lw=weight, solid_capstyle="butt", zorder=0)

    for i, x in enumerate([10, 85, 187, 337]):
        symbol(x, 10, KEYS[i])
        text(x + 10, 10, f"{LEGEND[i]} ({freq[KEYS[i]]})", 9, align="left")
    for river, origin in [("KULIM", 16), ("KELANTAN", 135)]:
        days = sorted(d for r, d in groups if r == river)
        xs = [origin + 25.4 * i for i in range(len(days))]
        n = sum(len(groups[river, d]) for d in days)
        text((xs[0] + xs[-1]) / 2, 34, f"Sungai {river.title()} ({n})", 10, True)
        line(xs[0] - 12, 44, xs[-1] + 12, 44, INK, 0.8)
        for d, x in zip(days, xs):
            # Emphasise the one date with five transition visits. Their shared date alone
            # cannot establish a common cause.
            focus = len(groups[river, d]) == 5
            if focus:
                a.add_patch(
                    Rectangle(
                        (x - 11.5, 47), 23, 129, fc="#FBEBD8", edgecolor="none", zorder=-1
                    )
                )
            for i, k in enumerate(sorted(groups[river, d], key=KEYS.index)):
                symbol(x, 132 - 18 * i, k)
            text(x, 153, d.day, 8.8, focus, col=OCHRE if focus else INK)
            text(x, 165, d.strftime("%b"), 8.55, focus, col=OCHRE if focus else INK)
        for year in [2024, 2025]:
            sub = [x for d, x in zip(days, xs) if d.year == year]
            line(sub[0] - 11, 143, sub[-1] + 11, 143, "#778A94")
            line(sub[0] - 11, 182, sub[-1] + 11, 182, "#778A94")
            text((sub[0] + sub[-1]) / 2, 194, year, 9.2, True)
            if year == 2024:
                line(sub[-1] + 12.7, 48, sub[-1] + 12.7, 178, "#D0D9DE", 0.62)
    out = ROOT / "figures" / "transition_dates.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=600, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
