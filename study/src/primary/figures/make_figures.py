"""Draw the two diagnostic plots for the primary replay.

The study driver creates these plots after building the tables. Use --preview
for smaller copies. No station labels are exported. The separate renderer in
study/figures creates the seven manuscript figures.
"""

from pathlib import Path
import argparse
import os
import csv
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "water_quality_mpl"))
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.font_manager import fontManager

BASE = Path(__file__).resolve().parent
DARK = "#172730"
TEAL = "#006372"
LIGHT = "#C8D4DB"
GRID = "#DAE1E4"
GREY = "#506470"
FONT = next(
    n
    for n in ("Arial", "Liberation Sans", "DejaVu Sans")
    if n in {f.name for f in fontManager.ttflist}
)
mpl.rcParams.update(
    {
        "font.family": FONT,
        "font.size": 9,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
        "text.color": DARK,
    }
)


def read(path):
    """Read CSV fields as text, leaving explicit numeric conversion to each plot."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def flag(r, field):
    """Verify that a field is a binary indicator and return its integer value."""
    x = float(r[field])
    assert x in (0.0, 1.0), (field, x)
    return int(x)


def check(rows):
    """Confirm the outcome definitions, totals and annual workloads before plotting."""
    assert len(rows) == 600
    assert all(flag(r, "new") == flag(r, "high") * (1 - flag(r, "prior_high")) for r in rows)
    assert all(flag(r, "other") == flag(r, "high") * flag(r, "prior_high") for r in rows)
    assert all(flag(r, "clear6") + flag(r, "prior_high") <= 1 for r in rows)
    assert sum(flag(r, "new") for r in rows) == 65
    assert sum(flag(r, "other") for r in rows) == 69
    for policy in ["history", "concentration", "fixed", "priority", "equal"]:
        for year in ("2024", "2025"):
            assert sum(flag(r, policy) for r in rows if r["year"] == year) == 60


def canvas(h):
    """Create a six-inch canvas with distances in points, measured from the top left."""
    # Coordinates in physical points help keep the graphic readable at 6 inches.
    fig = plt.figure(figsize=(6, h / 72), facecolor="white", dpi=144)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 432), ylim=(h, 0))
    ax.set_axis_off()
    return fig, ax


def label(a, x, y, t, ha="left", size=9, bold=False, c=DARK):
    """Draw one text label with optional emphasis and alignment."""
    return a.text(
        x,
        y,
        t,
        ha=ha,
        va="center",
        color=c,
        fontsize=size,
        fontweight="bold" if bold else "normal",
        zorder=6,
    )


def rule(a, x, y, u, v, c=GRID, width=0.55):
    """Draw a connecting line or grid line between two points."""
    a.plot([x, u], [y, v], color=c, lw=width, solid_capstyle="butt", zorder=1)


def symbol(a, x, y, is_recent):
    """Use a filled circle or an open square to distinguish the two groups."""
    a.plot(
        [x],
        [y],
        marker="o" if is_recent else "s",
        ms=6.5 if is_recent else 6,
        mfc=TEAL if is_recent else "white",
        mec=TEAL if is_recent else DARK,
        mew=1.1,
        ls="none",
        zorder=5,
    )


def plot_comparison(rows, matched):
    """Plot independent policy totals and then compare rankings with quotas fixed.

    The bars distinguish transitions from high samples following a high sample.
    The second panel holds each schedule fixed while the ranking changes.
    """
    fig, a = canvas(354)
    label(a, 3, 9, "A    High visits flagged in 120 reviews", size=10.7, bold=True)
    for x, colour, description in [
        (4, TEAL, "After a visit within limits (65)"),
        (210, LIGHT, "After a high visit (69)"),
    ]:
        a.add_patch(Rectangle((x, 23), 12, 8, fc=colour, ec="none"))
        label(a, x + 17, 27, description, size=8.8)
    label(a, 428, 27, "Total", "right", size=8.6, bold=True)
    policies = [
        ("fixed", "Fixed watchlist"),
        ("equal", "Logistic, equal weight"),
        ("priority", "Logistic, triple weight"),
        ("history", "Recent history, triple weight"),
        ("concentration", "Concentration, triple weight"),
    ]

    def xp(v):
        """Map the number of high visits to a position along the bar chart."""
        return 125 + v * 3.42

    for t in [0, 20, 40, 60, 80]:
        rule(a, xp(t), 39, xp(t), 156)
        label(a, xp(t), 165, str(t), "center", 8.6, c=GREY)
    for i, (policy, name) in enumerate(policies):
        y = 50 + i * 23.6
        label(a, 3, y, name, size=8.7)
        vals = [
            sum(flag(r, policy) * flag(r, field) for r in rows) for field in ("new", "other")
        ]
        x = xp(0)
        for n, bg, fg in zip(vals, [TEAL, LIGHT], ["white", DARK]):
            w = xp(n) - xp(0)
            a.add_patch(Rectangle((x, y - 7.7), w, 15.4, fc=bg, ec="none"))
            label(a, x + w / 2, y, n, "center", 9, True, fg)
            x += w
        label(a, 427, y, sum(vals), "right", 9.4, True)
    rule(a, 3, 181, 428, 181, c="#A6B3BA")
    label(
        a,
        3,
        198,
        "B    Transitions flagged with the allocation held fixed",
        size=10.7,
        bold=True,
    )
    label(a, 3, 217, "Allocated by", size=8.7, bold=True)
    symbol(a, 78, 217, True)
    label(a, 86, 217, "Recent history", size=8.7)
    symbol(a, 177, 217, False)
    label(a, 185, 217, "Concentration model", size=8.7)
    label(a, 3, 238, "Ranking method", size=8.5, bold=True, c=GREY)
    label(a, 264, 238, "Transitions flagged (out of 65)", "center", 8.5, True, GREY)

    def xd(v):
        """Map the number of transitions to a position along the lower axis."""
        return 116 + (v - 32) * 49.5

    for t in range(32, 39):
        rule(a, xd(t), 250, xd(t), 330)
        label(a, xd(t), 342, t, "center", 8.5, c=GREY)
    for i, (method, name) in enumerate(
        [
            ("history", "Recent history"),
            ("priority", "Logistic model"),
            ("concentration", "Concentration model"),
        ]
    ):
        y = 261 + i * 29
        label(a, 3, y, name, size=8.9)
        values = []
        for schedule in ["history", "concentration"]:
            hits = [
                r
                for r in matched
                if r["scenario"] == "main"
                and r["period"] == "both"
                and r["schedule"] == schedule
                and r["ranking"] == method
            ]
            assert len(hits) == 1
            n = int(float(hits[0]["transitions"]))
            assert 32 <= n <= 38
            values.append(n)
        rule(a, xd(values[0]), y, xd(values[1]), y, c="#8197A1", width=1.15)
        for j, v in enumerate(values):
            symbol(a, xd(v), y, j == 0)
            label(
                a, xd(v) + (-8 if j == 0 else 8), y, v, "right" if j == 0 else "left", 9.3, True
            )
    return fig


def plot_history(rows):
    """Compare next-visit rates by basin and for all eligible visits combined.

    All included visits follow a sample within limits. Compare histories
    with a high sample in the previous six against six samples within limits.
    """
    fig, a = canvas(234)
    label(
        a,
        3,
        10,
        "High readings at the next visit by recent station history",
        size=10.7,
        bold=True,
    )
    label(a, 3, 31, "Previous six visits", size=8.7, bold=True)
    symbol(a, 101, 31, True)
    label(a, 109, 31, "At least one high", size=8.8)
    symbol(a, 216, 31, False)
    label(a, 224, 31, "All six within limits", size=8.8)

    def x(v):
        """Convert a percentage to a position along the horizontal axis."""
        return 59 + 2.13 * v

    label(a, 3, 53, "Basin", size=8.6, bold=True, c=GREY)
    label(a, 145, 53, "Next visit high (%)", "center", 8.6, True, GREY)
    for xc, recent, name in [(289, True, "Recent high"), (383, False, "All six within")]:
        symbol(a, xc - 31, 53, recent)
        label(a, xc - 23, 53, name, size=8.6, bold=True, c=GREY)
    rule(a, 3, 64, 428, 64, c="#A6B3BA")
    for t in [0, 20, 40, 60, 80]:
        rule(a, x(t), 65, x(t), 211)
        label(a, x(t), 223, t, "center", 8.5, c=GREY)
    rule(a, 3, 184, 428, 184, c="#A6B3BA")
    eligible = [r for r in rows if not flag(r, "prior_high")]
    basins = sorted(set(r["basin"].title() for r in eligible))
    assert len(basins) == 5 and len(eligible) == 465
    for i, name in enumerate(basins + ["Overall"]):
        overall = i == 5
        y = 199 if overall else 77 + i * 23.8
        label(a, 3, y, name, size=8.9, bold=overall)
        basin_rows = [r for r in eligible if overall or r["basin"].title() == name]
        rates = []
        for j, xc in enumerate([289, 383]):
            history_rows = [r for r in basin_rows if flag(r, "clear6") == j]
            visits = len(history_rows)
            v = sum(flag(r, "high") for r in history_rows)
            rate = 100 * v / visits
            assert rate <= 80
            rates.append(rate)
            label(a, xc, y, f"{v}/{visits} ({rate:.1f}%)", "center", 8.6, overall)
        rule(a, x(rates[0]), y, x(rates[1]), y, c="#8197A1", width=1.15)
        for j, rate in enumerate(rates):
            symbol(a, x(rate), y, j == 0)
    return fig


def export(fig, stem, output, preview):
    """Save PNG and PDF copies and optionally a smaller preview."""
    for ext in ["png", "pdf"]:
        opts = {"metadata": {"CreationDate": None, "ModDate": None}} if ext == "pdf" else {}
        fig.savefig(output / f"{stem}.{ext}", dpi=600, **opts)
    if preview:
        preview.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview / f"{stem}.png", dpi=166)
    plt.close(fig)


def main():
    """Read and check the primary replay tables before drawing the diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=BASE.parent / "tables")
    parser.add_argument("--output", type=Path, default=BASE)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = read(args.tables / "decisions.csv")
    matched = read(args.tables / "matched.csv")
    check(rows)
    export(plot_comparison(rows, matched), "fig1_review_allocation", args.output, args.preview)
    export(plot_history(rows), "fig2_recent_history", args.output, args.preview)


if __name__ == "__main__":
    main()
