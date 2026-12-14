"""Compare the priorities assigned before and after a record becomes available.

Read the annual schedule from timing_decisions.csv. Each observation represents a visit
under one policy. Summarise the workload among selected visits and the average priority
across all visits, then write tables by release date, station and visit round.
"""

import csv
from collections import defaultdict, Counter
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[1] / "tables"
with (root / "timing_decisions.csv").open() as f:
    annual = [r for r in csv.DictReader(f) if r["schedule"] == "annual"]


def write(name, rows):
    """Export the given rows as a named CSV in the capacity tables folder."""
    with (root / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def grouped(data, keys):
    """Yield a set of grouping labels with all matching rows."""
    groups = defaultdict(list)
    for r in data:
        groups[tuple(r[k] for k in keys)].append(r)
    for k, g in sorted(groups.items()):
        yield dict(zip(keys, k)), g


def metrics(data):
    """Count available records, reviews, outcomes and compulsory annual selections."""
    sel = [r for r in data if int(r["selected"])]
    dates = Counter(r["release"] for r in sel)
    return dict(
        files=len(data),
        reviews=len(sel),
        release_days=len(dates),
        first_release=min(dates, default=""),
        last_release=max(dates, default=""),
        peak_per_release=max(dates.values(), default=0),
        stations=len({r["station"] for r in sel}),
        within=sum(1 - int(r["prior_high"]) for r in sel),
        prior_high=sum(int(r["prior_high"]) for r in sel),
        transitions=sum(int(r["new"]) for r in sel),
        other_high=sum(int(r["other"]) for r in sel),
        compulsory=sum(int(r["annual_forced"]) for r in sel),
    )


totals = []
for keys in [("network", "policy"), ("network", "policy", "year")]:
    for labels, g in grouped(annual, keys):
        p = labels["policy"]
        d = {**labels, "year": labels.get("year", "both"), **metrics(g)}
        if p != "waiting":
            w = 1 if p == "equal" else 3
            high = sum(int(x["high"]) for x in g)
            transitions = sum(int(x["new"]) for x in g)
            # Each transition is already included in the count of high readings. Add only the
            # extra weight so the observed mean is on the same scale as the priorities.
            obs = (high + (w - 1) * transitions) / len(g)
            assert (
                abs(
                    obs
                    - mean((w if int(x["prior_high"]) == 0 else 1) * int(x["high"]) for x in g)
                )
                < 1e-12
            )
            d.update(
                weight=w,
                observed_weighted_mean=obs,
                live_mean=mean(float(x["live_value"]) for x in g),
                opening_mean=mean(float(x["provisional_value"]) for x in g),
            )
        else:
            # The waiting rule uses timing alone, so it has no estimated risk to compare with
            # the observations.
            d.update(weight="", observed_weighted_mean="", live_mean="", opening_mean="")
        totals.append(d)
write("annual_calendar_scores", totals)
for name, dimension in [("release", "release"), ("station", "station"), ("round", "round")]:
    write(
        "annual_by_" + name,
        [
            {**labels, **metrics(g)}
            for labels, g in grouped(annual, ("network", "policy", "year", dimension))
        ],
    )
print(
    "Verified priority-weighted outcomes on all scheduled files and aggregated annual reviews."
)
