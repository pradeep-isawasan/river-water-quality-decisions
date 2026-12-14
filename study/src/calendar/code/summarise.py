"""Turn the calendar simulations into six comparison tables.

The study driver runs this script after reviewer_checks.py and weekly_review.py. It joins
their JSON summaries to the annual and visit-level results. Each table answers a separate
question about indicators, ranking, timing or the value assigned to a transition. All tables
go to the calendar results directory.
"""

from pathlib import Path
from itertools import product
import csv, sys, json, calendar

root = Path(__file__).resolve().parents[1]
paper = Path(sys.argv[1])
analysis = paper / "Analysis"


def read(path):
    """Load a study table without inferring numeric types."""
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    """Use the first record to set the column order and write the named CSV."""
    with (root / "tables" / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


ref = json.loads((root / "checks/reviewer_checks.json").read_text())
weekly = json.loads((root / "checks/weekly_review.json").read_text())
annual = read(analysis / "capacity/tables/annual_calendar_scores.csv")
ind = []
opportunity = []
schedules = []
values = []
trade = []
daypairs = []
for net, folder in [("primary", "primary"), ("transfer", "transfer")]:
    x = read(analysis / folder / "tables/decisions.csv")
    a = ref[net]
    w = weekly[net]
    assert len(x) == w["files"]
    for period in ["2024", "2025", "both"]:
        g = [r for r in x if period == "both" or r["year"] == period]
        # Assign each transition to one indicator category. Counting simultaneous exceedances
        # separately would count some visits twice.
        for name, nh, ss in [
            ("nitrogen_only", "1", "0"),
            ("solids_only", "0", "1"),
            ("both_high", "1", "1"),
        ]:
            t = [r for r in g if r["new"] == "1" and r["nh_high"] == nh and r["ss_high"] == ss]
            n = a[period]["indicators"][name]
            # Split each category into visits selected by both methods, history alone, the
            # forecast alone or neither.
            c = [
                sum(r["history"] == h and r["concentration"] == m for r in t)
                for h, m in [("1", "1"), ("1", "0"), ("0", "1"), ("0", "0")]
            ]
            assert (
                sum(c) == n["total"]
                and c[0] + c[1] == n["history"]
                and c[0] + c[2] == n["concentration"]
            )
            ind.append(
                dict(
                    network=net,
                    period=period,
                    indicator=name,
                    **n,
                    shared=c[0],
                    history_only=c[1],
                    model_only=c[2],
                    neither=c[3],
                    net_change=c[2] - c[1],
                )
            )
        assert sum(z["total"] for z in ind[-3:]) == sum(int(r["new"]) for r in g)
        p = a[period]["policies"]
        for rule in ["equal", "priority", "history", "concentration", "waiting"] + (
            ["fixed"] if net == "primary" else []
        ):
            if rule == "fixed":
                z = [r for r in g if r["fixed"] == "1"]
                h = sum(int(r["new"]) for r in z)
                o = sum(int(r["other"]) for r in z)
                stations = len({r["station"] for r in z})
                reviews = len(z)
            else:
                (row,) = [
                    r
                    for r in annual
                    if (r["network"], r["year"], r["policy"]) == (net, period, rule)
                ]
                h, o, reviews, stations = [
                    int(row[k]) for k in ("transitions", "other_high", "reviews", "stations")
                ]
                if rule in p:
                    assert (h, o, 2 * h + o) == tuple(
                        p[rule][k] for k in ("transitions", "other_high", "value_at_w2")
                    )
            assert reviews == w["budget_per_year"] * (1 if period != "both" else 2)
            values.append(
                dict(
                    network=net,
                    period=period,
                    rule=rule,
                    reviews=reviews,
                    stations=stations,
                    transitions=h,
                    other_high=o,
                    value_w1=h + o,
                    value_w2=2 * h + o,
                    value_w3=3 * h + o,
                )
            )
        # Measure what changes when logistic scores give extra priority to visits after a
        # result within limits. A value of w trades one transition against w repeat highs.
        dt, do = [p["priority"][key] - p["equal"][key] for key in ("transitions", "other_high")]
        assert a[period]["logistic_indifference_weight"] == (-do / dt if dt else None)
        trade.append(
            dict(
                network=net,
                period=period,
                extra_transitions=dt,
                extra_other_high=do,
                break_even=(-do / dt if dt else ("all weights" if not do else "none")),
                net_w1=dt + do,
                net_w2=2 * dt + do,
                net_w3=3 * dt + do,
            )
        )
    # Separate the large group at the start of the year from smaller groups released later.
    # The number of comparable pairs can differ considerably.
    for subset, key in [("all", "eligible_pairs"), ("opening", "opening"), ("later", "other")]:
        g = a[subset]
        checks = w["daily"][key]
        v = g["concordance"]
        assert checks["pairs"] == v["pairs"]
        for r in ["history", "concentration"]:
            assert checks["concordance"][r] == (round(v[r], 6) if v["pairs"] else None)
        daypairs.append(dict(network=net, subset=subset, **v))
        for source, q in g["matched"].items():
            h, m = [q["flagged"][r] for r in ("history", "concentration")]
            assert q["minimum"] <= min(h, m) <= max(h, m) <= q["maximum"]
            opportunity.append(
                dict(
                    network=net,
                    subset=subset,
                    allocation=source,
                    groups=q["groups"],
                    mixed_partial=q["mixed_partial"],
                    minimum=q["minimum"],
                    maximum=q["maximum"],
                    uniform_expectation=q["expected_uniform"],
                    history=h,
                    concentration=m,
                    net_change=m - h,
                )
            )
    # Use the same sign throughout. A positive difference favours the concentration model over
    # recent history.
    for k in ["daily", *calendar.day_name]:
        r = w[k]
        assert r["minimum_lead_days"] > 0
        pair = r["eligible_pairs"]
        scores = pair["credits"]
        gap = (scores["concentration"] - scores["history"]) / pair["pairs"]
        row = dict(
            network=net,
            calendar=k,
            pairs=pair["pairs"],
            history_c=scores["history"] / pair["pairs"],
            model_c=scores["concentration"] / pair["pairs"],
            gap=gap,
            minimum_lead_days=r["minimum_lead_days"],
        )
        for rule in ["history", "concentration", "waiting"]:
            for measure in [
                "reviews",
                "transitions",
                "all_high",
                "stations",
                "overlap_waiting",
            ]:
                row[rule + "_" + measure] = r["independent"][rule][measure]
        for alloc, m in r["matched_by_allocation_then_ranking"].items():
            for rule in ["history", "concentration"]:
                row[alloc + "_slots_" + rule] = m[rule]["transitions"]
            row[alloc + "_slots_delta"] = (
                m["concentration"]["transitions"] - m["history"]["transitions"]
            )
        schedules.append(row)
    # These checks refer to the seven weekly alternatives just added. The first row for this
    # network is the daily reference.
    z = schedules[-7:]
    assert all((r["gap"] > 0 if net == "primary" else r["gap"] < 0) for r in z)
    assert min(r["minimum_lead_days"] for r in z) == (12 if net == "primary" else 6)
    assert {r["concentration_transitions"] for r in z} == ({37} if net == "primary" else {8})
    assert {r["history_transitions"] for r in z} == ({33, 34} if net == "primary" else {12})
save("indicator_yield", ind)
save("decision_calendar", schedules)
save("daily_pairs", daypairs)
save("matched_bounds", opportunity)
save("policy_values", values)
save("logistic_tradeoff", trade)
print("All indicator counts, matched bounds, schedules and policy values verified.")
