"""Test how changing the day of review changes the shortlist.

Keep the first decision of each year fixed. Later records can be reviewed when released or
grouped on a chosen weekday. Run all seven weekdays using the same scores, annual review
totals and minimum coverage for each basin. Write the results for both networks to
weekly_review.json.
"""

import calendar
import csv
import hashlib
import json
import sys
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "checks"
INPUTS = {
    "primary": (
        "primary",
        60,
        "78ec81bd64dc4223d571c7799c165f6f3a71caed070cdff20cc78e58e91c3362",
    ),
    "transfer": (
        "transfer",
        14,
        "97d5bf6872061775b6dd131787e81c2c8b14ab023328d6dcfd2e3231da71c641",
    ),
}
SCORES = {"history": "history_score", "concentration": "ridge"}


def group(rows, key):
    """Collect rows that share the value returned by key."""
    out = defaultdict(list)
    for row in rows:
        out[key(row)].append(row)
    return out


def day(r, weekday):
    """Return the review date. A weekday of None keeps the original release date."""
    dt = date.fromisoformat(r["release"])
    opening = date(int(r["year"]) - 1, 12, 31)
    assert dt >= opening
    if weekday is None or dt == opening:
        return dt
    # Taking the difference modulo seven gives a delay of zero to six days. A record released
    # on the review day is immediately available.
    return dt + timedelta(days=(weekday - dt.weekday()) % 7)


def allocate(rows, budget, rule):
    """Return selected row identifiers for the specified rule over both years."""
    selected = set()
    for annual in group(rows, lambda r: r["year"]).values():
        pending = {r["id"]: r for r in annual}
        left = budget
        need = {r["basin"]: 2 for r in annual}
        for batch, current in sorted(group(annual, lambda r: r["day"]).items()):

            def key(r):
                """Use current priorities today and estimates for later visits."""
                live = r["day"] == batch
                if rule == "waiting":
                    # The waiting rule gives every later record priority over every current
                    # one. It uses no measurements.
                    v = int(not live)
                elif live:
                    v = Decimal(r[SCORES[rule]]) * (1 if r["prior_high"] == "1" else 3)
                else:
                    v = Decimal(r["base_high"]) + 2 * Decimal(r["base_new"])
                return -v, int(r["tiebreak"])

            order = sorted(pending.values(), key=key)
            plan = set()
            for b, n in need.items():
                ids = [r["id"] for r in order if r["basin"] == b]
                assert len(ids) >= n
                plan.update(ids[:n])
            assert len(plan) <= left
            plan.update([r["id"] for r in order if r["id"] not in plan][: left - len(plan)])
            assert len(plan) == left
            # Commit only decisions for this batch. A skipped record leaves the pool, and
            # tentative places for later visits will be reconsidered.
            for r in current:
                i, b = r["id"], r["basin"]
                if i in plan:
                    selected.add(i)
                    left -= 1
                    need[b] = max(0, need[b] - 1)
                del pending[i]
        assert not pending and left == 0 and sum(need.values()) == 0
    assert len(selected) == 2 * budget
    return selected


def concordance(rows):
    """Return the fraction of eligible pairs ranked correctly, with half credit for ties."""
    wins = dict.fromkeys(SCORES, 0.0)
    n = 0
    for g in group(rows, lambda r: (r["day"], r["basin"])).values():
        for a in (r for r in g if r["new"] == "1"):
            for b in (r for r in g if r["new"] == "0"):
                n += 1
                for model, col in SCORES.items():
                    delta = Decimal(a[col]) - Decimal(b[col])
                    wins[model] += 1 if delta > 0 else 0.5 if delta == 0 else 0
    return dict(
        pairs=n,
        credits=wins,
        concordance={k: round(x / n, 6) if n else None for k, x in wins.items()},
    )


def evaluate(rows, budget, weekday, waiting):
    """Run one calendar and compare independent shortlists and fixed group allocations."""
    for r in rows:
        r["day"] = day(r, weekday)
    lead = min((date.fromisoformat(r["target_date"]) - r["day"]).days for r in rows)
    assert lead > 0
    # Only visits after a sample within both limits can become transitions.
    eligible = [r for r in rows if r["prior_high"] == "0"]
    result = dict(minimum_lead_days=lead, eligible_pairs=concordance(eligible))
    if weekday is None:
        for label, opening in [("opening", True), ("other", False)]:
            result[label] = concordance([r for r in eligible if r["opening"] == opening])
    choices = {rule: allocate(rows, budget, rule) for rule in [*SCORES, "waiting"]}
    stats = {}
    for rule, chosen in choices.items():
        if weekday is None:
            if rule == "waiting":
                assert {(rows[i]["station"], rows[i]["target_date"]) for i in chosen} == waiting
            else:
                assert chosen == {r["id"] for r in rows if r[rule] == "1"}
        stats[rule] = dict(
            reviews=len(chosen),
            stations=len({rows[i]["station"] for i in chosen}),
            transitions=sum(int(rows[i]["new"]) for i in chosen),
            all_high=sum(int(rows[i]["high"]) for i in chosen),
            overlap_waiting=len(chosen & choices["waiting"]),
        )
    result["independent"] = stats
    matched = {}
    # Hold the number selected in each group fixed. Changing the order within the group then
    # isolates how much the ranking matters.
    strata = group(rows, lambda r: (r["day"], r["basin"], r["prior_high"]))
    for schedule in SCORES:
        matched[schedule] = {}
        for ranking, col in SCORES.items():
            picked = set()
            for g in strata.values():
                quota = sum(r["id"] in choices[schedule] for r in g)
                order = sorted(g, key=lambda r: (-Decimal(r[col]), int(r["tiebreak"])))
                picked.update(r["id"] for r in order[:quota])
            assert len(picked) == 2 * budget
            if ranking == schedule:
                assert picked == choices[schedule]
            if weekday is None:
                assert picked == {r["id"] for r in rows if r[schedule + "__" + ranking] == "1"}
            n = sum(int(rows[i]["new"]) for i in picked)
            early = sum(int(rows[i]["new"]) for i in picked if rows[i]["opening"])
            matched[schedule][ranking] = dict(transitions=n, opening=early, other=n - early)
    result["matched_by_allocation_then_ranking"] = matched
    return result


def main(paper):
    """Load each decision file, check the daily baseline and save all eight schedules."""
    assert __debug__
    analysis = paper / "Analysis"
    waitfile = analysis / "capacity/tables/timing_decisions.csv"
    out = {
        "design": "Original score availability, annual opening unchanged. Later releases grouped at the same or next specified weekday. Same annual quotas and basin floors.",
        "waiting_source_sha256": hashlib.sha256(waitfile.read_bytes()).hexdigest(),
    }
    with waitfile.open() as f:
        waiting = [
            r
            for r in csv.DictReader(f)
            if r["schedule"] == "annual" and r["policy"] == "waiting" and r["selected"] == "1"
        ]
    for net, (folder, budget, digest) in INPUTS.items():
        src = analysis / folder / "tables/decisions.csv"
        assert hashlib.sha256(src.read_bytes()).hexdigest() == digest
        with src.open() as f:
            rows = list(csv.DictReader(f))
        for i, r in enumerate(rows):
            r["id"] = i
            r["opening"] = date.fromisoformat(r["release"]) == date(int(r["year"]) - 1, 12, 31)
        expected = {(r["station"], r["target_date"]) for r in waiting if r["network"] == net}
        run = dict(input_sha256=digest, files=len(rows), budget_per_year=budget, basin_floor=2)
        for weekday in [None, *range(7)]:
            name = "daily" if weekday is None else calendar.day_name[weekday]
            run[name] = evaluate(rows, budget, weekday, expected)
        out[net] = run
    out["verified"] = (
        "Daily history, concentration, waiting and four matched lists reproduced exactly in both networks. All simulated decisions precede target sampling."
    )
    (HERE / "weekly_review.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out["verified"])


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    main(Path(sys.argv[1]).expanduser().resolve() if len(sys.argv) > 1 else HERE.parent)
