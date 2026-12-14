"""Reconstruct the inputs for Figures 1 to 6 from the saved study decisions with the standard library.

Call expected(results) with the path to the analysis results directory. Returns
only the aggregate plotting values. No model fitting or changes to input files.
"""

from collections import Counter, defaultdict
import csv
from datetime import date, timedelta
from decimal import Decimal
import json
import math
from pathlib import Path

H, C, L = "history", "concentration", "priority"
SCORES = {H: "history_score", C: "ridge", L: "logit"}
DAYS = "daily Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()


def _require(test, message):
    """Stop with an explanation if a figure disagrees with an underlying result."""
    if not test:
        raise ValueError("Plot audit failed: " + message)


def _read(file):
    """Read one CSV table as rows of text, preserving the recorded precision."""
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _group(rows, key):
    """Collect records sharing the key supplied by a particular figure."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[key(row)].append(row)
    return grouped


def _totals(rows, *columns):
    """Sum the requested count columns across the selected records."""
    return [sum(int(row[col]) for row in rows) for col in columns]


def _design(results, networks):
    """Check network sizes, dates and annual review totals for Figure 1."""
    raw = json.loads(
        (results / "capacity/checks/source_verification.json").read_text(encoding="utf-8")
    )
    _require(raw["passed"], "source verification")
    pop = raw["raw_summary"]
    stations = {n: {r["station"] for r in rows} for n, rows in networks.items()}
    _require(stations["primary"].isdisjoint(stations["transfer"]), "station overlap")
    out = {
        "visits": sum(pop[n]["visits"] for n in networks),
        "stations": sum(len(s) for s in stations.values()),
    }
    for name, rows in networks.items():
        n = len(stations[name])
        _require(
            pop[name]["stations"] == n and pop[name]["visits"] == n * 30,
            f"{name} station count and five years of records",
        )
        annual = _group(rows, lambda r: r["year"])
        _require(set(annual) == {"2024", "2025"}, f"{name} evaluation years")
        budget = round(n * 6 / 5)
        out[name] = [n, n * 6, budget]
        for year, group in annual.items():
            _require(
                len(group) == n * 6
                and len({(r["station"], r["round"]) for r in group}) == n * 6,
                f"{name} six visits per year",
            )
            _require(
                _totals(group, H, C, L, "equal") == [budget] * 4, f"{name} review workload"
            )
        for r in rows:
            high = Decimal(r["nh"]) > Decimal("0.9") or Decimal(r["ss"]) > 150
            last = int(r["prior_high"])
            _require(
                [int(r[k]) for k in ("high", "new", "other")]
                == [int(high), int(high) * (1 - last), int(high) * last],
                f"{name} outcomes",
            )
            _require(int(r["clear6"]) + last <= 1, f"{name} six-visit history")
        for group in _group(rows, lambda r: r["station"]).values():
            ordered = sorted(group, key=lambda r: r["target_date"])
            _require(
                [int(r["round"]) for r in ordered] == list(range(1, 7)) * 2,
                f"{name} visit order",
            )
            for i, row in enumerate(ordered[1:], 1):
                _require(row["prior_high"] == ordered[i - 1]["high"], f"{name} previous status")
                if i >= 6:
                    _require(
                        int(row["clear6"])
                        == int(not any(int(x["high"]) for x in ordered[i - 6 : i])),
                        f"{name} six preceding results",
                    )
    return out


def _recurrence(results, primary):
    """Reconstruct the two history groups and transition counts for Figure 2."""
    counts = _read(results / "primary/recurrence/history_counts.csv")
    eligible = [r for r in primary if r["prior_high"] == "0"]
    basins = _group(eligible, lambda r: r["basin"])
    out = {}
    for basin in [*sorted(basins), "Overall"]:
        pooled = basin == "Overall"
        rows = eligible if pooled else basins[basin]
        result = {}
        for flag, label in [("0", "recent"), ("1", "six_within")]:
            group = [r for r in rows if r["clear6"] == flag]
            numerator = sum(int(r["new"]) for r in group)
            matches = [
                r
                for r in counts
                if r["stratum"] == ("pooled" if pooled else "basin")
                and r["level"] == ("both" if pooled else basin)
                and r["history"] == label
            ]
            _require(
                len(matches) == 1
                and _totals(matches, "high", "eligible") == [numerator, len(group)]
                and abs(float(matches[0]["high_pct"]) - 100 * numerator / len(group)) < 1e-7,
                f"{basin} {label} transitions",
            )
            result[label] = [numerator, len(group)]
        out[basin.title()] = result
    return out


def _review_comparison(results, primary):
    """Compare selections under separate and matched schedules for Figure 3."""
    summary = {
        r["policy"]: r
        for r in _read(results / "primary/tables/policy_summary.csv")
        if r["scenario"] == "main" and r["period"] == "both"
    }
    matched = {
        (r["schedule"], r["ranking"]): r
        for r in _read(results / "primary/tables/matched.csv")
        if r["scenario"] == "main" and r["period"] == "both"
    }
    a, b = {}, {}
    _require(_totals(primary, "new", "other", "high") == [65, 69, 134], "primary totals")
    for rule in [H, C, L, "equal", "fixed"]:
        chosen = [r for r in primary if r[rule] == "1"]
        a[rule] = _totals(chosen, "new", "other", "high")
        _require(
            Counter(r["year"] for r in chosen) == {"2024": 60, "2025": 60}
            and a[rule] == _totals([summary[rule]], "transitions", "other_high", "all_high"),
            f"{rule} independent allocations",
        )
    grouped = _group(primary, lambda r: (r["release"], r["basin"], r["prior_high"]))
    for setter in [H, C]:
        b[setter] = {}
        for method, score in SCORES.items():
            field = setter + "__" + method
            n = 0
            for group in grouped.values():
                k = sum(int(r[setter]) for r in group)
                order = sorted(group, key=lambda r: (-Decimal(r[score]), int(r["tiebreak"])))
                _require(
                    [int(r[field]) for r in order] == [1] * k + [0] * (len(group) - k),
                    f"{setter} allocation with {method} ordering",
                )
                n += sum(int(r["new"]) for r in order[:k])
            _require(n == int(matched[setter, method]["transitions"]), "matched total")
            b[setter][method] = n
    return {"independent": a, "matched": b}


def _transfer_dates(results, transfer):
    """Count which methods flagged each transition on the sampling occasions in Figure 5."""
    reference = {
        (r["river"], r["value"]): r
        for r in _read(results / "transfer/tables/transition_calendar.csv")
        if r["group"] == "target_date" and int(r["transitions"])
    }
    events = _group(
        [r for r in transfer if r["new"] == "1"], lambda r: (r["river"], r["target_date"])
    )
    _require(set(events) == set(reference), "river and transition dates")
    out = {"KULIM": {}, "KELANTAN": {}}
    for (river, day), rows in sorted(events.items()):
        total = Counter((int(r[H]), int(r[C])) for r in rows)
        vec = [total[pair] for pair in ((1, 1), (1, 0), (0, 1), (0, 0))]
        _require(
            [sum(vec), vec[0] + vec[1], vec[0] + vec[2]]
            == _totals([reference[river, day]], "transitions", H, C),
            "transition classification",
        )
        out[river][day] = vec
    focus = [day for day, counts in out["KULIM"].items() if sum(counts) == 5]
    _require(
        len(focus) == 1
        and len({r["station"] for r in events["KULIM", focus[0]]}) == 5
        and out["KULIM"][focus[0]] == [1, 0, 4, 0],
        "Kulim cluster of five stations",
    )
    return out


def _timing(results, transfer, quota):
    """Reconstruct choices and compulsory reviews for the six rounds in Figure 6."""
    by_round = _read(results / "capacity/tables/annual_by_round.csv")
    timed = _read(results / "capacity/tables/timing_decisions.csv")
    base = {(r["station"], r["target_date"]): r for r in transfer}
    out = {}
    for policy in [H, C, "waiting"]:
        rows = [
            r
            for r in timed
            if r["network"] == "transfer"
            and r["schedule"] == "annual"
            and r["policy"] == policy
        ]
        _require(
            len(rows) == len(base)
            and {(r["station"], r["target_date"]) for r in rows} == set(base),
            "timing roster",
        )
        rounds = [[0, 0] for _ in range(6)]
        for year, annual in _group(rows, lambda r: r["year"]).items():
            pending, left = len(annual), quota
            for when, batch in sorted(_group(annual, lambda r: r["release"]).items()):
                required = int(pending == left)
                for r in batch:
                    original = base[r["station"], r["target_date"]]
                    selected = int(r["selected"])
                    _require(
                        original["release"] == when
                        and original["round"] == r["round"]
                        and original["year"] == year
                        and (policy == "waiting" or selected == int(original[policy])),
                        "timing and decision agreement",
                    )
                    _require(
                        _totals([r], "annual_pending", "annual_slots", "annual_forced")
                        == [pending, left, required]
                        and (not required or selected),
                        "compulsory rule",
                    )
                    point = rounds[int(r["round"]) - 1]
                    point[0] += selected
                    point[1] += required
                pending -= len(batch)
                left -= sum(int(r["selected"]) for r in batch)
            _require(pending == left == 0, "exact annual workload")
        for i, pair in enumerate(rounds, 1):
            reference = [
                r
                for r in by_round
                if r["network"] == "transfer"
                and r["policy"] == policy
                and int(r["round"]) == i
                and r["year"] in {"2024", "2025"}
            ]
            _require(
                len(reference) == 2 and pair == _totals(reference, "reviews", "compulsory"),
                f"{policy} counts in round {i}",
            )
        out[policy] = rounds
    return out


def _calendar_allocation(rows, days, score, quota):
    """Replay allocation on each calendar by merging current scores with future reserves."""
    selected = set()
    for annual in _group(range(len(rows)), lambda i: rows[i]["year"]).values():
        unfilled = {rows[i]["basin"]: 2 for i in annual}
        left = quota
        pending = set(annual)
        for day, batch in sorted(_group(annual, days.__getitem__).items()):

            def key(i):
                row = rows[i]
                if days[i] == day:
                    value = score[i] * (3 if row["prior_high"] == "0" else 1)
                else:
                    value = Decimal(row["base_high"]) + 2 * Decimal(row["base_new"])
                return -value, int(row["tiebreak"])

            ordered = sorted(pending, key=key)
            # Reserve the highest priority files still needed in each basin.
            need = unfilled.copy()
            reserved, extras = set(), []
            for i in ordered:
                basin = rows[i]["basin"]
                if need[basin]:
                    reserved.add(i)
                    need[basin] -= 1
                else:
                    extras.append(i)
            _require(not any(need.values()) and len(reserved) <= left, "feasible basin minimum")
            today = (reserved | set(extras[: left - len(reserved)])).intersection(batch)
            for i in today:
                basin = rows[i]["basin"]
                if unfilled[basin]:
                    unfilled[basin] -= 1
            left -= len(today)
            pending.difference_update(batch)
            selected.update(today)
        _require(not left and not any(unfilled.values()), "calendar review capacity")
    return selected


def _calendar(results, networks, design):
    """Check the differences from same-date, same-basin pairs and reranked review groups."""
    audit = _read(results / "calendar/tables/decision_calendar.csv")
    lookup = {(r["network"], r["calendar"]): r for r in audit}
    _require(len(lookup) == len(audit) == len(DAYS) * len(networks), "calendar records")
    out = {}
    for name, rows in networks.items():
        out[name] = {}
        scores = {k: [Decimal(r[SCORES[k]]) for r in rows] for k in [H, C]}
        for index, calendar in enumerate(DAYS):
            ref = lookup[name, calendar]
            days = []
            for row in rows:
                d = date.fromisoformat(row["release"])
                if index and d != date(int(row["year"]) - 1, 12, 31):
                    d += timedelta(days=(index - 1 - d.weekday()) % 7)
                _require(d < date.fromisoformat(row["target_date"]), "decision before sampling")
                days.append(d)
            groups = _group(
                range(len(rows)), lambda i: (days[i], rows[i]["basin"], rows[i]["prior_high"])
            )
            wins, pairs = Counter(), 0
            for (_, _, prior), group in groups.items():
                if prior != "0":
                    continue
                events = [i for i in group if rows[i]["new"] == "1"]
                controls = [i for i in group if rows[i]["new"] == "0"]
                pairs += len(events) * len(controls)
                for k, values in scores.items():
                    wins[k] += sum(
                        (values[i] > values[j]) + 0.5 * (values[i] == values[j])
                        for i in events
                        for j in controls
                    )
            _require(pairs == int(ref["pairs"]) and pairs > 0, "calendar comparison pairs")
            gap = (wins[C] - wins[H]) / pairs
            _require(
                all(
                    math.isclose(actual, float(ref[key]), abs_tol=1e-12)
                    for key, actual in [
                        ("gap", gap),
                        ("history_c", wins[H] / pairs),
                        ("model_c", wins[C] / pairs),
                    ]
                ),
                f"{name} {calendar} concordance",
            )
            point = [round(100 * gap, 1)]
            for setter, score in scores.items():
                chosen = _calendar_allocation(rows, days, score, design[name][2])
                if not index:
                    _require(
                        chosen == {i for i, r in enumerate(rows) if r[setter] == "1"},
                        f"{name} daily selection",
                    )
                hits = Counter()
                for group in groups.values():
                    k = len(chosen.intersection(group))
                    for method, values in scores.items():
                        order = sorted(
                            group, key=lambda i: (-values[i], int(rows[i]["tiebreak"]))
                        )
                        hits[method] += sum(int(rows[i]["new"]) for i in order[:k])
                diff = hits[C] - hits[H]
                _require(
                    [hits[H], hits[C], diff]
                    == [int(ref[setter + "_slots_" + suffix]) for suffix in (H, C, "delta")],
                    f"{name} {calendar} {setter} matched rankings",
                )
                point.append(diff)
            out[name][calendar] = point
    return out


def expected(results):
    """Return the independently derived display data for the six manuscript figures."""
    results = Path(results)
    networks = {n: _read(results / n / "tables/decisions.csv") for n in ("primary", "transfer")}
    design = _design(results, networks)
    return {
        "1": design,
        "2": _recurrence(results, networks["primary"]),
        "3": _review_comparison(results, networks["primary"]),
        "4": _calendar(results, networks, design),
        "5": _transfer_dates(results, networks["transfer"]),
        "6": _timing(results, networks["transfer"], design["transfer"][2]),
    }
