"""Explore how the timing of decisions affects which visits receive reviews.

Start with replay. The annual plan allows a fixed number of reviews across the year. The
paced plan reserves specific numbers for each visit round. A round is a station's first,
second or later visit in that year. Stations can reach the same round on different dates.

At each release, both plans consider the remaining visits, including provisional places for
later records. A review is compulsory when skipping that record would make the remaining
requirements impossible to satisfy. The private tables contain station identifiers and
actual dates.
"""

import csv
import hashlib
import itertools
import json
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from random import Random

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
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
POLICIES = {
    "waiting": (None, 0),
    "equal": ("logit", 1),
    "priority": ("logit", 3),
    "history": ("history_score", 3),
    "concentration": ("ridge", 3),
}
ROUNDS = tuple(range(1, 7))
YEARS = ("2024", "2025")
SCALE = 10**15  # validated below on every archived value
SEED = 20261212
FLOOR = 2
ALL = 0  # single pool when there are no round quotas


def fixed(x):
    """Convert the exported decimal to an integer so exact ties survive comparisons."""
    value = Decimal(x) * SCALE
    assert value == int(value) and 0 <= value <= SCALE
    return int(value)


def provisional(r, policy):
    """Station value fixed at the beginning of the year."""
    if policy == "waiting":
        return SCALE
    return fixed(r["base_high"]) + (POLICIES[policy][1] - 1) * fixed(r["base_new"])


def released(r, policy):
    """Read the score of a file only when it becomes current."""
    if policy == "waiting":
        return 0
    score, weight = POLICIES[policy]
    return fixed(r[score]) * (1 if r["prior_high"] == "1" else weight)


def read_data(src, expected):
    """Verify the input fingerprint, dates, outcome definitions and annual roster."""
    assert hashlib.sha256(src.read_bytes()).hexdigest() == expected
    with src.open(newline="", encoding="utf-8") as f:
        a = list(csv.DictReader(f))
    assert {r["year"] for r in a} == set(YEARS)
    for r in a:
        prev, day, target = (
            date.fromisoformat(r[k]) for k in ("previous_date", "release", "target_date")
        )
        assert day == max(prev + timedelta(days=7), date(int(r["year"]) - 1, 12, 31))
        assert (target - day).days == int(r["lead_days"]) > 0
        assert str(target.year) == r["year"]
        assert int(r["new"]) + int(r["other"]) == int(r["high"])
        assert int(r["new"]) == int(r["high"]) * (1 - int(r["prior_high"]))
        assert r["history_score"] == r["rate6"]
    for year in YEARS:
        annual = [r for r in a if r["year"] == year]

        def key(r):
            """Recreate the tie order from the station, visit number, year and fixed seed."""
            token = f'{SEED}|{year}|{r["station"]}|{r["round"]}'
            return hashlib.sha256(token.encode()).hexdigest()

        assert [int(r["tiebreak"]) for r in sorted(annual, key=key)] == list(range(len(annual)))
        for st in {r["station"] for r in annual}:
            group = sorted(
                (r for r in annual if r["station"] == st), key=lambda r: int(r["round"])
            )
            assert tuple(int(r["round"]) for r in group) == ROUNDS
            assert len({(r["basin"], r["base_high"], r["base_new"]) for r in group}) == 1
            assert all(x["target_date"] == y["previous_date"] for x, y in zip(group, group[1:]))
    return a


@dataclass(frozen=True)
class Slot:
    """Store the information available for a planned visit at the start of the year."""

    pool: int
    basin: str
    rank: int
    future: int


def annual_plan(pending, roster, quota, need, value):
    """Meet each basin minimum first, then fill the remaining places by priority."""
    order = sorted(pending, key=lambda i: (-value[i], roster[i].rank))
    plan = set()
    for b, k in need.items():
        plan.update([i for i in order if roster[i].basin == b][:k])
    assert len(plan) == sum(need.values()) <= quota[ALL]
    plan.update([i for i in order if i not in plan][: quota[ALL] - len(plan)])
    return plan


def paced_plan(pending, roster, quota, need, value):
    """Choose the highest total priority subject to round quotas and basin minima.

    Each review travels from its round to its basin through one visit. A visit can carry
    at most one review. Each basin keeps enough reviews to meet its minimum and passes
    the rest to a common destination. Minimising the negative reward maximises total
    priority.
    """
    n = len(roster)
    left = sum(quota.values())
    if left == 0:
        return set()
    g = nx.MultiDiGraph()
    for j, k in quota.items():
        g.add_node(j, demand=-k)
    g.add_node("surplus", demand=left - sum(need.values()))
    for b, k in need.items():
        g.add_node(b, demand=k)
        g.add_edge(b, "surplus", capacity=left, weight=0)
    for i in sorted(pending):
        s = roster[i]
        if quota[s.pool]:
            # Move the priority above the lowest n bits. Each visit owns one of those bits, so
            # even all tie rewards together cannot outweigh one unit of priority.
            reward = (value[i] << n) + (1 << (n - 1 - s.rank))
            g.add_edge(s.pool, s.basin, key=i, capacity=1, weight=-reward)
    _, flow = nx.network_simplex(g)
    return {i for j in quota for edges in flow[j].values() for i, used in edges.items() if used}


def compulsory(pending, roster, quota, need):
    """Find which combinations of round and basin leave no choice about a review.

    A round must have enough records to fill its remaining places. Each set of basins
    must also have enough eligible records across rounds to meet its combined minimum. A
    round can contribute at most the smaller of its remaining quota and its available
    records in those basins.

    When supply exactly equals demand, removing even one usable record would break the
    requirement. These checks identify forced reviews given all earlier choices.
    """
    cells = Counter((roster[i].pool, roster[i].basin) for i in pending)
    total = Counter(roster[i].pool for i in pending)
    assert all(0 <= k <= total[j] for j, k in quota.items())
    forced = {(j, b) for j, b in cells if quota[j] == total[j]}
    active = [b for b in need if need[b]]
    for size in range(1, len(active) + 1):
        for subset in itertools.combinations(active, size):
            counts = {j: sum(cells[j, b] for b in subset) for j in quota}
            capacity = sum(min(counts[j], quota[j]) for j in quota)
            demand = sum(need[b] for b in subset)
            assert capacity >= demand
            # A round with more available records than places can still substitute another
            # record. Only count rounds where removing a record reduces the possible supply.
            if capacity == demand:
                forced.update((j, b) for j in quota for b in subset if counts[j] <= quota[j])
    return forced, total


def test_small_allocations():
    """Compare optimality, ties and compulsory files with complete enumeration."""
    rng = Random(SEED)
    tests = 0
    for pools, solver in [([ALL], annual_plan), ([1, 2, 3], paced_plan)]:
        for _ in range(500):
            ids = set(range(rng.randrange(2, 12)))
            ranks = rng.sample(sorted(ids), len(ids))
            roster = {i: Slot(rng.choice(pools), rng.choice("ABC"), ranks[i], 0) for i in ids}
            # Start with a feasible sample to generate quotas and lower bounds.
            sample = rng.sample(sorted(ids), rng.randint(0, len(ids)))
            quota = {j: sum(roster[i].pool == j for i in sample) for j in pools}
            need = {
                b: rng.randint(0, min(2, sum(roster[i].basin == b for i in sample)))
                for b in "ABC"
            }
            value = {i: rng.randint(0, 2) for i in ids}  # many ties
            plans = [
                set(q)
                for q in itertools.combinations(ids, len(sample))
                if all(sum(roster[i].pool == j for i in q) == k for j, k in quota.items())
                and all(sum(roster[i].basin == b for i in q) >= k for b, k in need.items())
            ]
            best = min(
                plans,
                key=lambda q: (-sum(value[i] for i in q), sorted(roster[i].rank for i in q)),
            )
            assert best == solver(ids, roster, quota, need, value)
            cells, _ = compulsory(ids, roster, quota, need)
            assert set.intersection(*plans) == {
                i for i in ids if (roster[i].pool, roster[i].basin) in cells
            }
            tests += 1
    return tests


def replay(a, idx, policy, start):
    """Feed release cohorts in time order. Neither solver sees file outcomes,
    target dates, future release dates or unreleased live scores.
    """
    paced = ALL not in start
    roster = {
        i: Slot(
            int(a[i]["round"]) if paced else ALL,
            a[i]["basin"],
            int(a[i]["tiebreak"]),
            provisional(a[i], policy),
        )
        for i in idx
    }
    cohorts = defaultdict(set)
    for i in idx:
        cohorts[a[i]["release"]].add(i)
    need = {b: FLOOR for b in sorted({s.basin for s in roster.values()})}
    quota = start.copy()
    pending = set(idx)
    trace = {}
    solve = paced_plan if paced else annual_plan
    for day, block in sorted(cohorts.items()):
        assert block <= pending
        value = {i: roster[i].future for i in pending}
        value.update({i: released(a[i], policy) for i in block})
        plan = solve(pending, roster, quota, need, value)
        assert plan <= pending and len(plan) == sum(quota.values())
        assert Counter(roster[i].pool for i in plan) == Counter(quota)
        assert all(sum(roster[i].basin == b for i in plan) >= k for b, k in need.items())
        essential, remaining = compulsory(pending, roster, quota, need)
        today = block & plan
        for i in sorted(block):
            j, b = roster[i].pool, roster[i].basin
            # The annual and round counts detect two ways a review can become compulsory. The
            # exact check also includes unmet basin requirements. These flags can overlap.
            annual = len(pending) == sum(quota.values())
            by_round = paced and remaining[j] == quota[j]
            exact = (j, b) in essential
            assert not (annual or by_round) or exact
            assert not exact or i in today
            trace[i] = dict(
                selected=int(i in today),
                annual_pending=len(pending),
                annual_slots=sum(quota.values()),
                basin_need=need[b],
                round_pending=remaining[j] if paced else "",
                round_slots=quota[j] if paced else "",
                annual_forced=int(annual),
                round_forced=int(by_round) if paced else "",
                forced_exact=int(exact),
            )
        # Discard all tentative choices for future files.
        for i in today:
            b = roster[i].basin
            need[b] = max(0, need[b] - 1)
            quota[roster[i].pool] -= 1
        pending -= block
    assert not pending and not any(need.values()) and not any(quota.values())
    selected = {i for i in idx if trace[i]["selected"]}
    assert len(selected) == sum(start.values())
    assert min(sum(roster[i].basin == b for i in selected) for b in need) >= FLOOR
    assert Counter(roster[i].pool for i in selected) == Counter(start)
    return trace


def schedules(network, budget):
    """Yield the annual workload and the alternative distributions across the six rounds."""
    yield "annual", {ALL: budget}
    if network == "primary":
        yield "ten_each", {j: 10 for j in ROUNDS}
    else:
        # On the additional rivers, two places in each round use 12 of 14 reviews. Try every
        # pair of rounds that could receive the two remaining places.
        for x, y in itertools.combinations(ROUNDS, 2):
            yield f"extra_{x}{y}", {j: 2 + int(j in (x, y)) for j in ROUNDS}


def totals(a, s):
    """Summarise selected visits and the time from each decision to its sample."""
    rounds = Counter(int(a[i]["round"]) for i in s)
    leads = [int(a[i]["lead_days"]) for i in s]
    return dict(
        reviews=len(s),
        stations=len({a[i]["station"] for i in s}),
        basins=len({a[i]["basin"] for i in s}),
        after_within=sum(a[i]["prior_high"] == "0" for i in s),
        transitions=sum(int(a[i]["new"]) for i in s),
        other_high=sum(int(a[i]["other"]) for i in s),
        all_high=sum(int(a[i]["high"]) for i in s),
        transition_dates=len({a[i]["target_date"] for i in s if a[i]["new"] == "1"}),
        first_four=sum(rounds[j] for j in ROUNDS[:4]),
        last_two=rounds[5] + rounds[6],
        **{f"round_{j}": rounds[j] for j in ROUNDS},
        lead_min=min(leads, default=""),
        lead_median=statistics.median(leads) if s else "",
        lead_max=max(leads, default=""),
    )


def reference_totals(a, selected):
    """Use the same field names and round order as the independent calculation."""
    t = totals(a, selected)
    return dict(
        n=t["reviews"],
        transitions=t["transitions"],
        other=t["other_high"],
        high=t["all_high"],
        stations=t["stations"],
        dates_with_transition=t["transition_dates"],
        by_round=[t[f"round_{j}"] for j in ROUNDS],
    )


def score_stats(a, idx, policy):
    """Compare provisional and released priorities across all records in the given rows."""
    col, _ = POLICIES[policy]
    live = [released(a[i], policy) for i in idx]
    future = [provisional(a[i], policy) for i in idx]
    diff = [x - y for x, y in zip(live, future)]

    def mean(values):
        """Return the average in the original units after removing the integer scale."""
        return round(sum(values) / (SCALE * len(idx)), 12)

    return dict(
        files=len(idx),
        mean_raw_score=mean(fixed(a[i][col]) for i in idx),
        mean_base_high=mean(fixed(a[i]["base_high"]) for i in idx),
        mean_live=mean(live),
        mean_provisional=mean(future),
        mean_difference=mean(diff),
        mean_absolute_difference=mean(abs(v) for v in diff),
        below=sum(v < 0 for v in diff),
        tied=diff.count(0),
        above=sum(v > 0 for v in diff),
    )


def summarize(a, idx, trace, waiting, paced):
    """Count outcomes, overlap with waiting and reviews forced by each constraint."""
    selected = {i for i in idx if trace[i]["selected"]}
    overlap = waiting & selected
    result = totals(a, selected)
    result.update(
        overlap_waiting=len(overlap),
        transitions_shared_waiting=sum(int(a[i]["new"]) for i in overlap),
        transition_dates_possible=len({a[i]["target_date"] for i in idx if a[i]["new"] == "1"}),
        transitions_possible=sum(int(a[i]["new"]) for i in idx),
    )
    for k in ("annual_forced", "round_forced", "forced_exact"):
        forced = {i for i in selected if trace[i][k]}
        t = totals(a, forced)
        for suffix, field in [
            ("", "reviews"),
            ("_transitions", "transitions"),
            ("_high", "all_high"),
            ("_transition_dates", "transition_dates"),
        ]:
            result[k + suffix] = t[field] if k != "round_forced" or paced else ""
    return result


def paced_ranges(summary):
    """Return the minimum, median and maximum across schedules that set round quotas."""
    for network in INPUTS:
        for period in ("both", *YEARS):
            for policy in POLICIES:
                rows = [
                    r
                    for r in summary
                    if r["network"] == network
                    and r["period"] == period
                    and r["policy"] == policy
                    and r["schedule"] != "annual"
                ]
                if not rows:
                    continue
                for col in (
                    "transitions",
                    "other_high",
                    "all_high",
                    "stations",
                    "transition_dates",
                    "annual_forced",
                    "round_forced",
                    "forced_exact",
                    "round_forced_transitions",
                    "overlap_waiting",
                    "after_within",
                    "first_four",
                    "last_two",
                ):
                    v = [r[col] for r in rows]
                    yield dict(
                        network=network,
                        period=period,
                        policy=policy,
                        schedules=len(rows),
                        measure=col,
                        minimum=min(v),
                        median=statistics.median(v),
                        maximum=max(v),
                    )


def benchmark(a, network, schedule, policy, trace, ref):
    """Check the reconstructed selections and counts against earlier computations."""
    chosen = {i for i, t in trace.items() if t["selected"]}
    compulsory = {i for i, t in trace.items() if t["annual_forced"]}
    if schedule == "annual":
        if policy != "waiting":
            assert chosen == {i for i, r in enumerate(a) if r[policy] == "1"}
        elif network == "transfer":
            for y in YEARS:
                ordered = sorted(
                    (i for i, r in enumerate(a) if r["year"] == y),
                    key=lambda i: a[i]["release"],
                )
                assert a[ordered[-15]]["release"] < a[ordered[-14]]["release"]
                assert chosen.intersection(ordered) == set(ordered[-14:])
        if ref and (policy != "waiting" or network == "transfer"):
            expected = (
                ref["defer_until_required"] if policy == "waiting" else ref["policies"][policy]
            )
            assert reference_totals(a, chosen) == expected["chosen"]
            assert reference_totals(a, compulsory) == expected["all_pending_required"]
            assert {y: sum(a[i]["year"] == y for i in compulsory) for y in YEARS} == expected[
                "required_by_year"
            ]
            if policy != "waiting":
                assert (
                    score_stats(a, list(range(len(a))), policy)["below"]
                    == expected["score_below_own_provisional"]
                )
            else:
                assert (
                    sum(a[i]["concentration"] == "1" for i in chosen)
                    == expected["overlap_with_concentration"]
                )
    elif ref and network == "transfer" and policy != "waiting":
        assert reference_totals(a, chosen) == ref["paced_extra_rounds"][schedule[-2:]][policy]


def write_csv(name, rows):
    """Write one private timing table using the first row to determine column order."""
    with (ROOT / "tables" / f"timing_{name}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(paper):
    """Run the schedules, verify the results and write the tables and check summary."""
    if not __debug__:
        raise RuntimeError("Run without -O to enable verification.")
    for d in ("tables", "checks"):
        (ROOT / d).mkdir(exist_ok=True)
    ref_path = paper / "verification" / "independent.json"
    ref = json.loads(ref_path.read_text()) if ref_path.exists() else {}
    audit = dict(
        python=sys.version.split()[0],
        networkx=nx.__version__,
        seed=SEED,
        floor_per_basin_year=FLOOR,
        exhaustive_small_cases=test_small_allocations(),
        exact_decimal_scale=SCALE,
        original_rule_files_matched=0,
        reviewer_checks_available=bool(ref),
        reviewer_paced_summaries_matched=0,
        networks={},
    )
    tables = defaultdict(list)
    for network, (folder, budget, digest) in INPUTS.items():
        src = paper / "Analysis" / folder / "tables" / "decisions.csv"
        a = read_data(src, digest)
        periods = {y: [i for i, r in enumerate(a) if r["year"] == y] for y in YEARS}
        periods = {"both": list(range(len(a))), **periods}
        observed = reference_totals(a, periods["both"])
        if ref:
            assert observed == ref[network]["observed"] and digest == ref[network]["sha256"]
        audit["networks"][network] = dict(
            source_sha256=digest,
            annual_budget=budget,
            observed=observed,
            lead_days_range=[
                min(int(r["lead_days"]) for r in a),
                max(int(r["lead_days"]) for r in a),
            ],
            policy_years_verified=0,
        )
        dates = defaultdict(set)
        for i, r in enumerate(a):
            if int(r["new"]):
                dates[r["target_date"]].add(i)
        for policy in POLICIES:
            if policy != "waiting":
                for period, idx in periods.items():
                    tables["scores"].append(
                        dict(
                            network=network,
                            policy=policy,
                            period=period,
                            **score_stats(a, idx, policy),
                        )
                    )
        # Run waiting first to measure how many selections each other rule shares with a
        # policy that simply delays reviews whenever feasible.
        for schedule, start in schedules(network, budget):
            assert sum(start.values()) == budget
            paced = schedule != "annual"
            waiting = set()
            for policy in POLICIES:
                if paced and policy == "equal":
                    continue
                meta = dict(network=network, schedule=schedule, policy=policy)
                trace = {}
                for y in YEARS:
                    trace.update(replay(a, periods[y], policy, start))
                    audit["networks"][network]["policy_years_verified"] += 1
                selected = {i for i, t in trace.items() if t["selected"]}
                if policy == "waiting":
                    waiting = selected
                benchmark(a, network, schedule, policy, trace, ref.get(network))
                if not paced and policy != "waiting":
                    audit["original_rule_files_matched"] += len(a)
                if ref and paced and network == "transfer" and policy != "waiting":
                    audit["reviewer_paced_summaries_matched"] += 1
                for period, idx in periods.items():
                    tables["summary"].append(
                        dict(**meta, period=period, **summarize(a, idx, trace, waiting, paced))
                    )
                for d, ids in sorted(dates.items()):
                    tables["transition_dates"].append(
                        dict(
                            **meta,
                            target_date=d,
                            observed=len(ids),
                            transitions=len(ids & selected),
                            annual_forced=sum(trace[i]["annual_forced"] for i in ids),
                            round_forced=(
                                sum(trace[i]["round_forced"] for i in ids) if paced else ""
                            ),
                            forced_exact=sum(trace[i]["forced_exact"] for i in ids),
                        )
                    )
                for i, r in enumerate(a):
                    record = {
                        k: r[k]
                        for k in (
                            "year",
                            "station",
                            "basin",
                            "round",
                            "release",
                            "target_date",
                            "lead_days",
                            "prior_high",
                            "new",
                            "other",
                            "high",
                            "tiebreak",
                        )
                    }
                    tables["decisions"].append(
                        dict(
                            **meta,
                            **record,
                            **trace[i],
                            selected_waiting=int(i in waiting),
                            live_value=released(r, policy) / SCALE,
                            provisional_value=provisional(r, policy) / SCALE,
                        )
                    )
    tables["ranges"] = list(paced_ranges(tables["summary"]))
    for name, rows in tables.items():
        write_csv(name, rows)
    audit["table_rows"] = {k: len(rows) for k, rows in tables.items()}
    audit["passed"] = True
    (ROOT / "checks" / "timing_verification.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser().resolve())
