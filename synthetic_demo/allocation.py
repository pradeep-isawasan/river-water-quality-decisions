"""Select station records before sampling, then check the later results."""

from collections import Counter, defaultdict
from datetime import timedelta
from hashlib import sha256

import numpy as np

from synthetic import SEED

# Annual review counts for this fictional example. The floor applies to each basin.
CAPACITY = {"development": 22, "transfer": 11}
FLOOR = 2
RANKS = ("history", "logistic", "concentration")
RULES = (*RANKS, "equal", "waiting")


def booking_day(row, weekday):
    """Return the decision date for this record.

    Daily reviews happen on release. Weekly reviews wait for the chosen
    weekday (Monday is 0), except at the opening on 31 December.
    """
    date = row["release"].date()
    if weekday is None or date.year != row["year"]:
        return date
    return date + timedelta(days=(weekday - date.weekday()) % 7)


def priority(row, policy):
    """Return the score for a record available now and its earlier reserve score.

    The three main rules triple today's score after a result within limits.
    A future record gets its station's historical high rate plus twice its
    transition rate. The equal rule removes both adjustments. The waiting
    rule gives every future record priority over today's records.
    """
    if policy == "waiting":
        return 0.0, 1.0
    extra = 0 if policy == "equal" else 2
    risk = row["logistic" if policy == "equal" else policy]
    return (
        risk * (1 + extra * (1 - row["prior_high"])),
        row["base_high"] + extra * row["base_transition"],
    )


def allocate(days, basins, ties, current, reserve, capacity):
    """Return the indices selected for one network in one year.

    The roster fixes how many records each basin will have. On each decision
    date, rank today's scores alongside estimates for later records. Only
    today's decisions become final. A place reserved for a later record can
    be reassigned when more information arrives.
    """
    records_by_day = defaultdict(list)
    for i, day in enumerate(days):
        records_by_day[day].append(i)

    remaining = capacity
    basin_shortfall = dict.fromkeys(basins, FLOOR)
    pending = set(range(len(days)))
    chosen = set()
    for day in sorted(records_by_day):
        now = set(records_by_day[day])
        order = sorted(
            pending, key=lambda i: (-(current[i] if i in now else reserve[i]), ties[i])
        )

        # Meet outstanding basin minimums first, then use the highest
        # remaining scores across all basins to fill the annual plan.
        plan = set()
        for basin, count in basin_shortfall.items():
            eligible = [i for i in order if basins[i] == basin]
            assert len(eligible) >= count
            plan.update(eligible[:count])
        assert len(plan) <= remaining
        free = remaining - len(plan)
        plan.update([i for i in order if i not in plan][:free])
        assert len(plan) == remaining

        # Today is the only chance to review these records. Remove every
        # record considered today, but count only the chosen ones as used.
        selected_today = plan & now
        chosen.update(selected_today)
        for i in selected_today:
            basin = basins[i]
            basin_shortfall[basin] = max(0, basin_shortfall[basin] - 1)
        remaining -= len(selected_today)
        pending -= now
        assert sum(basin_shortfall.values()) <= remaining <= len(pending)
    assert len(chosen) == capacity and not any(basin_shortfall.values())
    return chosen


def replay(rows, weekday=None, bootstrap=False, *, reserve_factor=1.0, match_status=True):
    """Compare allocations and rankings for one network and year.

    First let each rule choose its own records. Then keep its review count
    per group fixed and let each ranking choose which records fill the places.
    Return decision dates, independent selections, matched selections and
    the groups used for matching. Each resampled copy has its own row index.
    """
    if not np.isfinite(reserve_factor) or reserve_factor <= 0:
        raise ValueError("A positive finite reservation multiplier is required.")
    net = rows[0]["network"]
    assert all((r["year"], r["network"]) == (rows[0]["year"], net) for r in rows)
    capacity = CAPACITY[net]
    days = [booking_day(r, weekday) for r in rows]
    assert all(day < r["target"].date() for day, r in zip(days, rows))
    basins = [r["basin"] for r in rows]

    # Give tied scores a reproducible order shared by every rule.
    ties = [
        (sha256(f"{SEED}|{r['year']}|{r['station']}|{r['visit']}".encode()).hexdigest(), i)
        for i, r in enumerate(rows)
    ]
    cohorts = defaultdict(list)
    for i, r in enumerate(rows):
        cohorts[days[i], basins[i], r["prior_high"] if match_status else None].append(i)

    # Only these two rankings enter the station resampling comparison.
    ranks = ("history", "concentration") if bootstrap else RANKS
    independent = {}
    for rule in ranks if bootstrap else RULES:
        live, reserve = zip(*(priority(r, rule) for r in rows))
        reserve = [reserve_factor * value for value in reserve]
        independent[rule] = allocate(days, basins, ties, live, reserve, capacity)

    # With previous status fixed, the same multiplier applies to the whole
    # group. When both statuses can compete, keep the original weighting.
    matched = {}
    for ranking in ranks:
        priority_scores = [
            r[ranking] if match_status else priority(r, ranking)[0] for r in rows
        ]
        order = [
            sorted(indices, key=lambda i: (-priority_scores[i], ties[i]))
            for indices in cohorts.values()
        ]
        for schedule in ranks:
            chosen = set()
            # For example, if history used two places here, each ranking
            # takes its top two records from the same group.
            original_selection = independent[schedule]
            for indices in order:
                count = len(original_selection.intersection(indices))
                chosen.update(indices[:count])
            assert len(chosen) == capacity
            if ranking == schedule:
                assert chosen == original_selection
            matched[schedule, ranking] = chosen
    return days, independent, matched, list(cohorts.values())


def outcome(rows, chosen):
    """Count reviews, distinct stations and later outcomes on a fixed shortlist."""
    subset = [rows[i] for i in sorted(chosen)]
    return dict(
        reviews=len(subset),
        stations=len({r["station"] for r in subset}),
        transitions=sum(r["transition"] for r in subset),
        all_high=sum(r["high"] for r in subset),
        after_within=sum(1 - r["prior_high"] for r in subset),
    )


def bounds(rows, chosen, groups):
    """Find the fewest and most transitions possible with these review counts.

    If two of three records can be reviewed and only one is a transition,
    the range is zero to one. Random selection averages 2/3 of a transition.
    """
    lower = upper = 0
    chance = 0.0
    for indices in groups:
        n = len(indices)
        events = sum(rows[i]["transition"] for i in indices)
        slots = len(chosen.intersection(indices))
        lower += max(0, events + slots - n)
        upper += min(events, slots)
        chance += events * slots / n
    return dict(minimum=lower, maximum=upper, random_mean=chance)


def paired_draws(data, repetitions):
    """Draw stations within each basin with replacement and replay both years.

    Keep the fitted scores fixed. Each draw uses the same sampled stations
    for both methods. Positive differences favour the concentration forecast.
    """
    rng = np.random.default_rng(SEED + 1)
    strata = [np.sort(g.station.unique()) for _, g in data.groupby("basin")]
    years = [year.to_dict("records") for _, year in data.groupby("year")]
    for iteration in range(repetitions):
        copies = Counter(s for ids in strata for s in rng.choice(ids, len(ids), replace=True))
        differences = Counter()
        for annual in years:
            rows = [r for r in annual for _ in range(copies[r["station"]])]
            assert len(rows) == len(annual)
            _, independent, matched, _ = replay(rows, bootstrap=True)
            for schedule in ["independent", "history", "concentration"]:
                for policy, sign in (("concentration", 1), ("history", -1)):
                    chosen = (
                        independent[policy]
                        if schedule == "independent"
                        else matched[schedule, policy]
                    )
                    differences[schedule] += sign * sum(rows[i]["transition"] for i in chosen)
        yield dict(draw=iteration + 1, **differences)
