"""Estimate how much a comparison changes when different stations are represented.

Draw stations with replacement within each basin. A repeated station brings all its visits
in both years. Apply both selection rules to the same draw and calculate the difference in
flagged outcomes. The issued predictions stay fixed throughout.

The main calculation reallocates the available reviews for every draw. A second calculation
keeps the original selections, which can change the workload when a selected station is
repeated. The output table reports both sets of intervals.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
import sys
from pathlib import Path

import numba
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SEED = 20261212
B = 10_000
FLOOR = 2
NETWORKS = (
    ("primary", "primary", 50, 60),
    ("transfer", "transfer", 12, 14),
)
SCORES = {"history": "history_score", "priority": "logit", "concentration": "ridge"}
POLICIES = (*SCORES, "equal", "waiting")
ENDPOINTS = ("transitions", "other_high", "all_high")
CONTRASTS = (
    ("independent", "concentration", "history"),
    ("history_schedule", "history__concentration", "history"),
    ("concentration_schedule", "concentration", "concentration__history"),
    ("logistic_schedule", "priority__concentration", "priority__history"),
    ("priority_change", "priority", "equal"),
    ("concentration_vs_waiting", "concentration", "waiting"),
    ("history_vs_waiting", "history", "waiting"),
)


def digest(x):
    """Return a fingerprint for a file or an array converted to bytes."""
    return hashlib.sha256(x).hexdigest()


def rosters(q, n):
    """Store original station counts in row zero and one draw in each later row."""
    stations = q[["station", "basin"]].drop_duplicates().sort_values(["basin", "station"])
    assert len(stations) == stations.station.nunique() == n
    rng = np.random.default_rng(SEED)
    samples = []
    sizes = {}
    for basin, group in stations.groupby("basin", sort=True):
        k = len(group)
        sizes[basin] = k
        copies = rng.multinomial(k, np.full(k, 1.0 / k), size=B)
        assert (copies.sum(axis=1) == k).all()
        samples.append(copies)
    draws = np.vstack([np.ones(n, dtype=np.int16), np.column_stack(samples)]).astype(np.int16)
    return pd.Index(stations.station), draws, sizes


def restore_values(q):
    """Recover the risk and planning values that were rounded when writing CSV files."""
    q = q.copy()
    # Each concentration risk was a fraction of 300 paired forecast errors. Recovering its
    # integer numerator avoids breaking a tie through decimal rounding.
    count = np.rint(300 * q.ridge)
    assert np.allclose(q.ridge, count / 300, atol=6e-13, rtol=0)
    q["ridge"] = count / 300
    # At the 2024 opening all stations had 17 released pairs. Add only pairs
    # released before the next opening, which omits two late transfer results.
    annual = q[q.year == 2024]
    prior = (
        (
            pd.to_datetime(annual.target_date) + pd.Timedelta(days=7)
            <= pd.Timestamp("2024-12-31")
        )
        .groupby(annual.station)
        .sum()
    )
    for year, g in q.groupby("year"):
        once = g.drop_duplicates("station").set_index("station")
        n = 17 + prior * (year == 2025)
        for name in ("high", "new"):
            raw = once["raw_" + name]
            events = (n * raw).round()
            assert np.allclose(events / n, raw, atol=6e-13, rtol=0)
            original = (events + 4 * (events.sum() / n.sum())) / (n + 4)
            value = g.station.map(original)
            assert np.allclose(value, g["base_" + name], atol=6e-13, rtol=0)
            q.loc[g.index, "base_" + name] = value
    return q


def inputs(g, policy):
    """Build priorities for records released today and estimates for the remaining visits."""
    if policy == "waiting":
        return np.zeros(len(g)), np.ones(len(g))
    premium = 0 if policy == "equal" else 2
    live = g[SCORES.get(policy, "logit")] * (1 + premium * (1 - g.prior_high))
    provisional = g.base_high + premium * g.base_new
    return live.to_numpy(), provisional.to_numpy()


def make_order(day, tie, live, provisional):
    """Sort the pending visits for each review date, using current scores only on release."""
    result = np.full((day.max() + 1, len(day)), -1, dtype=np.int32)
    for d in range(len(result)):
        ix = np.flatnonzero(day >= d)
        score = np.where(day[ix] == d, live[ix], provisional[ix])
        result[d, : len(ix)] = ix[np.lexsort((tie[ix], -score))]
    return result


@numba.njit(cache=False)
def allocate(order, day, basin, copies, budget, k, floor):
    """Allocate reviews by counting copies of each visit in each draw.

    Each row of copies represents one roster. A column gives the number of times that
    visit occurs. Reserve enough places for every basin minimum and let the other copies
    compete for the remaining places. Only the current group can spend a review today.
    """
    selected = np.zeros_like(copies)
    need = np.empty(k, dtype=np.int32)
    planned = np.empty(k, dtype=np.int32)
    for b in range(len(copies)):
        need[:] = floor
        left = budget
        for d in range(len(order)):
            if left == 0:
                break
            # The tentative plan starts with the actual minimum still needed in each basin.
            # Reconsider reservations for future dates at each release.
            planned[:] = need
            reserve = need.sum()
            free = left - reserve
            assert free >= 0
            for i in order[d]:
                if i < 0 or reserve + free == 0:
                    break
                available = copies[b, i]
                if available == 0:
                    continue
                j = basin[i]
                mandatory = min(planned[j], available)
                optional = min(free, available - mandatory)
                planned[j] -= mandatory
                reserve -= mandatory
                free -= optional
                # Only visits released on this date reduce the actual workload left for the
                # year.
                if day[i] == d:
                    take = mandatory + optional
                    selected[b, i] = take
                    left -= take
                    need[j] = max(0, need[j] - take)
            assert reserve == 0 and free == 0
        assert left == 0 and need.sum() == 0
    return selected


def rematch(g, copies, flags):
    """Keep each draw's review count by release, basin and prior status, then rerank."""
    cohorts = list(g.groupby(["release", "basin", "prior_high"]).indices.values())
    for schedule in SCORES:
        quotas = [flags[schedule][:, ix].sum(axis=1) for ix in cohorts]
        for ranking, col in SCORES.items():
            picked = np.zeros_like(copies)
            value, tie = g[col].to_numpy(), g.tiebreak.to_numpy()
            for ix, quota in zip(cohorts, quotas):
                remaining = quota.copy()
                for i in ix[np.lexsort((tie[ix], -value[ix]))]:
                    picked[:, i] = np.minimum(copies[:, i], remaining)
                    remaining -= picked[:, i]
                assert (remaining == 0).all()
            if schedule == ranking:
                assert np.array_equal(picked, flags[schedule])
            flags[schedule + "__" + ranking] = picked


def compare_solver(source, g, copies, flags, budget, ids):
    """Check a few draws with the original solver by expanding them into visits."""
    spec = importlib.util.spec_from_file_location("original_models", source)
    models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(models)
    for b in ids:
        ix = np.repeat(np.arange(len(g)), copies[b])
        slots = g.iloc[ix].reset_index(drop=True)
        rep = slots.groupby("tiebreak").cumcount().to_numpy()
        tie = slots.tiebreak.to_numpy() * len(g) + rep
        minima = {name: FLOOR for name in g.basin.unique()}
        for policy in POLICIES:
            live, provisional = inputs(slots, policy)
            choice = models.solve(
                slots[["basin", "release"]], budget, minima, live, provisional, tie
            )
            folded = np.bincount(ix, weights=choice, minlength=len(g))
            assert np.array_equal(folded, flags[policy][b]), (policy, b)


def annual(source, g, stations, draws, budget, ids):
    """Return outcomes and workload checks for recalculated and fixed selections in one year."""
    g = g.reset_index(drop=True)
    station = stations.get_indexer(g.station)
    assert (station >= 0).all()
    # Expand station counts across visits without physically duplicating the data rows.
    copies = np.ascontiguousarray(draws[:, station])
    assert (copies.sum(axis=1) == len(g)).all()
    day, dates = pd.factorize(g.release, sort=True)
    basin, basins = pd.factorize(g.basin, sort=True)
    tie = g.tiebreak.to_numpy()
    assert np.array_equal(np.sort(tie), np.arange(len(g)))
    flags = {}
    for policy in POLICIES:
        order = make_order(day, tie, *inputs(g, policy))
        flags[policy] = allocate(order, day, basin, copies, budget, len(basins), FLOOR)
    rematch(g, copies, flags)
    compare_solver(source, g, copies, flags, budget, ids)
    outcomes = g[["new", "other", "high"]].to_numpy(dtype=np.int32)
    scores, frozen, counts, checks, compliant = {}, {}, {}, {}, {}
    for name, pick in flags.items():
        if name != "waiting":
            assert np.array_equal(pick[0], g[name]), (name, g.year.iloc[0])
        assert (pick >= 0).all() and (pick <= copies).all()
        total = pick.sum(axis=1)
        minima = np.column_stack([pick[:, basin == j].sum(axis=1) for j in range(len(basins))])
        assert (total == budget).all() and (minima >= FLOOR).all()
        # Matrix multiplication sums each outcome once per selected copy. In the fixed
        # comparison, every copy inherits the original selection in row zero.
        scores[name] = pick @ outcomes
        frozen[name] = copies @ (pick[0, :, None] * outcomes)
        counts[name] = copies @ pick[0]
        frozen_by_basin = copies @ (
            pick[0, :, None] * np.eye(len(basins), dtype=np.int16)[basin]
        )
        compliant[name] = (counts[name] == budget) & (frozen_by_basin >= FLOOR).all(axis=1)
        checks[name] = dict(
            min_reviews=int(total.min()),
            max_reviews=int(total.max()),
            minimum_by_basin=dict(zip(basins, minima.min(axis=0).tolist())),
        )
    return (
        scores,
        frozen,
        counts,
        compliant,
        dict(release_days=len(dates), verified_flags=len(flags) - 1, allocations=checks),
    )


def interval(values):
    """Take the 2.5th and 97.5th percentiles using observed integer differences."""
    return np.quantile(values, [0.025, 0.975], method="inverted_cdf").astype(int).tolist()


def summarize(network, period, scores, frozen, counts, budget, rows):
    """Add paired differences, interval endpoints and counts of wins and ties to the table."""
    for comparison, first, second in CONTRASTS:
        delta = scores[first] - scores[second]
        fixed = frozen[first] - frozen[second]
        assert np.array_equal(delta[0], fixed[0])
        same = ((counts[first][1:] == budget) & (counts[second][1:] == budget)).sum()
        for j, endpoint in enumerate(ENDPOINTS):
            # Row zero holds the observed result. Only the resampled rosters contribute to the
            # interval.
            paired = delta[1:, j]
            lo, hi = interval(paired)
            flo, fhi = interval(fixed[1:, j])
            rows.append(
                dict(
                    network=network,
                    period=period,
                    contrast=comparison,
                    first=first,
                    second=second,
                    endpoint=endpoint,
                    budget=budget,
                    first_hits=scores[first][0, j],
                    second_hits=scores[second][0, j],
                    net=delta[0, j],
                    lo=lo,
                    hi=hi,
                    draws=B,
                    negative=(paired < 0).sum(),
                    zero=(paired == 0).sum(),
                    positive=(paired > 0).sum(),
                    frozen_lo=flo,
                    frozen_hi=fhi,
                    frozen_both_at_period_budget=same,
                )
            )


def process(paper, network, folder, n, budget, rows):
    """Reuse one network's station draws for both years and combine annual results."""
    base = paper / "Analysis" / folder
    source = base / "code" / "models.py"
    path = base / "tables" / "decisions.csv"
    manifest = json.loads((base / "manifest.json").read_text())["sha256"]
    assert digest(path.read_bytes()) == manifest["tables/decisions.csv"]
    assert digest(source.read_bytes()) == manifest["code/models.py"]
    q = pd.read_csv(path)
    assert set(q.year) == {2024, 2025} and (q.release < q.target_date).all()
    assert len(q) == 12 * n and set(q["round"]) == set(range(1, 7))
    assert not q.duplicated(["year", "station", "round"]).any()
    assert (q.new == q.high * (1 - q.prior_high)).all() and (q.new + q.other == q.high).all()
    assert (q.history_score == q.rate6).all()
    q = restore_values(q)
    stations, draws, sizes = rosters(q, n)
    ids = sorted({0, 1, 2, B, int(draws.max(axis=1).argmax())})
    audit = dict(
        input=str(path.relative_to(paper)),
        input_sha256=digest(path.read_bytes()),
        solver_sha256=digest(source.read_bytes()),
        stations_by_basin=sizes,
        roster_counts_sha256=digest(draws[1:].astype("<i2").tobytes()),
        max_multiplicity=int(draws.max()),
        original_solver_draws_checked=ids,
        slots_per_year=6 * n,
        budget_per_year=budget,
        years={},
    )
    results, feasible = [], []
    for year, g in q.groupby("year"):
        scores, frozen, counts, compliant, checks = annual(
            source, g, stations, draws, budget, ids
        )
        summarize(network, str(year), scores, frozen, counts, budget, rows)
        audit["years"][str(year)] = checks
        results.append((scores, frozen, counts))
        feasible.append(compliant)
    audit["frozen_draws_with_both_policies_meeting_all_annual_constraints"] = {
        label: int(
            np.logical_and.reduce([ok[p][1:] for ok in feasible for p in (p1, p2)]).sum()
        )
        for label, p1, p2 in CONTRASTS
    }
    # Add matching draws across years before taking percentiles. The same station may affect
    # the comparison in both years.
    summed = [{p: a[p] + b[p] for p in a} for a, b in zip(*results)]
    summarize(network, "both", *summed, budget * 2, rows)
    return audit


def main(paper):
    """Write the paired results and a separate record of the sampling and allocation checks."""
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions. Run without -O.")
    rows = []
    audit = dict(
        seed_per_network=SEED,
        draws_per_network=B,
        minimum_per_basin_year=FLOOR,
        percentiles=[2.5, 97.5],
        quantile_method="inverted_cdf",
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            numba=numba.__version__,
        ),
    )
    for args in NETWORKS:
        audit[args[0]] = process(paper, *args, rows)
    table = pd.DataFrame(rows)
    assert (table.negative + table.zero + table.positive == B).all()
    (ROOT / "tables").mkdir(exist_ok=True)
    (ROOT / "checks").mkdir(exist_ok=True)
    table.to_csv(ROOT / "tables" / "capacity_paired.csv", index=False)
    (ROOT / "checks" / "capacity_bootstrap.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(
        table.loc[
            table.period == "both",
            ["network", "contrast", "endpoint", "net", "lo", "hi", "frozen_lo", "frozen_hi"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
