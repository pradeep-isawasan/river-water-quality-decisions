"""Separate the effects of ranking records and giving transitions extra priority.

Read the simulated decision tables for both networks. The first comparison keeps logistic
predictions fixed and changes the priorities applied to current and future records. The
second asks how well different scores order visits that might compete for a review. The
driver saves four tables and a verification summary.
"""

from pathlib import Path
import csv, hashlib, json, sys
from collections import Counter, defaultdict
from itertools import product
from decimal import Decimal
from datetime import date
import math

root = Path(__file__).resolve().parents[1]
files = {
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


def save(rows, name):
    """Write one comparison table with the column order of the first row."""
    with (root / "tables" / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def cluster(x, keys):
    """Group row numbers by the requested fields. An empty list puts all visits together."""
    out = defaultdict(list)
    for i, r in enumerate(x):
        out[tuple(r[k] for k in keys)].append(i)
    return out


def total(x, ii, col):
    """Count visits with a flag in column col among the row numbers in ii."""
    return sum(int(x[i][col]) for i in ii)


def measures(x, ii):
    """Summarise outcomes, station coverage and timing for the selected rows."""
    return dict(
        reviews=len(ii),
        after_within=len(ii) - total(x, ii, "prior_high"),
        transitions=total(x, ii, "new"),
        other_high=total(x, ii, "other"),
        all_high=total(x, ii, "high"),
        stations=len(set(x[i]["station"] for i in ii)),
        after_six_hits=sum(int(x[i]["new"]) * int(x[i]["clear6"]) for i in ii),
        first_four=sum(int(x[i]["round"]) <= 4 for i in ii),
        last_round=sum(int(x[i]["round"]) == 6 for i in ii),
    )


def replay(x, budget, live, future):
    """Rebuild the logistic shortlist with separate weights for current and future visits."""
    # Within each basin select outstanding minimum first. Fill other slots
    # by descending value. Hash rank is fixed across all four tests.
    take = set()
    for (year,), idx in sorted(cluster(x, ["year"]).items()):
        needed = {x[i]["basin"]: 2 for i in idx}
        remaining = set(idx)
        left = budget
        for when in sorted(set(x[i]["release"] for i in idx)):
            now = {i for i in remaining if x[i]["release"] == when}

            def key(i):
                """Return the priority in descending order and a stable rank to break ties."""
                r = x[i]
                if i in now:
                    v = Decimal(r["logit"]) * (live if r["prior_high"] == "0" else 1)
                else:
                    v = Decimal(r["base_high"]) + (future - 1) * Decimal(r["base_new"])
                return -v, int(r["tiebreak"])

            order = sorted(remaining, key=key)
            trial = {
                i
                for b, k in needed.items()
                for i in [j for j in order if x[j]["basin"] == b][:k]
            }
            assert len(trial) == sum(needed.values()) <= left <= len(order)
            trial.update([i for i in order if i not in trial][: left - len(trial)])
            done = trial & now
            assert len(trial) == left
            take.update(done)
            left -= len(done)
            remaining -= now
            for i in done:
                b = x[i]["basin"]
                needed[b] = max(0, needed[b] - 1)
        assert not remaining and not any(needed.values()) and not left
        assert len(take.intersection(idx)) == budget
    return take


def compare(x, network, ref):
    """Count the visits gained or lost when one or both weights change."""
    rows = []
    lost = []
    lists = {}
    # Weight one values all high readings equally. Weight three makes a transition worth three
    # times as much as a repeat high. Vary each weight separately.
    for live, future in product([1, 3], repeat=2):
        s = replay(x, files[network][1], live, future)
        lists[live, future] = s
        if live == future:
            policy = "equal" if live == 1 else "priority"
            assert s == {i for i, r in enumerate(x) if int(r[policy])}
        for period in ["both", "2024", "2025"]:
            ii = {i for i in s if period == "both" or x[i]["year"] == period}
            r = measures(x, ii)
            if period == "both":
                expected = ref["logistic_weights"][f"released_{live}_future_{future}"]
                for a, b in [
                    ("reviews", "n"),
                    ("transitions", "transitions"),
                    ("other_high", "other"),
                    ("stations", "stations"),
                ]:
                    assert r[a] == expected[b]
            rows.append(dict(network=network, period=period, released=live, future=future, **r))
    for first, second in [
        ((1, 1), (3, 1)),
        ((1, 1), (1, 3)),
        ((1, 1), (3, 3)),
        ((3, 1), (3, 3)),
        ((1, 3), (3, 3)),
    ]:
        for period in ["both", "2024", "2025"]:
            roster = {i for i, r in enumerate(x) if period == "both" or r["year"] == period}
            a, b = lists[first] & roster, lists[second] & roster
            for k in ["new", "other", "high"]:
                # Only visits present on one list can contribute to a gain or loss. Net change
                # alone can hide exchanges in both directions.
                plus = total(x, b - a, k)
                minus = total(x, a - b, k)
                lost.append(
                    dict(
                        network=network,
                        period=period,
                        from_live=first[0],
                        from_future=first[1],
                        to_live=second[0],
                        to_future=second[1],
                        measure=k,
                        gained=plus,
                        lost=minus,
                        net=plus - minus,
                        changed_pairs=len(b - a),
                    )
                )
    return rows, lost


def ranking(x, network, ref):
    """Measure how often a transition receives the higher score and reaches the shortlist."""
    scores = {"history": "history_score", "concentration": "ridge", "priority": "logit"}
    concord = []
    slots = []
    for period in ["both", "2024", "2025"]:
        a = [
            r for r in x if r["prior_high"] == "0" and (period == "both" or period == r["year"])
        ]
        for match, keys in [
            ("all", []),
            ("same_release", ["release"]),
            ("same_release_basin", ["release", "basin"]),
        ]:
            groups = cluster(a, keys)
            # The unrestricted two-year comparison includes cross-year pairs.
            # Restricted comparisons never join years because release includes year.
            counts = Counter()
            units = Counter()
            for key, g in groups.items():
                case = [i for i in g if a[i]["new"] == "1"]
                noncase = [i for i in g if a[i]["new"] == "0"]
                pairs = list(product(case, noncase))
                if not pairs:
                    continue
                counts["pairs"] += len(pairs)
                counts["mixed_groups"] += 1
                for p, col in scores.items():
                    # Work in half points. A correct ordering earns two, a tie earns one.
                    # Divide by two when converting to a proportion.
                    twice = sum(
                        2 * (float(a[i][col]) > float(a[j][col]))
                        + (float(a[i][col]) == float(a[j][col]))
                        for i, j in pairs
                    )
                    counts[p] += twice
                    units[p] += twice / (2 * len(pairs))
                    counts[p + "_ties"] += sum(a[i][col] == a[j][col] for i, j in pairs)
            out = dict(
                network=network,
                period=period,
                match=match,
                visits=len(a),
                events=total(a, range(len(a)), "new"),
                groups=len(groups),
                mixed=counts["mixed_groups"],
                pairs=counts["pairs"],
            )
            for p, col in scores.items():
                out[p] = counts[p] / (2 * counts["pairs"]) if counts["pairs"] else None
                out[p + "_ties"] = counts[p + "_ties"]
                # This average gives each mixed group equal weight. The overall proportion
                # above gives each pair equal weight, so large groups can have more influence.
                out[p + "_equal_group"] = (
                    units[p] / counts["mixed_groups"] if counts["mixed_groups"] else None
                )
                if period == "both" and p != "priority":
                    prev = ref["concordance"][match]
                    assert out["pairs"] == prev["pairs"] and math.isclose(
                        out[p], prev[col], abs_tol=1e-12
                    )
            concord.append(out)
        for rule in ["history", "concentration", "priority"]:
            for match, keys in [
                ("release_only", ["release"]),
                ("release_basin", ["release", "basin"]),
            ]:
                tall = Counter()
                for key, g in cluster(a, keys).items():
                    n = len(g)
                    # Keep the number of reviews assigned by this rule. Only the order in
                    # which the visits fill those places changes.
                    k = total(a, g, rule)
                    h = total(a, g, "new")
                    selected = {}
                    for p, col in scores.items():
                        chosen = set(
                            sorted(g, key=lambda i: (-float(a[i][col]), int(a[i]["tiebreak"])))[
                                :k
                            ]
                        )
                        selected[p] = chosen
                        tall[p] += total(a, chosen, "new")
                        if match == "release_basin":
                            assert chosen == {i for i in g if a[i][rule + "__" + p] == "1"}
                    # When all or none of these visits receive reviews, even a perfect ranking
                    # cannot change the count. Mixed outcomes and some free choice are both
                    # necessary.
                    H = selected["history"]
                    M = selected["concentration"]
                    tall.update(
                        groups=1,
                        visits=n,
                        reviews=k,
                        transitions=h,
                        partial=int(0 < k < n),
                        mixed_partial=int(0 < k < n and 0 < h < n),
                        reviews_in_mixed_partial=k if 0 < k < n and 0 < h < n else 0,
                        different_lists=int(H != M),
                        different_hit_counts=int(total(a, H, "new") != total(a, M, "new")),
                        exchanges=len(M - H),
                        gained=total(a, M - H, "new"),
                        lost=total(a, H - M, "new"),
                        hindsight_min=max(0, k - (n - h)),
                        hindsight_max=min(k, h),
                        random_expected=k * h / n,
                    )
                if match == "release_basin" and period == "both" and rule in ref["matched"]:
                    assert all(
                        math.isclose(tall[k], v, abs_tol=1e-10)
                        for k, v in ref["matched"][rule].items()
                    )
                slots.append(
                    dict(network=network, period=period, schedule=rule, match=match, **tall)
                )
    return concord, slots


def main(paper):
    """Check both networks against the independent calculation and export the comparisons."""
    checks = {}
    results = [[], [], [], []]
    original = json.loads((paper / "verification/independent.json").read_text())
    for network, (folder, budget, digest) in files.items():
        fp = paper / "Analysis" / folder / "tables/decisions.csv"
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == digest
        with fp.open() as f:
            x = list(csv.DictReader(f))
        assert all(r["release"] < r["target_date"] for r in x)
        assert all(int(r["new"]) == int(r["high"]) * (1 - int(r["prior_high"])) for r in x)
        y = original[network]
        for out, ls in zip(results, (*compare(x, network, y), *ranking(x, network, y))):
            out.extend(ls)
        checks[network] = dict(
            sha256=digest,
            n=len(x),
            budget_each_year=budget,
            prior_within=sum(r["prior_high"] == "0" for r in x),
            both_archived_logistic_lists_verified=True,
            all_matched_selections_verified=True,
            reviewer_results_reproduced=True,
        )
    for label, ls in zip(
        [
            "priority_factorial",
            "priority_changes",
            "ranking_concordance",
            "ranking_opportunity",
        ],
        results,
    ):
        save(ls, label)
    (root / "checks" / "ranking_priority.json").write_text(json.dumps(checks, indent=2) + "\n")
    print("Independent ranking and priority checks passed.")


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Keep Python assertions enabled")
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else root.parents[1])
