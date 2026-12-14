"""Check the simulated choices using a second implementation.

The study driver passes a temporary study directory. This program reads the newly computed
decision tables, repeats the selection and matching steps and prints a JSON summary for the
driver to save. It reuses the scores, so these checks address decisions given those scores.

A record represents one station's upcoming visit. Its release date is when earlier
laboratory results are assumed available. The annual roster is known, but each score can
influence selection only on its release date.
"""

from pathlib import Path
from collections import defaultdict, Counter
import csv, hashlib, json, sys


inputs = {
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
# Each entry gives the score column and the weights applied to current and future records.
# Weight 3 gives extra priority to transitions.
policies = {
    "history": ("history_score", 3, 3),
    "equal": ("logit", 1, 1),
    "priority": ("logit", 3, 3),
    "concentration": ("ridge", 3, 3),
}


def groups(a, keys):
    """Map each combination of field values to its row positions, in sorted group order."""
    g = defaultdict(list)
    for i, r in enumerate(a):
        g[tuple(r[k] for k in keys)].append(i)
    return dict(sorted(g.items()))


def report(a, idx):
    """Count outcomes, unique stations and sampling rounds among the selected visits."""
    return dict(
        n=len(idx),
        transitions=sum(int(a[i]["new"]) for i in idx),
        other=sum(int(a[i]["other"]) for i in idx),
        high=sum(int(a[i]["high"]) for i in idx),
        stations=len({a[i]["station"] for i in idx}),
        dates_with_transition=len({a[i]["target_date"] for i in idx if a[i]["new"] == "1"}),
        by_round=[sum(a[i]["round"] == str(j) for i in idx) for j in range(1, 7)],
    )


def solve(a, budget, score, live, reserve):
    """Rebuild annual shortlists and count occasions when every remaining record was needed."""
    # Independent implementation, using the stored pre-release station values.
    # Ascending hash rank breaks ties. Only current releases are committed.
    selected = set()
    forced = set()
    split = {}
    below = 0
    for (year,), index in groups(a, ["year"]).items():
        avail = set(index)
        k = budget
        need = {a[i]["basin"]: 2 for i in index}
        for day in sorted({a[i]["release"] for i in index}):
            block = {i for i in avail if a[i]["release"] == day}

            def value(i):
                """Give a pending visit its priority for this decision date."""
                r = a[i]
                # A timing-only placebo defers wherever feasible, with no risk input.
                if score is None:
                    return int(i not in block)
                if i in block:
                    return float(r[score]) * (1 if int(r["prior_high"]) else live)
                return float(r["base_high"]) + (reserve - 1) * float(r["base_new"])

            if score is not None:
                below += sum(
                    value(i)
                    < float(a[i]["base_high"]) + (reserve - 1) * float(a[i]["base_new"])
                    for i in block
                )
            order = sorted(avail, key=lambda i: (-value(i), int(a[i]["tiebreak"])))
            chosen = set()
            for b, required in need.items():
                chosen.update([i for i in order if a[i]["basin"] == b][:required])
            assert len(chosen) == sum(need.values()) <= k <= len(avail)
            chosen.update([i for i in order if i not in chosen][: k - len(chosen)])
            today = chosen & block
            # Sufficient condition for a compulsory choice. Basin-specific minima
            # could force further choices before this exact-budget condition applies.
            if k == len(avail):
                assert today == block
                forced.update(block)
            selected.update(today)
            avail -= block
            k -= len(today)
            for i in today:
                b = a[i]["basin"]
                need[b] = max(0, need[b] - 1)
        assert not avail and not k and not sum(need.values())
        split[year] = len(forced.intersection(index))
    return selected, dict(
        chosen=report(a, selected),
        all_pending_required=report(a, forced),
        required_by_year=split,
        score_below_own_provisional=below if score else None,
    )


def matched(a, s):
    """Compare two rankings after preserving the group sizes selected by rule s."""
    c = Counter()
    for key, idx in groups(a, ["year", "release", "basin", "prior_high"]).items():
        if key[-1] != "0":
            continue
        n = len(idx)
        k = sum(int(a[i][s]) for i in idx)
        high = {i for i in idx if int(a[i]["new"])}
        h = len(high)

        def select(p):
            """Take the top k scores and check the selected records against the original run."""
            out = set(
                sorted(
                    idx, key=lambda i: (-float(a[i][policies[p][0]]), int(a[i]["tiebreak"]))
                )[:k]
            )
            assert out == {i for i in idx if a[i][s + "__" + p] == "1"}
            return out

        x, y = select("history"), select("concentration")
        # Conditional on each allocation, bounds assume perfect hindsight or
        # its opposite. Random expectation follows from k draws without replacement.
        c.update(
            groups=1,
            visits=n,
            reviews=k,
            partial=int(0 < k < n),
            mixed_partial=int(0 < k < n and 0 < h < n),
            different_lists=int(x != y),
            different_hit_counts=int(len(x & high) != len(y & high)),
            exchanges=len(x - y),
            history=len(x & high),
            concentration=len(y & high),
            hindsight_min=max(0, k - (n - h)),
            hindsight_max=min(k, h),
            random_expected=k * h / n,
        )
    return dict(c)


def paced(a, score, extra):
    """Allocate 14 reviews across six rounds on the additional rivers.

    Each round gets two places, and the two rounds in extra get a third. The algorithm
    tries every feasible split between the two basins while meeting the annual minimum
    in each.
    """
    # Post-hoc robustness check. The roster contains exactly six visits per
    # station per year. No actual future dates, scores, or results enter the
    # planning step. Round is the ordinal of the next visit at that station.
    from decimal import Decimal

    selected = set()
    for (year,), index in groups(a, ["year"]).items():
        avail = set(index)
        quota = {j: 2 + int(j in extra) for j in range(1, 7)}
        basins = sorted({a[i]["basin"] for i in index})
        assert len(basins) == 2
        need = {b: 2 for b in basins}
        for day in sorted({a[i]["release"] for i in index}):
            block = {i for i in avail if a[i]["release"] == day}

            def val(i):
                """Use the current priority or the annual station estimate."""
                r = a[i]
                if i in block:
                    return Decimal(r[score]) * (3 - 2 * int(r["prior_high"]))
                return Decimal(r["base_high"]) + 2 * Decimal(r["base_new"])

            # The bit mask favours earlier hash ranks among equal-value allocations.
            V = {i: val(i) for i in avail}

            def tie(i):
                """Assign a power of two so the earliest differing rank breaks ties."""
                return 1 << (len(index) - int(a[i]["tiebreak"]))

            # Dynamic program tracks the best plan for each possible number of
            # reviews for the first basin after processing each additional round.
            states = {0: (Decimal(0), 0, ())}
            for j, k in quota.items():
                pool = [i for i in avail if int(a[i]["round"]) == j]
                x, y = [
                    sorted(
                        (i for i in pool if a[i]["basin"] == b), key=lambda i: (-V[i], -tie(i))
                    )
                    for b in basins
                ]
                work = {}
                # If the first basin gets m of this round's k reviews, the other gets k minus
                # m. Consider only splits that both basins can supply.
                for m in range(max(0, k - len(y)), min(k, len(x)) + 1):
                    q = tuple(x[:m] + y[: k - m])
                    u = sum(V[i] for i in q)
                    h = sum(tie(i) for i in q)
                    for t, (v, b, plan) in states.items():
                        candidate = (v + u, b + h, plan + q)
                        if t + m not in work or candidate > work[t + m]:
                            work[t + m] = candidate
                states = work
            value, mask, winners = max(
                row
                for t, row in states.items()
                if t >= need[basins[0]] and sum(quota.values()) - t >= need[basins[1]]
            )
            today = block.intersection(winners)
            for i in today:
                b = a[i]["basin"]
                need[b] = max(0, need[b] - 1)
                quota[int(a[i]["round"])] -= 1
            selected.update(today)
            avail -= block
        assert not sum(need.values()) and not sum(quota.values()) and not avail
        yearset = selected.intersection(index)
        assert min(sum(a[i]["basin"] == b for i in yearset) for b in basins) >= 2
        assert len(yearset) == 14
        assert all(
            sum(int(a[i]["round"]) == j for i in yearset) == 2 + int(j in extra)
            for j in range(1, 7)
        )
    return report(a, selected)


def concordance(a):
    """Compare transition scores with scores for eligible visits that stayed within limits."""
    # Pairs share visits and are not independent observations.
    z = [i for i, r in enumerate(a) if r["prior_high"] == "0"]
    hi = [i for i in z if a[i]["new"] == "1"]
    lo = [i for i in z if a[i]["new"] == "0"]
    out = {}
    for k, keys in [
        ("all", []),
        ("same_release", ["release"]),
        ("same_release_basin", ["release", "basin"]),
    ]:
        pairs = [(i, j) for i in hi for j in lo if all(a[i][f] == a[j][f] for f in keys)]
        row = {"pairs": len(pairs)}
        for col in ["history_score", "ridge"]:
            values = [float(r[col]) for r in a]
            row[col] = sum(
                (values[i] > values[j]) + 0.5 * (values[i] == values[j]) for i, j in pairs
            ) / len(pairs)
        out[k] = row
    return out


def check(paper, network):
    """Validate one network and return a summary for the combined JSON report."""
    folder, budget, digest = inputs[network]
    src = paper / "Analysis" / folder / "tables" / "decisions.csv"
    assert hashlib.sha256(src.read_bytes()).hexdigest() == digest
    with src.open() as f:
        a = list(csv.DictReader(f))
    assert all(r["release"] < r["target_date"] for r in a)
    assert all(int(r["new"]) + int(r["other"]) == int(r["high"]) for r in a)
    result = {
        "concordance": concordance(a),
        "sha256": digest,
        "observed": report(a, range(len(a))),
        "policies": {},
        "matched": {},
        "logistic_weights": {},
    }
    for p, opts in policies.items():
        sel, stats = solve(a, budget, *opts)
        diff = sel.symmetric_difference({i for i, r in enumerate(a) if r[p] == "1"})
        assert not diff, (network, p, len(diff))
        result["policies"][p] = stats
    for p in ["history", "concentration"]:
        result["matched"][p] = matched(a, p)
    # Vary the weight on released records separately from the weight used when reserving
    # places for future visits.
    for live, reserve in [(1, 1), (3, 1), (1, 3), (3, 3)]:
        sel, _ = solve(a, budget, "logit", live, reserve)
        result["logistic_weights"][f"released_{live}_future_{reserve}"] = report(a, sel)
    if network == "transfer":
        sel, stats = solve(a, budget, None, 0, 0)
        for idx in groups(a, ["year"]).values():
            ordered = sorted(idx, key=lambda i: a[i]["release"])
            assert a[ordered[-budget - 1]]["release"] < a[ordered[-budget]]["release"]
            assert sel.intersection(idx) == set(ordered[-budget:])
        stats["overlap_with_concentration"] = sum(a[i]["concentration"] == "1" for i in sel)
        result["defer_until_required"] = stats
        from itertools import combinations

        result["paced_extra_rounds"] = {
            str(i)
            + str(j): {
                p: paced(a, policies[p][0], (i, j))
                for p in ["history", "concentration", "priority"]
            }
            for i, j in combinations(range(1, 7), 2)
        }
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    paper = (
        Path(sys.argv[1]).expanduser()
        if len(sys.argv) > 1
        else Path(__file__).resolve().parents[1]
    )
    print(json.dumps({n: check(paper, n) for n in inputs}, indent=2, sort_keys=True))
