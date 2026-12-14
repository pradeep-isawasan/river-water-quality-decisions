"""Cross-check what the simulated shortlists captured.

Read each network's decisions and verify the earlier capacity results. A transition means
either indicator exceeded its limit after a sample within both limits. Count only
shortlisted visits as flagged. The output, reviewer_checks.json, summarises the checks used
by summarise.py.
"""

from pathlib import Path
from collections import defaultdict
import csv, json, sys, hashlib
from decimal import Decimal
from fractions import Fraction

out = Path(__file__).resolve().parents[1] / "checks"
paper = Path(sys.argv[1]).expanduser().resolve() if len(sys.argv) > 1 else out.parent
folder = paper / "Analysis" / "capacity"


def sha(p):
    """Calculate a file fingerprint so we can detect changed inputs."""
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    """Read the CSV as one dictionary of text fields per row."""
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def hits(rows, rule, kind="new"):
    """Count selected visits with the requested outcome, by default a transition."""
    return sum(int(x[kind]) * int(x[rule]) for x in rows)


def when(x):
    """Distinguish records available at the annual opening from later releases."""
    return "opening" if x["release"] == str(int(x["year"]) - 1) + "-12-31" else "later"


def paired(rows, allocation):
    """Check two rankings at the same workload and calculate bounds from known outcomes."""
    # After a within-limit sample, condition on the observed number chosen
    # in each basin and decision batch. Exact min, max and random expectation
    # arise by assigning the k reviews to n files containing h transitions.
    groups = defaultdict(list)
    for x in rows:
        if not int(x["prior_high"]):
            groups[x["year"], x["release"], x["basin"]].append(x)
    min_hits = max_hits = any_choice = 0
    mean = Fraction(0)
    c = {"history": 0, "concentration": 0}
    for g in groups.values():
        n = len(g)
        k = sum(int(x[allocation]) for x in g)
        h = sum(int(x["new"]) for x in g)
        # Even the least successful ranking must pick some transitions if the other visits
        # cannot fill all k places. At most k or h can be flagged, whichever is smaller.
        min_hits += max(0, k - (n - h))
        max_hits += min(k, h)
        any_choice += int(0 < k < n and 0 < h < n)
        mean += Fraction(k * h, n)
        for method, score in [("history", "history_score"), ("concentration", "ridge")]:
            ordered = sorted(g, key=lambda r: (-Decimal(r[score]), int(r["tiebreak"])))
            assert all(
                int(x[allocation + "__" + method]) == int(i < k) for i, x in enumerate(ordered)
            )
            c[method] += sum(int(x["new"]) for x in ordered[:k])
    return dict(
        groups=len(groups),
        mixed_partial=any_choice,
        minimum=min_hits,
        maximum=max_hits,
        expected_uniform=float(mean),
        flagged=c,
    )


def concordance(rows):
    """Compare transitions with non-transitions in the same basin on the same day.

    A correct ordering earns one point and a tie earns half. A visit can enter several
    pairs.
    """
    pairs = [
        (a, b)
        for a in rows
        if int(a["new"])
        for b in rows
        if not int(b["prior_high"])
        and not int(b["new"])
        and (a["release"], a["basin"]) == (b["release"], b["basin"])
    ]
    res = {"pairs": len(pairs)}
    for method, score in [("history", "history_score"), ("concentration", "ridge")]:
        credit = sum(
            (Decimal(a[score]) > Decimal(b[score]))
            + 0.5 * (Decimal(a[score]) == Decimal(b[score]))
            for a, b in pairs
        )
        res[method] = credit / len(pairs) if pairs else None
    return res


def audit(rows, net):
    """Verify outcome labels, policy totals and within-group comparisons for one network."""
    assert len(rows) == (600 if net == "primary" else 144)
    for x in rows:
        assert x["release"] < x["target_date"]
        assert int(x["new"]) == (1 - int(x["prior_high"])) * max(
            int(x["nh_high"]), int(x["ss_high"])
        )
    d = {}
    for per in ["both", "2024", "2025"]:
        g = [x for x in rows if per == "both" or x["year"] == per]
        kinds = {}
        for lab, a, b in [("nitrogen_only", 1, 0), ("solids_only", 0, 1), ("both_high", 1, 1)]:
            z = [
                x
                for x in g
                if int(x["new"]) and int(x["nh_high"]) == a and int(x["ss_high"]) == b
            ]
            kinds[lab] = dict(
                total=len(z), history=hits(z, "history"), concentration=hits(z, "concentration")
            )
        policies = {}
        for m in ["equal", "priority", "history", "concentration"]:
            n = hits(g, m)
            r = hits(g, m, "other")
            policies[m] = dict(transitions=n, other_high=r, value_at_w2=2 * n + r)
            assert sum(int(x[m]) for x in g) == (60 if net == "primary" else 14) * (
                2 if per == "both" else 1
            )
        a, b = policies["priority"], policies["equal"]
        delta = a["transitions"] - b["transitions"]
        # Solve for the weight on transitions that would give both logistic rules the same
        # total value when each repeat high is worth one.
        threshold = (b["other_high"] - a["other_high"]) / delta if delta else None
        d[per] = dict(
            indicators=kinds, policies=policies, logistic_indifference_weight=threshold
        )
    for subset in ["all", "opening", "later"]:
        g = [x for x in rows if subset == "all" or when(x) == subset]
        d[subset] = dict(
            concordance=concordance(g),
            matched={m: paired(g, m) for m in ["history", "concentration"]},
        )
    return d


def main():
    """Verify input fingerprints and compare independent counts with the stored tables."""
    assert __debug__
    meta = json.loads((folder / "manifest.json").read_text())
    for name, digest in meta["sha256"].items():
        assert sha(folder / name) == digest, name
    result = {}
    stamped = json.loads((folder / "checks/ranking_priority.json").read_text())
    for net, sub in [("primary", "primary"), ("transfer", "transfer")]:
        f = paper / "Analysis" / sub / "tables/decisions.csv"
        assert sha(f) == stamped[net]["sha256"]
        data = audit(read(f), net)
        result[net] = data
        for r in read(folder / "tables/ranking_opportunity.csv"):
            if (r["network"], r["period"], r["match"]) != (net, "both", "release_basin") or r[
                "schedule"
            ] == "priority":
                continue
            c = data["all"]["matched"][r["schedule"]]
            assert c["minimum"] == int(r["hindsight_min"]) and c["maximum"] == int(
                r["hindsight_max"]
            )
            assert abs(c["expected_uniform"] - float(r["random_expected"])) < 1.0e-8
        for r in read(folder / "tables/annual_calendar_scores.csv"):
            if r["network"] != net or r["policy"] == "waiting":
                continue
            m = data[r["year"]]["policies"][r["policy"]]
            assert (m["transitions"], m["other_high"]) == (
                int(r["transitions"]),
                int(r["other_high"]),
            )
    (out / "reviewer_checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Verified fresh inputs, calendar totals and matched ranking checks.")


if __name__ == "__main__":
    main()
