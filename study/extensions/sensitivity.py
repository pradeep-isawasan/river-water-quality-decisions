"""Check daily rankings and compare two matching rules and five reservation settings.

The multipliers apply only to scores for unreleased records. The alternative
match holds date and basin totals fixed and lets the previous sample mix vary.
"""

from collections import Counter, defaultdict
from datetime import date, timedelta
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

import cases

METHODS = ("history", "forecast")
LABEL = {"history": "history", "forecast": "concentration"}
YEARS = (2024, 2025)
FACTORS = ("0.90", "0.95", "1.00", "1.05", "1.10")


def additional_visits(workbook, primary):
    """Read the held-out series using the same fields and censoring convention."""
    series = defaultdict(list)
    with ZipFile(workbook) as book:

        def xml(part):
            return ElementTree.fromstring(book.read("xl/" + part + ".xml"))

        shared = ["".join(t.itertext()) for t in xml("sharedStrings")]
        for sheet in range(1, 6):
            for row in xml(f"worksheets/sheet{sheet}").find("{*}sheetData")[1:]:
                cells = {}
                for cell in row:
                    code = cell.get("r").rstrip("0123456789")
                    if code in "ABFJRPMNOQ" and len(code) == 1:
                        v = cell.findtext("{*}v")
                        cells[code] = shared[int(v)] if cell.get("t") == "s" else v
                if cells["F"] in primary:
                    continue
                assert cells["A"] in ("KEDAH", "KELANTAN")
                day = date(1899, 12, 30) + timedelta(days=int(float(cells["J"])))
                assert day.year == 2020 + sheet
                r = dict(zip(cases.FIELDS, (cells[col] for col in "RPMNOQ"), strict=True))
                values = np.array([cases.reported_value(r[f]) for f in cases.FIELDS])
                r.update(
                    day=day,
                    values=values,
                    basin=cells["B"],
                    high=int((values[:2] > cases.LIMITS).any()),
                )
                series[cells["F"]].append(r)
    assert len(series) == 12
    for visits in series.values():
        visits.sort(key=lambda x: x["day"])
        assert len({v["day"] for v in visits}) == len(visits) == 30
        assert len({v["basin"] for v in visits}) == 1
        assert Counter(v["day"].year for v in visits) == dict.fromkeys(range(2021, 2026), 6)
    return dict(sorted(series.items()))


def fit_primary(primary, year):
    """Use an unpenalised intercept and set all station indicators to zero at unseen sites."""
    cutoff = date(year - 1, 12, 31)
    indicators = dict(zip(primary, 5 * np.eye(len(primary)), strict=True))
    x, flags, y = [], [], []
    for station, visits in primary.items():
        for i, sample in enumerate(visits[1:], 1):
            if sample["day"] + cases.DELAY > cutoff:
                break
            x.append(cases.predictors(visits[:i]))
            flags.append(indicators[station])
            y.append(np.log1p(sample["values"][:2]))
    assert len(y) == {2024: 850, 2025: 1150}[year]
    x, y = np.asarray(x), np.asarray(y)
    centre, scale = x.mean(0), x.std(0)
    scale[scale < 1e-12] = 1
    design = np.c_[np.ones(len(y)), (x - centre) / scale, flags]
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0
    beta = np.column_stack(
        [
            np.linalg.solve(design.T @ design + alpha * penalty, design.T @ y[:, j])
            for j, alpha in enumerate((10, 100))
        ]
    )

    def predict(station, past):
        """Predict log concentrations, using no station-specific adjustment for a new site."""
        test = np.r_[
            1,
            (cases.predictors(past) - centre) / scale,
            indicators.get(station, np.zeros(len(primary))),
        ]
        return test @ beta

    return predict


def calculate_priors(series, cutoff):
    """Estimate the priority of a future visit before its next score is available.

    Combine each station’s past pairs with four pairs at the network rate.
    A new transition receives two extra units of weight on top of a high result.
    """
    counts = {}
    for station, visits in series.items():
        high = [v["high"] for v in visits if v["day"] + cases.DELAY <= cutoff]
        n = len(high) - 1
        assert n > 0
        t = sum((1 - a) * b for a, b in zip(high, high[1:]))
        counts[station] = (sum(high[1:]), t, n)
    h_all, t_all, n_all = map(sum, zip(*counts.values()))
    return {
        s: (h + 4 * h_all / n_all) / (n + 4) + 2 * (t + 4 * t_all / n_all) / (n + 4)
        for s, (h, t, n) in counts.items()
    }


def reconstruct(series, models, errors, saved):
    """Rebuild the inputs to the scheduling rules and verify the stored scores.

    Each dictionary uses the same (year, station, visit) keys. Keep the actual
    outcomes separate so that only the evaluation step can use them.
    """
    dates, regions, ties, priors, risks, status, outcomes = {}, {}, {}, {}, {}, {}, {}
    for year in YEARS:
        opening = date(year - 1, 12, 31)
        prior = calculate_priors(series, opening)
        for station, visits in series.items():
            for visit in range(1, 7):
                key = (year, station, visit)
                k = (year - 2021) * 6 + visit - 1
                past = visits[:k]
                latest = past[-1]
                dates[key] = max(opening, latest["day"] + cases.DELAY)
                regions[key] = latest["basin"]
                ties[key] = cases.tie(year, (station, visit))
                priors[key] = prior[station]
                status[key] = latest["high"]
                weights = 2.0 ** (-np.arange(k - 1, -1, -1) / 6)
                adjusted = models[year](station, past) + errors
                hist = float(np.average([v["high"] for v in past], weights=weights))
                pred = float((adjusted > np.log1p(cases.LIMITS)).any(axis=1).mean())
                risks[key] = dict(history=hist, forecast=pred)
                # Compare with the study workflow scores. No outcome enters selection.
                row = saved[key]
                assert dates[key].isoformat() == row["release"] and regions[key] == row["basin"]
                assert (
                    dates[key] < visits[k]["day"]
                    and visits[k]["day"].isoformat() == row["target_date"]
                )
                assert status[key] == int(row["prior_high"])
                assert abs(pred - float(row["ridge"])) < 1e-10
                assert abs(hist - float(row["history_score"])) < 1e-10
                assert (
                    abs(priors[key] - float(row["base_high"]) - 2 * float(row["base_new"]))
                    < 1e-10
                )
                outcomes[key] = visits[k]["high"]
                assert outcomes[key] == int(row["high"])
                assert outcomes[key] * (1 - status[key]) == int(row["new"])
                assert outcomes[key] * status[key] == int(row["other"])
    assert dates.keys() == saved.keys()
    live = {
        k: {m: v * (1 if status[k] else 3) for m, v in scores.items()}
        for k, scores in risks.items()
    }
    return dates, regions, ties, priors, risks, status, outcomes, live


def allocate(dates, regions, ties, priors, live, method, factor, capacity):
    """The roster is known. At each date replace only the newly released scores."""
    chosen, required = set(), set()
    for year in YEARS:
        cohorts = defaultdict(set)
        for key in dates:
            if key[0] == year:
                cohorts[dates[key]].add(key)
        # The multiplier affects future reservations only. Each new release
        # replaces the provisional value with the actual method score.
        score = {key: factor * priors[key] for key in dates if key[0] == year}
        minimum_left = {basin: 2 for basin in set(regions.values())}
        reviews_left = capacity
        for day in sorted(cohorts):
            current = cohorts[day]
            score.update({key: live[key][method] for key in current})
            rank = sorted(score, key=lambda key: (-score[key], ties[key]))
            plan = set()
            for basin, minimum in minimum_left.items():
                plan.update([key for key in rank if regions[key] == basin][:minimum])
            assert len(plan) == sum(minimum_left.values()) <= reviews_left
            plan.update([key for key in rank if key not in plan][: reviews_left - len(plan)])
            assert len(plan) == reviews_left
            today = current & plan
            # Once every remaining record is needed, the ranking cannot
            # change the decision. Count those compulsory reviews separately.
            if len(score) == reviews_left:
                assert today == current
                required.update(today)
            chosen.update(today)
            for key in today:
                minimum_left[regions[key]] = max(0, minimum_left[regions[key]] - 1)
            reviews_left -= len(today)
            for key in current:
                del score[key]
        assert not score and reviews_left == sum(minimum_left.values()) == 0
    assert len(chosen) == 2 * capacity
    return chosen, required


def counts(chosen, status, outcomes):
    """Score a completed shortlist, separating transitions from consecutive high visits."""
    return dict(
        reviews=len(chosen),
        after_within=sum(status[k] == 0 for k in chosen),
        transitions=sum(outcomes[k] for k in chosen if not status[k]),
        repeat_highs=sum(outcomes[k] for k in chosen if status[k]),
    )


def match(dates, regions, ties, live, status, outcomes, selected, saved, strict):
    """Change the ranking while keeping the number of places per group fixed.

    Both comparisons group records by release day and basin. Strict matching
    also separates the visits by whether the previous sample was high.
    Only the strict groups after a sample within limits enter the opportunity counts.
    """
    groups = defaultdict(set)
    for key, day in dates.items():
        groups[day, regions[key], status[key] if strict else None].add(key)
    totals, opportunities = {}, {}
    for policy, original in selected.items():
        tallies = dict.fromkeys(
            (
                "groups",
                "none",
                "full",
                "partial",
                "reviews",
                "reviews_in_partial",
                "replaced_places",
                "mixed_partial",
                "different_lists",
                "different_counts",
                "history_led",
                "forecast_led",
                "ties",
            ),
            0,
        )
        picked = {method: set() for method in METHODS}
        for (_, _, high), cohort in groups.items():
            places = len(original & cohort)
            choices = {}
            for method in METHODS:
                rank = sorted(cohort, key=lambda key: (-live[key][method], ties[key]))
                choices[method] = set(rank[:places])
                assert len(choices[method]) == places
                picked[method].update(choices[method])
            # A different list can include the same number of transitions.
            # Track both quantities, using outcomes only after both lists exist.
            if not strict or high:
                continue
            history_picks, forecast_picks = choices["history"], choices["forecast"]
            target = {key for key in cohort if outcomes[key]}
            history_count = len(history_picks & target)
            forecast_count = len(forecast_picks & target)
            tallies["groups"] += 1
            tallies["reviews"] += places
            # Both lists have the same length. Count a replacement once by
            # looking only at records entering the forecast shortlist.
            tallies["replaced_places"] += len(forecast_picks - history_picks)
            if places == 0:
                tallies["none"] += 1
            elif places == len(cohort):
                tallies["full"] += 1
            else:
                tallies["partial"] += 1
                tallies["reviews_in_partial"] += places
            tallies["mixed_partial"] += int(
                0 < places < len(cohort) and 0 < len(target) < len(cohort)
            )
            tallies["different_lists"] += int(history_picks != forecast_picks)
            tallies["different_counts"] += int(history_count != forecast_count)
            if history_count > forecast_count:
                tallies["history_led"] += 1
            elif forecast_count > history_count:
                tallies["forecast_led"] += 1
            else:
                tallies["ties"] += 1
        assert picked[policy] == original
        for method in METHODS:
            if strict:
                col = LABEL[policy] + "__" + LABEL[method]
                assert picked[method] == {key for key in saved if int(saved[key][col])}
            assert Counter((key[0], regions[key]) for key in picked[method]) == Counter(
                (key[0], regions[key]) for key in original
            )
        if strict:
            # One group can have several review places, so the percentages
            # of groups and of review places use different denominators.
            assert tallies["reviews"] == sum(not status[k] for k in original)
            assert tallies["replaced_places"] <= tallies["reviews_in_partial"]
            tallies["partial_group_pct"] = round(100 * tallies["partial"] / tallies["groups"], 1)
            tallies["review_place_pct"] = round(
                100 * tallies["reviews_in_partial"] / tallies["reviews"], 1
            )
            opportunities[policy] = tallies
        totals[policy] = {
            method: counts(pick, status, outcomes) for method, pick in picked.items()
        }
    return totals, opportunities


def analyse_network(results, series, models, errors, name, capacity):
    """Replay one network with different reservation weights and matching rules."""
    path = results / name / "tables/decisions.csv"
    records = cases.read_csv(path)
    saved = {(int(r["year"]), r["station"], int(r["round"])): r for r in records}
    assert len(saved) == len(records) == 12 * len(series)
    dates, regions, ties, priors, risks, status, outcomes, live = reconstruct(
        series, models, errors, saved
    )
    selected, reservations = {}, {}
    for factor in FACTORS:
        reservations[factor] = {}
        for method in METHODS:
            picks, forced = allocate(
                dates, regions, ties, priors, live, method, float(factor), capacity
            )
            reservations[factor][method] = dict(
                counts(picks, status, outcomes), forced=len(forced)
            )
            # At the original weight the replay must reproduce the saved decisions.
            if factor == "1.00":
                assert picks == {k for k in saved if int(saved[k][LABEL[method]])}
                selected[method] = picks
    strict, opportunities = match(
        dates, regions, ties, live, status, outcomes, selected, saved, True
    )
    relaxed, _ = match(dates, regions, ties, live, status, outcomes, selected, saved, False)
    eligible = [k for k in dates if not status[k]]
    timing = {}
    for method in METHODS:
        timing[method] = dict(
            visits=len(dates),
            eligible_visits=len(eligible),
            mean_eligible_risk=round(
                sum(risks[k][method] for k in eligible) / len(eligible), 10
            ),
            observed_rate=round(sum(outcomes[k] for k in eligible) / len(eligible), 10),
            lower_at_release=sum(live[k][method] < priors[k] for k in dates),
            mean_provisional=round(sum(priors.values()) / len(dates), 10),
            mean_released=round(sum(live[k][method] for k in dates) / len(dates), 10),
            forced=reservations["1.00"][method]["forced"],
        )
    return dict(
        annual_reviews=capacity,
        opportunities=opportunities,
        matched=strict,
        relaxed=relaxed,
        reservations=reservations,
        timing=timing,
    )


def analyse(workbook, results, primary):
    """Run both networks using models fitted only on the primary stations."""
    additional = additional_visits(workbook, primary)
    errors = cases.residuals(primary)
    models = {y: fit_primary(primary, y) for y in YEARS}
    result = dict(
        workbook_visits=1860,
        decisions_checked=744,
        evaluation_years=YEARS,
        days_to_release=cases.DELAY.days,
        annual_minimum_per_basin=2,
        priority_weight=3,
        methods=list(METHODS),
        multiplier_scope="Unreleased records only",
        opportunities_scope="Only groups after a sample within both limits",
        matched_scope="Same decision date, basin and prior sample status",
        relaxed_scope="Same decision date and basin",
        forced_scope="Every remaining record needed to meet the annual review total",
    )
    for name, data, network, capacity in [
        ("primary", primary, "primary", 60),
        ("additional", additional, "transfer", 14),
    ]:
        result[name] = analyse_network(results, data, models, errors, network, capacity)
    remote = result["additional"]["timing"]["forecast"]
    assert (remote["visits"], remote["lower_at_release"], remote["forced"]) == (144, 143, 27)
    assert (round(remote["mean_eligible_risk"], 3), round(remote["observed_rate"], 3)) == (
        0.104,
        0.235,
    )
    assert [result["primary"]["opportunities"][m]["groups"] for m in METHODS] == [150, 150]
    assert [result["primary"]["opportunities"][m]["partial"] for m in METHODS] == [30, 29]
    opportunities = result["primary"]["opportunities"]
    assert [opportunities[m]["reviews"] for m in METHODS] == [80, 75]
    assert [opportunities[m]["reviews_in_partial"] for m in METHODS] == [51, 49]
    assert [opportunities[m]["partial_group_pct"] for m in METHODS] == [20.0, 19.3]
    assert [opportunities[m]["review_place_pct"] for m in METHODS] == [63.8, 65.3]
    assert [opportunities[m]["replaced_places"] for m in METHODS] == [9, 8]
    assert [result["primary"]["opportunities"][m]["different_lists"] for m in METHODS] == [9, 8]
    assert [result["primary"]["opportunities"][m]["different_counts"] for m in METHODS] == [
        4,
        4,
    ]
    result["passed"] = True
    return result
