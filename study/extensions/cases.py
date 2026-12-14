"""Check primary rankings and reconstruct the two historical illustrations.

Only the authorised user's run generates visit-level information. The primary
input check compares fields interpreted by openpyxl with the workbook XML.
"""

from collections import Counter, defaultdict
import csv
from datetime import date, timedelta
from hashlib import sha256
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import openpyxl


FIELDS = ("nh3_n_mg_l", "ss_mg_l", "do_mg_l", "bod_mg_l", "cod_mg_l", "ph")
LIMITS = np.array([0.9, 150.0])
DELAY = timedelta(days=7)
RULES = ("history", "concentration")
SEED = 20261212


def read_csv(path):
    """Read a saved study table as rows of text, keeping station identifiers intact."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def reported_value(s):
    """The reported text is preserved separately for the case tables."""
    # For example, use 0.05 for a result reported as <0.10 when calculating scores.
    return float(s.lstrip("<")) / (2 if s.startswith("<") else 1)


def primary_series(workbook):
    """Reconstruct the primary extract in memory and check it against Excel."""
    extract = {}
    with workbook.open("rb") as stream:
        data = openpyxl.load_workbook(stream, read_only=True, data_only=True)
        try:
            assert data.sheetnames == [str(year) for year in range(2021, 2026)]
            for sheet in data:
                for number, row in enumerate(sheet.iter_rows(min_row=2, values_only=True), 2):
                    if row[0] not in ("SELANGOR", "JOHOR"):
                        continue
                    key = int(sheet.title), number
                    assert key not in extract
                    measures = [str(row[i]) for i in (17, 15, 12, 13, 14, 16)]
                    extract[key] = dict(
                        zip(FIELDS, measures, strict=True),
                        basin=row[1],
                        jas_station_id=row[5],
                        sample_datetime=row[9].isoformat(),
                    )
        finally:
            data.close()
    assert len(extract) == 1500
    # An Excel workbook is a ZIP of XML files. Read the same cells a second
    # way to check the dates, station identifiers and reporting limits.
    series = defaultdict(list)
    with ZipFile(workbook) as book:

        def xml(name):
            return ElementTree.fromstring(book.read("xl/" + name + ".xml"))

        shared = ["".join(node.itertext()) for node in xml("sharedStrings")]
        years = [int(el.get("name")) for el in xml("workbook").find("{*}sheets")]
        assert years == list(range(2021, 2026))
        for i, year in enumerate(years, 1):
            rows = xml(f"worksheets/sheet{i}").find("{*}sheetData")
            for row in rows[1:]:
                key = year, int(row.get("r"))
                if key not in extract:
                    continue
                r = extract.pop(key)
                cells = {}
                for cell in row:
                    text = cell.findtext("{*}v")
                    col = cell.get("r").rstrip("0123456789")
                    cells[col] = shared[int(text)] if cell.get("t") == "s" else text
                assert (cells["B"], cells["F"]) == (r["basin"], r["jas_station_id"])
                day = date(1899, 12, 30) + timedelta(days=int(float(cells["J"])))
                assert day == date.fromisoformat(r["sample_datetime"][:10])
                for col, field in zip("RPMNOQ", FIELDS, strict=True):
                    assert cells[col].startswith("<") == r[field].startswith("<")
                    assert abs(reported_value(cells[col]) - reported_value(r[field])) < 1e-10
                r["day"] = day
                r["values"] = np.array([reported_value(r[f]) for f in FIELDS])
                r["high"] = int((r["values"][:2] > LIMITS).any())
                series[cells["F"]].append(r)
    assert not extract and len(series) == 50
    for visits in series.values():
        visits.sort(key=lambda r: r["day"])
        assert Counter(r["day"].year for r in visits) == dict.fromkeys(years, 6)
        assert len({r["day"] for r in visits}) == 30
        assert len({r["basin"] for r in visits}) == 1
    return dict(sorted(series.items()))


def predictors(past):
    """Use only the prefix ending with the last available laboratory result."""
    values = np.stack([r["values"] for r in past])
    censored = [int(past[-1][f].startswith("<")) for f in FIELDS]
    # Columns 0 and 1 are nitrogen and suspended solids. The remaining four
    # measurements help prediction but do not define a high sample.
    high = values[:, :2] > LIMITS
    either = high.any(axis=1)
    last = past[-1]["day"]
    angle = (last.timetuple().tm_yday - 1) * 2 * np.pi / 365.25
    gap = (last - past[-2]["day"]).days if len(past) > 1 else 0
    x = np.r_[
        np.log1p(values[-1]),
        np.log1p(values.mean(0)),
        np.log1p(values[-3:].mean(0)),
        censored,
        np.sin(angle),
        np.cos(angle),
        gap,
        np.log1p(len(past)),
        high[-1].astype(float),
        high.mean(0),
        int(either[-1]),
        either.mean(),
        either[-3:].mean(),
    ]
    assert x.shape == (35,) and np.isfinite(x).all()
    return x


def fit(series, year):
    """Fit the two ridge regressions at the annual cutoff by solving normal equations."""
    opening = date(year - 1, 12, 31)
    stations = {sid: i for i, sid in enumerate(series)}
    flags = 5 * np.eye(len(stations))
    x, y, ids, counts = [], [], [], {}
    for sid, visits in series.items():
        n = sum(r["day"] + DELAY <= opening for r in visits)
        assert n == 6 * (year - 2021)
        highs = np.array([r["high"] for r in visits[:n]])
        counts[sid] = (highs[1:].sum(), (highs[1:] * (1 - highs[:-1])).sum(), n - 1)
        for k in range(1, n):
            x.append(predictors(visits[:k]))
            y.append(np.log1p(visits[k]["values"][:2]))
            ids.append(stations[sid])
    x, y = np.stack(x), np.stack(y)
    centre, scale = x.mean(0), x.std(0)
    scale[scale < 1e-12] = 1
    matrix = np.c_[(x - centre) / scale, flags[ids]]
    offset = matrix.mean(0)
    matrix -= offset
    # Use the penalties chosen on 2023 data. This independent calculation
    # should recover the predictions made by the main scikit-learn workflow.
    coeff = np.column_stack(
        [
            np.linalg.solve(
                matrix.T @ matrix + penalty * np.eye(matrix.shape[1]),
                matrix.T @ (y[:, j] - y[:, j].mean()),
            )
            for j, penalty in enumerate((10, 100))
        ]
    )

    def predict(sid, past):
        """Use the annual fit to predict log concentrations from one available history."""
        test = np.r_[(predictors(past) - centre) / scale, flags[stations[sid]]]
        return y.mean(0) + (test - offset) @ coeff

    # Historical high rate plus twice the transition rate, with four network pairs.
    events, transitions, pairs = np.array(list(counts.values())).sum(0)
    prior = {
        sid: (h + 4 * events / pairs) / (n + 4) + 2 * (t + 4 * transitions / pairs) / (n + 4)
        for sid, (h, t, n) in counts.items()
    }
    return predict, prior


def residuals(series):
    """Return the 300 errors from 2023, one pair of errors per visit.

    Each row keeps the nitrogen and solids errors together. Adding these rows
    to a prediction gives 300 possible outcomes on the log scale.
    """
    predict, _ = fit(series, 2023)
    errors = [
        np.log1p(v[k]["values"][:2]) - predict(sid, v[:k])
        for sid, v in series.items()
        for k in range(12, 18)
    ]
    assert len(errors) == 300
    return np.stack(errors)


def tie(year, key):
    """Give tied station visits a repeatable order independent of their outcomes."""
    sid, visit = key
    return sha256(f"{SEED}|{year}|{sid}|{visit}".encode()).hexdigest()


def allocate(year, rule, cohorts, basin, prior):
    """Use current scores only at release. Reserve later places using annual priors."""
    utility = {(sid, j): prior[sid] for sid in prior for j in range(1, 7)}
    minimum_left = {basin_name: 2 for basin_name in set(basin.values())}
    reviews_left, chosen = 60, set()
    for day in sorted(cohorts):
        now = cohorts[day]
        for key, score in now.items():
            utility[key] = score[rule] * (1 if score["prior_high"] else 3)
        order = sorted(utility, key=lambda record: (-utility[record], tie(year, record)))
        provisional = set()
        for basin_name, minimum in minimum_left.items():
            provisional.update(
                [record for record in order if basin[record[0]] == basin_name][:minimum]
            )
        assert len(provisional) == sum(minimum_left.values()) <= reviews_left
        provisional.update(
            [record for record in order if record not in provisional][
                : reviews_left - len(provisional)
            ]
        )
        assert len(provisional) == reviews_left
        # Only today's choices become final. Future places are provisional
        # and will be reconsidered when the next results become available.
        for record in now:
            del utility[record]
            if record in provisional:
                basin_name = basin[record[0]]
                minimum_left[basin_name] = max(0, minimum_left[basin_name] - 1)
                chosen.add(record)
                reviews_left -= 1
    assert not utility and reviews_left == sum(minimum_left.values()) == 0 and len(chosen) == 60
    return chosen


def year_replay(series, errors, year, saved, groups):
    """Recreate decisions in date order, then compare them with the saved choices.

    A key is a station and its visit number in this year. A group collects
    the records released on one date in one basin with the same prior status.
    """
    predict, prior = fit(series, year)
    opening = date(year - 1, 12, 31)
    basin = {sid: v[0]["basin"] for sid, v in series.items()}
    cohorts = defaultdict(dict)
    for sid, visits in series.items():
        for j in range(1, 7):
            idx = (year - 2021) * 6 + j - 1
            past = visits[:idx]
            release = max(opening, past[-1]["day"] + DELAY)
            assert all(v["day"] + DELAY <= release for v in past)
            weights = 2.0 ** (-np.arange(idx - 1, -1, -1) / 6)
            risks = predict(sid, past) + errors
            cohorts[release][sid, j] = {
                "prior_high": past[-1]["high"],
                "history": float(np.average([r["high"] for r in past], weights=weights)),
                "concentration": float((risks > np.log1p(LIMITS)).any(axis=1).mean()),
            }
    chosen = {method: allocate(year, method, cohorts, basin, prior) for method in RULES}
    # Read future measurements only to evaluate frozen choices.
    for day, now in cohorts.items():
        for (sid, j), risk in now.items():
            k = (year - 2021) * 6 + j - 1
            past, nxt = series[sid][:k], series[sid][k]
            r = saved[year, sid, j]
            assert day.isoformat() == r["release"] and day < nxt["day"]
            assert (
                nxt["day"].isoformat() == r["target_date"]
                and past[-1]["day"].isoformat() == r["previous_date"]
            )
            assert np.allclose(
                nxt["values"][:2], [float(r["nh"]), float(r["ss"])], rtol=0, atol=1e-10
            )
            assert risk["prior_high"] == int(r["prior_high"]) and nxt["high"] == int(r["high"])
            assert int(r["new"]) == (1 - risk["prior_high"]) * nxt["high"]
            assert basin[sid] == r["basin"] and int(r["lag"]) == DELAY.days
            for rule, column in zip(RULES, ("history_score", "ridge"), strict=True):
                assert abs(risk[rule] - float(r[column])) < 1e-10
                assert int(r[rule]) == int((sid, j) in chosen[rule])
            groups[day.isoformat(), basin[sid], risk["prior_high"]].append(
                dict(risk=risk, saved=r, past=past, target=nxt, tie=tie(year, (sid, j)))
            )


def ordering(group, rule):
    """Return positions within one group, highest score first, breaking ties consistently."""
    return sorted(range(len(group)), key=lambda i: (-group[i]["risk"][rule], group[i]["tie"]))


def occupied(group, rule):
    """Count the review places assigned to this group by one simulated policy."""
    return sum(int(r["saved"][rule]) for r in group)


def matched_summary(groups, folder):
    """Hold each group’s review count fixed and vary the ranking.

    Compare the selected records against the original study tables. Only a
    visit after a reading within both limits can count as a new transition.
    """
    records = {
        (r["schedule"], r["release"], r["basin"], int(r["prior_high"])): r
        for r in read_csv(folder / "matched_groups.csv")
        if r["period"] == "both"
    }
    stats = {policy: Counter() for policy in RULES}
    for (day, basin, status), group in groups.items():
        targets = {i for i, r in enumerate(group) if r["target"]["high"]}
        for policy, summary in stats.items():
            review_count = occupied(group, policy)
            reference = records[policy, day, basin, status]
            assert (len(group), review_count, len(targets)) == tuple(
                int(reference[column]) for column in ("slots", "assigned", "events")
            )
            hits = {}
            for rule in RULES:
                picks = set(ordering(group, rule)[:review_count])
                saved = {
                    i for i, r in enumerate(group) if int(r["saved"][policy + "__" + rule])
                }
                assert picks == saved
                hits[rule] = picks & targets
                assert len(hits[rule]) == int(reference[rule])
            if status:
                continue
            history_hits, forecast_hits = (hits[rule] for rule in RULES)
            summary["groups"] += 1
            summary["reviews_after_within"] += review_count
            summary["visits"] += len(group)
            summary["transitions"] += len(targets)
            summary["history_flagged"] += len(history_hits)
            summary["forecast_flagged"] += len(forecast_hits)
            summary["history_only"] += len(history_hits - forecast_hits)
            summary["forecast_only"] += len(forecast_hits - history_hits)
            if len(history_hits) > len(forecast_hits):
                summary["history_more"] += 1
            elif len(forecast_hits) > len(history_hits):
                summary["forecast_more"] += 1
            else:
                summary["same_count"] += 1
            if 0 < review_count < len(group) and 0 < len(targets) < len(group):
                summary["mixed_groups_with_partial_reviews"] += 1
                summary["reviews_in_mixed_partial_groups"] += review_count
    # These are checks on completed totals, never inputs to the rankings.
    for policy, expected in zip(RULES, ((34, 3, 80, 15, 28), (37, 2, 75, 16, 26)), strict=True):
        totals_for_policy = stats[policy]
        assert (
            totals_for_policy["groups"],
            totals_for_policy["visits"],
            totals_for_policy["transitions"],
        ) == (150, 465, 65)
        assert (
            totals_for_policy["history_more"],
            totals_for_policy["forecast_more"],
            totals_for_policy["same_count"],
        ) == (2, 2, 146)
        assert (
            totals_for_policy["history_flagged"]
            == totals_for_policy["forecast_flagged"]
            == expected[0]
        )
        assert (
            totals_for_policy["history_only"]
            == totals_for_policy["forecast_only"]
            == expected[1]
        )
        assert (
            totals_for_policy["reviews_after_within"],
            totals_for_policy["mixed_groups_with_partial_reviews"],
            totals_for_policy["reviews_in_mixed_partial_groups"],
        ) == expected[2:]
    return stats


def lab(visit):
    """Keep the original reporting precision and any less-than signs for the case table."""
    return {
        "date": visit["day"].isoformat(),
        "nh_mg_l": visit["nh3_n_mg_l"],
        "ss_mg_l": visit["ss_mg_l"],
    }


def case(groups, basin, size, history_places, forecast_places):
    """Locate a previously chosen example by its unique composition and workload."""
    matches = [
        (day, cohort)
        for (day, region, high), cohort in groups.items()
        if region == basin.upper()
        and not high
        and len(cohort) == size
        and occupied(cohort, "history") == history_places
        and occupied(cohort, "concentration") == forecast_places
    ]
    assert len(matches) == 1
    day, group = matches[0]
    ranks = {rule: ordering(group, rule) for rule in RULES}
    counts = {rule: occupied(group, rule) for rule in RULES}
    if basin == "Muar":
        labels = {
            "A": ranks["history"][0],
            "B": ranks["history"][1],
            "C": ranks["concentration"][1],
        }
    else:
        assert basin == "Langat"
        labels = dict(zip("DEFG", ranks["history"], strict=True))
    assert len(set(labels.values())) == len(labels)
    assert ranks["history"][0] == ranks["concentration"][0]
    stations = {}
    for letter, i in labels.items():
        row = group[i]
        past = row["past"]
        stations[letter] = dict(
            previous=lab(past[-1]),
            next=lab(row["target"]),
            assumed_available=(past[-1]["day"] + DELAY).isoformat(),
            prior_samples=len(past),
            prior_highs=sum(v["high"] for v in past),
            high_in_last_six=sum(v["high"] for v in past[-6:]),
            ss_last_six_mg_l=[v["ss_mg_l"] for v in past[-6:]],
            history_pct=round(100 * row["risk"]["history"], 2),
            forecast_pct=round(100 * row["risk"]["concentration"], 2),
            history_rank=ranks["history"].index(i) + 1,
            forecast_rank=ranks["concentration"].index(i) + 1,
            transition=bool(row["target"]["high"]),
        )
    # Letters are local to each example. The private reports still contain
    # real sampling dates and measurements, so do not share those reports.
    reverse = {i: letter for letter, i in labels.items()}

    def choice(method, n):
        """Take the first n records in rank order, then count newly high samples."""
        picks = ranks[method][:n]
        return {
            "reviews": n,
            "selected": [reverse[i] for i in picks],
            "flagged": sum(group[i]["target"]["high"] for i in picks),
        }

    return dict(
        decision_date=day,
        eligible=len(group),
        same_date_basin_after_high=len(groups.get((day, basin.upper(), 1), [])),
        transitions=sum(r["target"]["high"] for r in group),
        independent={rule: choice(rule, counts[rule]) for rule in RULES},
        matched={
            str(n): {rule: choice(rule, n) for rule in RULES}
            for n in sorted(set(counts.values()))
        },
        stations=stations,
    )


def report(series, results):
    """Reconstruct the two evaluation years and check the two retrospective examples."""
    folder = results / "primary/tables"
    saved = {
        (int(r["year"]), r["station"], int(r["round"])): r
        for r in read_csv(folder / "decisions.csv")
    }
    assert len(saved) == 600
    groups = defaultdict(list)
    errors = residuals(series)
    for year in (2024, 2025):
        year_replay(series, errors, year, saved, groups)
    summary = matched_summary(groups, folder)
    # These illustrations were chosen after observing the results. No dates,
    # individual measurements or station identifiers are embedded here.
    cases = {
        "Muar": case(groups, "Muar", 18, 2, 2),
        "Langat": case(groups, "Langat", 4, 3, 2),
    }
    assert cases["Muar"]["transitions"] == 1 and cases["Langat"]["transitions"] == 2
    for name, item in cases.items():
        expect = [1, 0] if name == "Muar" else [1, 2]
        for setting in item["matched"].values():
            assert [setting[r]["flagged"] for r in RULES] == expect
    return dict(
        passed=True,
        workbook_visits_checked=1500,
        primary_decisions_checked=600,
        reporting_delay_days=DELAY.days,
        groups=150,
        matched=summary,
        cases=cases,
    )
