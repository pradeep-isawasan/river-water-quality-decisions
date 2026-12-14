"""Describe how often readings rise again after a sample within both limits.

Compare stations' visits with at least one high sample in the previous six
against visits where all six were within limits. Both groups require the
immediately preceding sample to be within limits. A station can contribute
visits to both groups. The comparisons describe associations.
"""

from pathlib import Path
import sys
import hashlib
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
PAPER = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT.parents[2]
SHA256 = {
    "Selangor": "35b7cdbb9a361d922eca95fe7c2af72408b026307ad4932d27b31e3b0108e47e",
    "Johor": "03149ad8848524f092ccb9c25bc0cb9453f3bc07f74ab50f16b9daa0b2588c01",
}
N_BOOT, SEED = 10_000, 20261212


def save(df, name):
    """Write a recurrence table using the precision of the study reference files."""
    pd.DataFrame(df).to_csv(OUT / (name + ".csv"), index=False, float_format="%.8f")


def load():
    """Verify the primary extracts and flag high readings in chronological order.

    The n and s flags represent ammoniacal nitrogen and suspended solids.
    A reading exactly at the screening limit is within limits.
    """
    parts = []
    for state, checksum in SHA256.items():
        path = PAPER / "Dataset" / f"JAS_water_quality_{state}_2021-2025.csv"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checksum, path
        parts.append(pd.read_csv(path, dtype=str, keep_default_na=False))
    visits = pd.concat(parts).rename(columns={"jas_station_id": "station"})
    visits = visits.sort_values(["station", "sample_datetime"]).reset_index(drop=True)
    visits["date"] = pd.to_datetime(visits.sample_datetime).dt.normalize()
    visits["year"] = visits.date.dt.year
    assert len(visits) == 1500 and visits.station.nunique() == 50
    assert visits.groupby("station").basin.nunique().eq(1).all()
    assert not visits.duplicated(["station", "date"]).any()
    assert visits.groupby(["station", "year"]).size().eq(6).all()
    # Check that each reported upper bound is low enough to classify the sample.
    for label, col, limit in [("n", "nh3_n_mg_l", 0.9), ("s", "ss_mg_l", 150.0)]:
        censored = visits[col].str.startswith("<")
        values = visits[col].str.lstrip("<").astype(float)
        assert np.isfinite(values).all() and values[censored].le(limit).all()
        visits[label] = values.gt(limit)
    visits["high"] = visits.n | visits.s
    return visits


def histories(visits):
    """Describe the history preceding each 2024–2025 sample at its station.

    Use the 18 visits in 2021–2023 to define baseline risk bands. For each
    later visit, compare the last six samples with the entire observed past.
    Keep track of whether the same indicator has previously exceeded its limit.
    """
    rows = []
    for station, group in visits.groupby("station"):
        dates = group.date.reset_index(drop=True)
        flags = group[["n", "s"]].to_numpy()
        high = flags.any(axis=1)
        assert len(group) == 30 and dates.iloc[18].year == 2024 and dates.iloc[17].year == 2023
        baseline = high[:18].sum()
        band = "0" if not baseline else "1–2" if baseline < 3 else "3–18"
        for target in range(18, 30):
            past, recent = flags[:target], flags[target - 6 : target]
            gap = (dates[target] - dates[target - 1]).days
            history_group = (
                "recent" if recent.any() else "older_only" if past.any() else "none_recorded"
            )
            rows.append(
                dict(
                    station=station,
                    basin=group.basin.iloc[0],
                    date=dates[target],
                    year=dates[target].year,
                    gap_days=gap,
                    baseline_high=baseline,
                    band=band,
                    previous_within=not high[target - 1],
                    three_within=not high[target - 3 : target].any(),
                    six_within=not recent.any(),
                    high=high[target],
                    n=flags[target, 0],
                    s=flags[target, 1],
                    earlier=history_group,
                    same_recent=bool((flags[target] & recent.any(axis=0)).any()),
                    same_ever=bool((flags[target] & past.any(axis=0)).any()),
                    days_six_back=(dates[target] - dates[target - 6]).days,
                )
            )
    evaluation = pd.DataFrame(rows)
    evaluation["week"] = evaluation.date.dt.to_period("W-SUN").astype(str)
    evaluation["gap_band"] = np.select(
        [evaluation.gap_days.lt(58), evaluation.gap_days.le(65)],
        ["<58", "58–65"],
        default=">65",
    )
    assert len(evaluation) == 600 and evaluation.high.sum() == 134
    assert (
        evaluation.previous_within.sum() == 465
        and (evaluation.high & evaluation.previous_within).sum() == 65
    )
    return evaluation


def strata(a):
    """Yield all visits and then groups by year, basin, history and sampling interval."""
    yield "pooled", "both", a
    for by in ["year", "basin", "band", "gap_band"]:
        for value, t in a.groupby(by):
            yield by, value, t
    for (year, basin), t in a.groupby(["year", "basin"]):
        yield "year_basin", f"{year}_{basin}", t


def count(a):
    """Count high visits, stations affected and which indicators crossed their limits."""
    events = a[a.high]
    return dict(
        eligible=len(a),
        stations=a.station.nunique(),
        high=len(events),
        event_stations=events.station.nunique(),
        high_pct=100 * len(events) / len(a) if len(a) else np.nan,
        nitrogen_only=(events.n & ~events.s).sum(),
        solids_only=(~events.n & events.s).sum(),
        both=(events.n & events.s).sum(),
        same_indicator_in_last_six=events.same_recent.sum(),
        same_indicator_since_2021=events.same_ever.sum(),
    )


def descriptions(a):
    """Compare transition rates and describe the spacing of earlier visits.

    The standardised comparison gives each baseline risk band the same
    weight in both history groups. Its weights come from all eligible visits.
    """
    risks, histories, durations = [], [], []
    # Restrict the main comparison to a previous sample within both limits.
    # The recent group then has a high sample two to six visits back.
    for by, value, t in strata(a):
        x = t[t.previous_within]
        r, c = x[~x.six_within], x[x.six_within]
        risks.append(
            dict(
                stratum=by,
                level=value,
                eligible=len(x),
                stations=x.station.nunique(),
                station_overlap=len(set(r.station) & set(c.station)),
                recent_visits=len(r),
                recent_stations=r.station.nunique(),
                recent_high=r.high.sum(),
                recent_pct=100 * r.high.mean(),
                six_within_visits=len(c),
                six_within_stations=c.station.nunique(),
                six_within_high=c.high.sum(),
                six_within_pct=100 * c.high.mean(),
                difference_pp=100 * (r.high.mean() - c.high.mean()),
            )
        )
        for prior, grp in [
            ("one_within", x),
            ("three_within", t[t.three_within]),
            ("six_within", c),
            ("recent", r),
            ("older_only", c[c.earlier == "older_only"]),
            ("none_recorded", c[c.earlier == "none_recorded"]),
        ]:
            histories.append(dict(stratum=by, level=value, history=prior, **count(grp)))
        if by in ["pooled", "year", "basin"]:
            for measure in ["gap_days", "days_six_back"]:
                z = x[measure]
                durations.append(
                    dict(
                        stratum=by,
                        level=value,
                        measure=measure,
                        eligible=len(z),
                        min_days=z.min(),
                        q1_days=z.quantile(0.25),
                        median_days=z.median(),
                        q3_days=z.quantile(0.75),
                        max_days=z.max(),
                    )
                )
    h = pd.DataFrame(histories)
    assert (h.high == h.nitrogen_only + h.solids_only + h.both).all()
    assert (h.same_indicator_in_last_six <= h.same_indicator_since_2021).all()
    save(h, "history_counts")
    save(risks, "history_contrasts")
    save(durations, "sampling_intervals")
    # Apply a common mix of baseline risk bands before taking the difference.
    b = pd.DataFrame(risks).query('stratum=="band"').copy()
    assert b.eligible.sum() == 465 and min(b.recent_visits.min(), b.six_within_visits.min()) > 0
    r, c = np.average(b[["recent_pct", "six_within_pct"]], axis=0, weights=b.eligible)
    save(
        [dict(eligible=b.eligible.sum(), recent_pct=r, six_within_pct=c, difference_pp=r - c)],
        "baseline_standardised",
    )
    v = a[a.high & a.previous_within]
    audit = []
    for (h, k), e in v.groupby(
        ["earlier", np.where(v.n & v.s, "both", np.where(v.s, "solids_only", "nitrogen_only"))]
    ):
        audit.append(
            dict(
                history=h,
                current_indicator=k,
                transitions=len(e),
                same_in_six=e.same_recent.sum(),
                different_only_in_six=(~e.same_recent & (e.earlier == "recent")).sum(),
                same_since_2021=e.same_ever.sum(),
                different_only_since_2021=(~e.same_ever & (e.earlier != "none_recorded")).sum(),
                no_previous_high=(e.earlier == "none_recorded").sum(),
            )
        )
    save(audit, "indicator_history")
    print("2021–2023 standardised", r, c, r - c)
    print("History split\n", pd.DataFrame(audit).to_string(index=False))


def contrasts(a):
    """Compare transition percentages under several ways of weighting stations.

    First resample entire stations or weeks within years. Then restrict the
    comparison to stations observed under both histories and compare equal
    station weights with visit and overlap weights.
    """
    # Start from all targets. Assign zero contributions to ineligible observations.
    targets = a.assign(recent=a.previous_within & ~a.six_within, within=a.six_within)
    targets["r_high"] = targets.high & targets.recent
    targets["c_high"] = targets.high & targets.within
    cols = ["recent", "within", "r_high", "c_high"]
    station_counts = targets.groupby("station")[cols].sum()
    week_counts = targets.groupby(["year", "week"])[cols].sum()
    assert len(station_counts) == 50 and len(week_counts) == 68
    prng = np.random.default_rng(SEED)

    def draws(k):
        """Sample k clusters with replacement and return the counts for each draw."""
        return prng.multinomial(k, np.repeat(1 / k, k), size=N_BOOT)

    station_draws = draws(len(station_counts))
    week_draws = np.column_stack([draws(len(g)) for _, g in week_counts.groupby(level=0)])

    def risk(totals):
        """Convert high counts to percentages using the two respective group sizes."""
        if (totals[:, :2] <= 0).any():
            raise ValueError("Empty history group in bootstrap replicate")
        return 100 * totals[:, 2:] / totals[:, :2]

    def summary(name, unit, counts, point, replicates):
        """Report the observed percentage-point difference and its 95% bootstrap interval."""
        diff = replicates[:, 0] - replicates[:, 1]
        lo, hi = np.quantile(diff, [0.025, 0.975], method="inverted_cdf")
        return dict(
            contrast=name,
            resample_by=unit,
            clusters=counts,
            replicates=N_BOOT,
            recent_pct=point[0],
            six_within_pct=point[1],
            difference_pp=point[0] - point[1],
            lower_pp=lo,
            upper_pp=hi,
        )

    point = risk(station_counts.sum().to_numpy()[None, :])[0]
    stats = [
        summary(
            "all_eligible",
            "station",
            len(station_counts),
            point,
            risk(station_draws @ station_counts.to_numpy()),
        ),
        summary(
            "all_eligible",
            "week_within_year",
            len(week_counts),
            point,
            risk(week_draws @ week_counts.to_numpy()),
        ),
    ]
    # A station must appear under each history for a within-station comparison.
    shared = station_counts[(station_counts.recent > 0) & (station_counts.within > 0)]
    assert len(shared) == 19
    equal = risk(shared.to_numpy())
    common_draws = draws(len(shared))
    stats.append(
        summary(
            "equal_weight_shared_stations",
            "station",
            len(shared),
            equal.mean(axis=0),
            common_draws @ equal / len(shared),
        )
    )
    stats.append(
        summary(
            "visit_weight_shared_stations",
            "station",
            len(shared),
            risk(shared.sum().to_numpy()[None, :])[0],
            risk(common_draws @ shared.to_numpy()),
        )
    )
    # Harmonic-mean weights (up to a common factor) emphasise stations
    # with more observations on both sides of the comparison.
    overlap = (shared.recent * shared.within / (shared.recent + shared.within)).to_numpy()
    stats.append(
        summary(
            "overlap_weight_shared_stations",
            "station",
            len(shared),
            np.average(equal, axis=0, weights=overlap),
            (common_draws @ (equal * overlap[:, None])) / (common_draws @ overlap)[:, None],
        )
    )
    save(stats, "cluster_intervals")
    station_counts["composition"] = np.select(
        [
            (station_counts.recent > 0) & (station_counts.within > 0),
            station_counts.recent > 0,
            station_counts.within > 0,
        ],
        ["shared", "recent_only", "six_within_only"],
        default="no_eligible",
    )
    station_counts["difference_pp"] = 100 * (
        station_counts.r_high / station_counts.recent
        - station_counts.c_high / station_counts.within
    )
    mix = station_counts.groupby("composition").agg(
        stations=("recent", "size"),
        recent_visits=("recent", "sum"),
        recent_high=("r_high", "sum"),
        six_within_visits=("within", "sum"),
        six_within_high=("c_high", "sum"),
    )
    save(mix.reset_index(), "station_composition")
    save(station_counts.reset_index(), "station_counts")
    # An outcome today may become part of the next six visits' histories.
    # Count how often a high sample after six within-limit visits later contributes
    # to the recent-high group in the evaluation period.
    occurrences = []
    for _, g in targets.groupby("station"):
        g = g.reset_index(drop=True)
        for i in g.index[g.c_high]:
            earlier_recent = g.iloc[:i].recent.any()
            later_recent = g.iloc[i + 1 : i + 7].recent.any()
            occurrences.append(
                dict(
                    earlier_recent_group=earlier_recent,
                    contributes_to_later_recent_group=later_recent,
                )
            )
    feedback = pd.DataFrame(occurrences).value_counts().rename("visits").reset_index()
    save(feedback, "window_overlap")
    print(pd.DataFrame(stats).to_string(index=False))
    print(mix.to_string())
    print(feedback.to_string(index=False))


if __name__ == "__main__":
    data = histories(load())
    descriptions(data)
    contrasts(data)
