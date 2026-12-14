"""Evaluate the selected visits on Sungai Kulim and Sungai Kelantan.

Start with main. It creates the shortlists, tests the information available at each decision
and checks how strongly particular stations or sampling periods affect the comparisons. Here
resampling keeps all selections fixed. The separate capacity analysis recalculates
selections on each resampled roster.
"""

from geography import *
import scipy, threadpoolctl

B = 10000


def designs(a):
    """Draw stations within basin or sampling weeks within year and return visit weights."""
    for ix, (unit, col, by) in enumerate(
        [("station", "station", "basin"), ("week", "target_week", "year")]
    ):
        rng = np.random.default_rng(SEED + ix)
        weights = np.zeros((B, len(a)), dtype=np.int16)
        nc = 0
        for _, block in a.groupby(by):
            group, keys = pd.factorize(block[col], sort=True)
            n = len(keys)
            counts = rng.multinomial(n, np.full(n, 1 / n), size=B)
            # Every visit in a resampled station or week receives the same count. Both methods
            # see exactly the same repeated or omitted visits.
            weights[:, block.index] = counts[:, group]
            nc += n
        yield unit, nc, weights.astype(float)


def ci(x):
    """Return the central 95 percent of the finite draws and the number used."""
    y = x[np.isfinite(x)]
    lo, hi = np.quantile(y, [0.025, 0.975]) if len(y) else [np.nan, np.nan]
    return dict(lo=lo, hi=hi, valid=len(y))


def resample(a):
    """Use paired draws to compare fixed shortlists and two patterns of prior measurements."""
    assert np.array_equal(a.index, np.arange(len(a)))
    pairs = [
        ("independent", "concentration", "history"),
        ("priority_change", "priority", "equal"),
        ("history_schedule", "history__concentration", "history"),
        ("concentration_schedule", "concentration", "concentration__history"),
        ("logistic_schedule", "priority__concentration", "priority__history"),
    ]
    measures = dict(
        transitions=a.new,
        other_high=a.other,
        all_high=a.high,
        after_six=a.clear6 * a.new,
        recent=(1 - a.clear6) * a.new,
        after_within=1 - a.prior_high,
    )
    paired = []
    contrast = []
    for unit, nc, W in designs(a):
        for name, m, h in pairs:
            for label, status in measures.items():
                x = a[m] * status
                y = a[h] * status
                both = count(x * y)
                m_only = count(x) - both
                h_only = count(y) - both
                # Subtract the two methods visit by visit before applying the weights. Shared
                # hits cancel and only visits gained or lost affect the difference.
                paired.append(
                    dict(
                        test=name,
                        measure=label,
                        first=m,
                        second=h,
                        unit=unit,
                        clusters=nc,
                        possible=count(status),
                        first_total=count(x),
                        second_total=count(y),
                        shared=both,
                        gained=m_only,
                        lost=h_only,
                        net=m_only - h_only,
                        **ci(W @ (x - y).to_numpy()),
                    )
                )
        with np.errstate(invalid="ignore", divide="ignore"):
            for river, g in comparison_areas(a):
                r = g[(g.prior_high == 0) & (g.clear6 == 0)]
                s = g[g.clear6 == 1]
                # Both subsets follow a sample within limits. The first contains at least one
                # high reading in the last six samples. The second has none. A draw can omit
                # one subset.
                rr = W[:, r.index] @ r.new.to_numpy() / W[:, r.index].sum(axis=1)
                ss = W[:, s.index] @ s.new.to_numpy() / W[:, s.index].sum(axis=1)
                contrast.append(
                    dict(
                        unit=unit,
                        river=river,
                        recent_visits=len(r),
                        recent_hits=count(r.new),
                        within6_visits=len(s),
                        within6_hits=count(s.new),
                        difference_pp=100 * (r.new.mean() - s.new.mean()),
                        **ci(100 * (rr - ss)),
                    )
                )
    save(paired, "paired_changes")
    save(contrast, "past_six_contrast")


def concentration_checks(a):
    """Summarise transition clusters and recalculate counts after omitting each group."""
    # Describe clusters of transition visits without equating a date with a single event.
    out = []
    infl = []
    dates = []
    for by in ["target_date", "target_week", "station"]:
        for (river, unit), g in a.groupby(["river", by]):
            if by != "station" and count(g.new):
                out.append(
                    dict(
                        group=by,
                        river=river,
                        value=str(unit).split(" ")[0],
                        visits=len(g),
                        transitions=count(g.new),
                        nh=count(g.new * g.nh_high),
                        ss=count(g.new * g.ss_high),
                        after_six=count(g.new * g.clear6),
                        **{p: count(g[p] * g.new) for p in NAMES},
                        **{p + "_after_six": count(g[p] * g.new * g.clear6) for p in NAMES},
                    )
                )
        for unit, g in a.groupby(by):
            b = a.drop(g.index)
            infl.append(
                dict(
                    omit=by,
                    value=str(unit).split(" ")[0],
                    visits_removed=len(g),
                    transitions_removed=count(g.new),
                    **{p + "_remaining": count(b[p] * b.new) for p in NAMES},
                    **{p + "_within6_remaining": count(b[p] * b.new * b.clear6) for p in NAMES},
                    net=count(b.new * (b.concentration - b.history)),
                )
            )
    clusters = pd.DataFrame(out)
    save(clusters, "transition_calendar")
    save(infl, "omissions")
    for (by, river), g in clusters.groupby(["group", "river"]):
        dates.append(
            dict(
                group=by,
                river=river,
                unique_units=len(g),
                **{p: count(g[p] > 0) for p in NAMES},
            )
        )
    save(dates, "dates_reached")


def validate(annual, a):
    """Check for reliance on later information and verify observed totals."""
    # Future scores and release dates may change; already issued decisions must stay unchanged.
    tests = 0
    for year in Y:
        q = annual[7, year].copy()
        baseline = alloc(q, 14)
        for date in sorted(q.release.unique())[:-1]:
            f = q.release > date
            alt = q.copy()
            # Change the scores for later visits and bring all later releases to tomorrow. If
            # earlier decisions change, they depended on information unavailable at that time.
            alt.loc[f, ["logit", "ridge", "rate6"]] = (
                1.0 - alt.loc[f, ["logit", "ridge", "rate6"]]
            )
            alt.loc[f, "prior_high"] = 1 - alt.loc[f, "prior_high"]
            alt.loc[f, "release"] = date + pd.Timedelta(days=1)
            assert alloc(alt, 14).loc[~f, NAMES].equals(baseline.loc[~f, NAMES])
            tests += 1
    assert (a.new == ((a.prior_high == 0) & (a.high == 1))).all()
    assert ((a.high == 1) == ((a.nh > 0.9) | (a.ss > 150))).all()
    assert (a.new + a.other == a.high).all() and (a.lead_days > 0).all()
    assert (a.groupby("year")[NAMES].sum() == 14).to_numpy().all()
    assert (a.groupby(["year", "river"])[NAMES].sum() >= 2).to_numpy().all()
    assert a.groupby("station").size().eq(12).all()
    assert a.loc[a.new == 1, "first_record"].sum() == 0
    assert (a.loc[a.new == 1, ["nh_high", "ss_high"]].sum().to_numpy() == [1, 22]).all()
    assert (a.groupby("year").new.sum().to_numpy() == [9, 14]).all()
    write(
        dict(
            prefix_perturbations=tests,
            policies_per_test=4,
            all_unchanged=True,
            scenarios=len(list(settings())),
            draws_per_design=B,
            seed_station=SEED,
            seed_week=SEED + 1,
            station_clusters_per_basin=a.groupby("basin").station.nunique().to_dict(),
            week_clusters_per_year=a.groupby("year").target_week.nunique().to_dict(),
            visits=len(a),
            outcomes_verified=True,
            annual_and_basin_limits_verified=True,
            scipy=scipy.__version__,
            threadpoolctl=threadpoolctl.__version__,
        ),
        "verification",
    )


def compare_networks(paper, a):
    """Place predictive accuracy and selection results side by side for both networks."""
    # This descriptive comparison does not enter any training or decisions.
    base = paper / "Analysis" / "primary" / "tables" / "decisions.csv"
    source = pd.read_csv(base)
    assert len(source) == 600 and source.new.sum() == 65 and source.station.nunique() == 50
    assert source.new @ source.history == 34 and source.new @ source.concentration == 37
    assert not set(source.station) & set(a.station)
    results = []
    for area, g in [("primary", source), ("transfer", a)]:
        z = g[g.prior_high == 0]
        for p in NAMES:
            col = "logit" if p == "equal" else FAMILIES[p]
            results.append(
                dict(
                    network=area,
                    policy=p,
                    stations_available=g.station.nunique(),
                    within=len(z),
                    nh_only=count(z.nh_high * (1 - z.ss_high)),
                    ss_only=count(z.ss_high * (1 - z.nh_high)),
                    both=count(z.ss_high * z.nh_high),
                    auroc=roc_auc_score(z.new, z[col]),
                    **totals(g, p),
                )
            )
    save(results, "network_comparison")


def main(paper):
    """Run the geographical analysis and print a summary of the main two-year comparison."""
    with threadpool_limits(limits=1):
        annual = get_scores(paper)
        a = replay_all(annual)
        diagnostics(a)
        validate(annual, a)
        resample(a)
        concentration_checks(a)
        compare_networks(paper, a)
    print("Verified", len(a), "visits.", len(list(settings())), "scenarios.")
    print(
        pd.read_csv(T / "primary.csv")
        .query("river=='Both' and period=='both'")[
            ["rule", "reviews", "after_within", "transitions", "other_high", "all_high"]
        ]
        .to_string(index=False)
    )
