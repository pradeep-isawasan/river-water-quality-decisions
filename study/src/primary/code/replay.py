"""Replay review decisions at the 50 primary stations in 2024 and 2025.

Start at replay(). Each row represents a possible review before the next sample.
alloc() allows each policy to choose how many records to review on each date.
rematch() then holds the number in each group fixed so that only the ranking
changes. totals() checks which selected visits subsequently had high readings.
"""

from models import (
    np,
    pd,
    Path,
    sys,
    sklearn,
    hashlib,
    json,
    platform,
    EXPECTED,
    SEED,
    LIMIT,
    load,
    pairs,
    score,
    tune,
    solve,
    tie,
    sha,
    threadpool_limits,
)
from itertools import product, combinations
from sklearn.metrics import roc_auc_score, average_precision_score
import scipy

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "tables"
C = ROOT / "checks"
T.mkdir(exist_ok=True)
C.mkdir(exist_ok=True)
# P lists the five policies. R lists the three rankings used in matched comparisons.
P = ["fixed", "equal", "priority", "history", "concentration"]
R = ["history", "priority", "concentration"]
Y = [2024, 2025]


def save(data, name, sub=T):
    """Write a results table in the common CSV format used for reproducibility checks."""
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)
    data.to_csv(
        sub / (name + ".csv"), index=False, float_format="%.12g", date_format="%Y-%m-%d"
    )


def write(obj, name):
    """Save settings and checks as JSON, converting NumPy values to ordinary scalars."""
    (C / (name + ".json")).write_text(
        json.dumps(
            obj, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)
        )
        + "\n"
    )


def count(z):
    """Sum binary indicators or signed changes and return a plain integer."""
    return int(np.asarray(z).sum())


def ratio(n, d):
    """Leave a rate undefined when no observations qualify for its denominator."""
    return n / d if d else np.nan


def history_fields(d, v):
    """Summarise the station history before each evaluation visit.

    For each half-life, a high reading that many samples before the latest
    reading contributes half as much weight. The main analysis uses six samples.
    The two alternatives test sensitivity to shorter and longer memory.
    """
    # The first 18 visits cover 2021–2023. Positions 18–29 cover the two test years.
    summaries = []
    for station, visits in d.groupby("station"):
        rows = visits.index.to_numpy()
        highs = v[rows, :2] > LIMIT
        for target in range(18, 30):
            previous_flags = highs[:target]
            any_high = previous_flags.any(axis=1)
            summary = dict(
                station=station,
                target_date=d.loc[rows[target], "date"],
                clear3=int(not any_high[-3:].any()),
                clear6=int(not any_high[-6:].any()),
                first_record=int(not any_high.any()),
                prior_nh=int(previous_flags[-1, 0]),
                prior_ss=int(previous_flags[-1, 1]),
            )
            for half_life in [3, 6, 12]:
                summary["rate" + str(half_life)] = np.average(
                    any_high, weights=2.0 ** (-np.arange(len(any_high))[::-1] / half_life)
                )
            summaries.append(summary)
    return pd.DataFrame(summaries)


def watchlists(q, d, v):
    """Select five stations per indicator by their pre-year exceedance rates.

    The fixed policy reviews all visits to the union of the lists. Return
    the hash-ordered choice first and retain alternatives tied at fifth place
    to check the influence of that choice.
    """
    release = d.date + pd.to_timedelta(int(q.lag.iloc[0]), unit="D")
    available = release <= pd.Timestamp(int(q.year.iloc[0]) - 1, 12, 31)
    possible_lists = []
    for indicator in range(2):
        released = pd.DataFrame(
            {
                "station": d.station[available],
                "high": v[available, indicator] > LIMIT[indicator],
            }
        )
        rates = released.groupby("station").high.mean().reset_index()
        rates["tie"] = rates.station.map(lambda x: hashlib.sha256(x.encode()).hexdigest())
        ranked = rates.sort_values(["high", "tie"], ascending=[False, True])
        cutoff = ranked.high.iloc[4]
        above_cutoff = list(ranked.station[ranked.high > cutoff])
        tied = list(ranked.station[ranked.high == cutoff])
        possible_lists.append(
            [
                set(above_cutoff + list(tie_choice))
                for tie_choice in combinations(tied, 5 - len(above_cutoff))
            ]
        )
    return [
        q.station.isin(nitrogen | solids).astype(int).to_numpy()
        for nitrogen, solids in product(*possible_lists)
    ]


def alloc(q, budget=60, weight=3, floor=2, half=6, seed=SEED, placeholder="base", pools="year"):
    """Build a separate shortlist for each scoring rule at the same review capacity.

    The main analysis gives three times the weight to a high next sample if
    the previous sample was within both limits. This favours finding transitions.
    The equal-weight rule uses the same logistic predictions without that priority.
    """
    # Keep the original annual scores intact when trying alternative policies.
    q = q.copy()
    keys = [tie(yr, station, i, seed) for yr, station, i in zip(q.year, q.station, q["round"])]
    q["tiebreak"] = np.argsort(np.argsort(keys))
    q["history_score"] = q["rate" + str(half)]
    score_columns = {
        "priority": "logit",
        "equal": "logit",
        "history": "history_score",
        "concentration": "ridge",
    }
    # Policy columns hold binary decisions. In particular, "history" now records
    # whether the record was selected. "history_score" retains its weighted rate.
    for name in score_columns:
        q[name] = 0
    pools_to_review = q.groupby("round") if pools == "round" else [(0, q)]
    for _, pool in pools_to_review:
        roster = pool.reset_index(drop=True)
        capacity = budget // 6 if pools == "round" else budget
        basin_minima = {b: floor for b in roster.basin.unique()}
        for name, score_column in score_columns.items():
            priority_weight = 1 if name == "equal" else weight
            live_score = roster[score_column].to_numpy() * (
                1 + (priority_weight - 1) * (1 - roster.prior_high.to_numpy())
            )
            # Before release, add the extra transition weight to the overall high rate.
            future_value = (
                roster[placeholder + "_high"]
                + (priority_weight - 1) * roster[placeholder + "_new"]
            ).to_numpy()
            selected = solve(
                roster[["basin", "release"]],
                capacity,
                basin_minima,
                live_score,
                future_value,
                roster.tiebreak.to_numpy(),
            )
            q.loc[pool.index, name] = selected
            assert (
                selected.sum() == capacity
                and pd.Series(selected).groupby(roster.basin).sum().min() >= floor
            )
    return q


def rematch(a):
    """Keep each group's review count and change the order of the candidates.

    A group shares a release date, basin and previous high/within status.
    For example, history__concentration fills the places assigned by recent
    history with the records ranked highest by the concentration forecasts.
    This is a retrospective comparison of rankings.
    """
    # The outcome counts describe the groups. Only scores and tie breaks set ranks.
    a = a.copy()
    group_keys = ["release", "basin", "prior_high"]
    groups = a.groupby(group_keys, sort=True)
    a["cohort_size"] = groups.high.transform("size")
    a["cohort_events"] = groups.high.transform("sum")
    for schedule in R:
        a[schedule + "_n"] = groups[schedule].transform("sum")
    for model, score_column in zip(R, ["history_score", "logit", "ridge"]):
        rank = (
            a.sort_values([score_column, "tiebreak"], ascending=[False, True])
            .groupby(group_keys)
            .cumcount()
            .reindex(a.index)
        )
        # Ranks start at zero. Two available places admit ranks zero and one.
        for schedule in R:
            selected = (rank < a[schedule + "_n"]).astype(int)
            a[schedule + "__" + model] = selected
            assert selected.sum() == a[schedule].sum()
            if schedule == model:
                assert np.array_equal(selected, a[schedule])
    return a


def totals(a, f):
    """Count reviews and outcomes for the selection flag named by f.

    Recall asks what share of events appeared on the shortlist. Yield asks
    what share of reviewed records had the outcome. A review is simulated.
    """
    reviewed = a[a[f] == 1]
    review_count = len(reviewed)
    transitions = count(reviewed.new)
    other_high = count(reviewed.other)
    prior_within = count(reviewed.prior_high == 0)
    high = count(reviewed.high)
    return dict(
        slots=len(a),
        reviews=review_count,
        stations=reviewed.station.nunique(),
        basins=reviewed.basin.nunique(),
        after_within=prior_within,
        transitions=transitions,
        other_high=other_high,
        all_high=high,
        transitions_possible=count(a.new),
        other_possible=count(a.other),
        high_possible=count(a.high),
        transitions_missed=count(a.new) - transitions,
        other_missed=count(a.other) - other_high,
        all_high_missed=count(a.high) - high,
        non_high_reviewed=review_count - high,
        yield_among_prior_within=ratio(transitions, prior_within),
        transition_recall=ratio(transitions, count(a.new)),
        overall_yield=ratio(high, review_count),
        overall_recall=ratio(high, count(a.high)),
        after_six=count(reviewed.clear6),
        after_six_hits=count(reviewed.clear6 * reviewed.high),
        ammonia_high=count(reviewed.nh_high),
        solids_high=count(reviewed.ss_high),
        both_high=count(reviewed.ss_high * reviewed.nh_high),
    )


def periods(a):
    """Summarise both evaluation years together and then each year separately."""
    yield "both", a
    for year in Y:
        yield str(year), a[a.year == year]


def scenarios():
    """List the main replay and the settings varied in each sensitivity analysis."""
    yield "main", {}
    yield "lag14", dict(lag=14)
    for n in [30, 45, 75, 90]:
        yield "budget" + str(n), dict(budget=n)
    for f in [0, 1, 4, 6]:
        yield "floor" + str(f), dict(floor=f)
    for w in [1, 1.5, 2, 5, 10]:
        yield "weight" + str(w), dict(weight=w)
    for half in [3, 12]:
        yield "half" + str(half), dict(half=half)
    yield "by_round", dict(pools="round", floor=1)
    yield "unshrunk", dict(placeholder="raw")
    yield "other_ties", dict(seed=SEED + 1)


def settings(kw):
    """Apply the requested changes to the main policy and reporting assumptions."""
    return (
        dict(
            budget=60,
            weight=3,
            floor=2,
            lag=7,
            half=6,
            seed=SEED,
            pools="year",
            placeholder="base",
        )
        | kw
    )


def replay(paper):
    """Fit, score, allocate and compare policies across the two evaluation years.

    Return the main decision table and the annual scores for each reporting
    delay. The latter allow a second implementation to verify the model fits.
    """
    visits, measurements, censored = load(paper)
    visit_pairs, X = pairs(visits, measurements, censored)
    penalties, errors, validation = tune(visit_pairs, X)
    histories = history_fields(visits, measurements)
    annual = {}
    folds = []
    ties = []
    # Fit once per year and reporting delay, then reuse the scores across policies.
    for lag, year in product([7, 14], Y):
        scored, checks = score(visit_pairs, X, penalties, errors, year, lag)
        scored = scored.merge(histories, on=["station", "target_date"], validate="one_to_one")
        scored["target_week"] = scored.target_date.dt.to_period("W-SUN").astype(str)
        scored["lead_days"] = (scored.target_date - scored.release).dt.days
        assert np.array_equal(scored.prior_high, (scored.prior_nh | scored.prior_ss))
        assert (scored.release < scored.target_date).all()
        for idx, flag in enumerate(watchlists(scored, visits, measurements)):
            if idx == 0:
                scored["fixed"] = flag
            ties.append(
                dict(
                    year=year,
                    lag=lag,
                    tie_choice=idx,
                    primary=idx == 0,
                    **totals(scored.assign(choice=flag), "choice"),
                )
            )
        assert scored.fixed.sum() == 60
        annual[lag, year] = scored
        folds.append(checks)
    save(ties, "watchlist_ties")
    write(
        dict(
            sources=EXPECTED,
            versions=dict(
                python=platform.python_version(),
                pandas=pd.__version__,
                numpy=np.__version__,
                scipy=scipy.__version__,
                sklearn=sklearn.__version__,
            ),
            selected=penalties,
            folds=folds,
            validation=validation,
            stations=int(visits.station.nunique()),
            visits=len(visits),
            feature_count_before_station=X.shape[1],
            censored_by_variable=dict(
                zip(["NH3_N", "SS", "DO", "BOD", "COD", "pH"], censored.sum(axis=0))
            ),
            exact_thresholds=(measurements[:, :2] == LIMIT).sum(axis=0).tolist(),
        ),
        "refit",
    )
    summary = []
    matched = []
    flags = []
    # Each year starts with its own review capacity, even in the pooled summary.
    for scenario, params in scenarios():
        options = settings(params)
        lag = options.pop("lag")
        decisions = pd.concat(
            [rematch(alloc(annual[lag, y], **options)) for y in Y], ignore_index=True
        )
        meta = dict(scenario=scenario, lag=lag, **options)
        if scenario == "main":
            main = decisions
            save(main, "decisions")
        flags.append(
            decisions[
                ["station", "target_date", "release", "equal"]
                + R
                + [schedule + "__" + ranking for schedule in R for ranking in R]
            ].assign(scenario=scenario)
        )
        for period, subset in periods(decisions):
            for policy in P if scenario == "main" else P[1:]:
                summary.append(
                    dict(**meta, period=period, policy=policy, **totals(subset, policy))
                )
            for schedule, ranking in product(R, R):
                matched.append(
                    dict(
                        **meta,
                        period=period,
                        schedule=schedule,
                        ranking=ranking,
                        **totals(subset, schedule + "__" + ranking),
                    )
                )
    save(summary, "policy_sensitivity")
    save(matched, "matched")
    save(pd.concat(flags, ignore_index=True), "scenario_flags")
    save([row for row in summary if row["scenario"] == "main"], "policy_summary")
    return main, annual


def breakdowns(a):
    """Describe coverage, timing, accuracy and opportunities to change a choice.

    Here the later outcomes are known. They let us evaluate the earlier
    decisions and identify groups where a different selection could have
    changed the number of high samples included.
    """
    groups = []
    ind = []
    strata = []
    cover = []
    risk = []
    scheds = []
    for period, period_rows in periods(a):
        for basin, b in [("ALL", period_rows), *period_rows.groupby("basin")]:
            for policy in P:
                meta = dict(period=period, basin=basin, policy=policy)
                groups.append(dict(**meta, **totals(b, policy)))
                for mask, tag in [
                    (b.prior_high == 0, "within1"),
                    (b.clear3 == 1, "within3"),
                    (b.clear6 == 1, "within6"),
                    ((b.prior_high == 0) & (b.clear6 == 0), "recent"),
                    (b.first_record == 1, "no_recorded_high"),
                    ((b.clear6 == 1) & (b.first_record == 0), "older_only"),
                    (b.prior_high == 1, "prior_high"),
                ]:
                    subset = b[mask]
                    strata.append(dict(**meta, group=tag, **totals(subset, policy)))
                for status, e in [
                    ("all", b),
                    ("prior_within", b[b.prior_high == 0]),
                    ("prior_high", b[b.prior_high == 1]),
                    ("within6", b[b.clear6 == 1]),
                ]:
                    for case, flag in [
                        ("ammonia_only", (e.nh_high == 1) & (e.ss_high == 0)),
                        ("solids_only", (e.nh_high == 0) & (e.ss_high == 1)),
                        ("both", (e.nh_high * e.ss_high) == 1),
                        ("ammonia_inclusive", e.nh_high == 1),
                        ("solids_inclusive", e.ss_high == 1),
                    ]:
                        n = count(flag)
                        hit = count(flag * e[policy])
                        ind.append(
                            dict(
                                **meta,
                                previous=status,
                                case=case,
                                eligible=len(e),
                                reviewed=count(e[policy]),
                                high=n,
                                flagged=hit,
                                missed=n - hit,
                                recall=ratio(hit, n),
                            )
                        )
        for policy in P:
            planned = period_rows[period_rows[policy] == 1]
            issue = (
                planned.release
                if policy != "fixed"
                else pd.to_datetime((planned.year - 1).astype(str) + "-12-31")
            )
            day = issue.value_counts()
            week = issue.dt.to_period("W-SUN").value_counts()
            cover.append(
                dict(
                    period=period,
                    policy=policy,
                    review_days=len(day),
                    peak_day=int(day.max()),
                    peak_week=int(week.max()),
                    peak_date=day.index[0],
                    peak_week_share=week.max() / len(planned),
                    stations=planned.station.nunique(),
                    basins=planned.basin.nunique(),
                    min_basin_count=int(
                        planned.groupby("basin")
                        .size()
                        .reindex(sorted(period_rows.basin.unique()), fill_value=0)
                        .min()
                    ),
                    files_at_open=count(issue.dt.year < planned.year),
                    review_lead_median=(planned.target_date - issue).dt.days.median(),
                )
            )
        # These measures evaluate scores on every eligible record, including those
        # the policy left off its shortlist. Lower Brier scores indicate smaller errors.
        for model, col in zip(R, ["history_score", "logit", "ridge"]):
            for status, group in [
                ("all", period_rows),
                ("prior_within", period_rows[period_rows.prior_high == 0]),
                ("prior_high", period_rows[period_rows.prior_high == 1]),
                ("within6", period_rows[period_rows.clear6 == 1]),
            ]:
                y = group.high
                pred = group[col]
                risk.append(
                    dict(
                        period=period,
                        previous=status,
                        model=model,
                        n=len(group),
                        events=count(y),
                        prevalence=y.mean(),
                        mean_score=pred.mean(),
                        brier=((y - pred) ** 2).mean(),
                        auroc=roc_auc_score(y, pred),
                        average_precision=average_precision_score(y, pred),
                    )
                )
        for schedule in R:
            for (release_day, b, prior_status), group in period_rows.groupby(
                ["release", "basin", "prior_high"]
            ):
                places = count(group[schedule])
                events = count(group.high)
                # A ranking can change the count only when some records are selected
                # and the group contains both high and within-limit outcomes.
                partial = 0 < places < len(group)
                scheds.append(
                    dict(
                        period=period,
                        schedule=schedule,
                        release=release_day,
                        basin=b,
                        prior_high=prior_status,
                        slots=len(group),
                        assigned=places,
                        events=events,
                        discretionary=int(partial),
                        mixed=int(0 < events < len(group)),
                        lower=max(0, places - len(group) + events),
                        upper=min(places, events),
                        **{
                            ranking: count(group[schedule + "__" + ranking] * group.high)
                            for ranking in R
                        },
                    )
                )
    save(groups, "by_basin")
    save(ind, "by_indicator")
    save(strata, "by_history")
    save(cover, "workload")
    save(risk, "score_diagnostics")
    save(scheds, "matched_groups")
    save(
        [
            dict(
                station=station,
                year=int(y),
                basin=b.basin.iloc[0],
                policy=policy,
                **totals(b, policy),
            )
            for (station, y), b in a.groupby(["station", "year"])
            for policy in P
        ],
        "by_station",
    )
