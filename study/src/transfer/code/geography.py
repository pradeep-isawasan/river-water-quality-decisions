"""Apply models fitted on the primary network to stations on two other rivers.

Johor and Selangor supply the training examples, model settings and forecast errors. The 12
stations on Sungai Kulim and Sungai Kelantan supply their own earlier observations for
prediction and planning. The next measurements are used to evaluate each choice once made.

Follow get_scores for the separation between networks, replay_all for the shortlists and
diagnostics for the measures reported in the output tables.
"""

from policy import (
    np,
    pd,
    Path,
    sys,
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
    ROOT,
    T,
    C,
    save,
    write,
    count,
    ratio,
    R,
    Y,
    history_fields,
    alloc,
    rematch,
    totals,
    periods,
    roc_auc_score,
    average_precision_score,
    sklearn,
)
from models import VARS, StandardScaler, logistic, ridge, prepare
from collections import Counter
import openpyxl
from itertools import product
from datetime import datetime, time, date

BOOK_HASH = "cc034bf6cce3da2fdaac69858e9ef9027eeb5f3946943692c8b73ee1903600e6"
NAMES = ["equal", "priority", "history", "concentration"]
FAMILIES = dict(history="history_score", priority="logit", concentration="ridge")


def comparison_areas(a):
    """Yield the combined results, then one subset per river."""
    yield "Both", a
    for river, x in a.groupby("river"):
        yield river, x


def read_target(paper, src):
    """Check the workbook against primary records and return the additional visits.

    Return the rows sorted by station and date, their numeric measurements, and a
    Boolean flag for each reading reported below a detection limit.
    """
    book = paper / "Dataset" / "Lampiran A - UITM.xlsx"
    assert sha(book) == BOOK_HASH
    wb = openpyxl.load_workbook(book, read_only=True, data_only=True)
    assert wb.sheetnames == [str(y) for y in range(2021, 2026)]
    rows = []
    check = {}
    for sheet in wb:
        items = sheet.values
        names = next(items)
        assert len(names) == 27 and names[5] == "ID STN BARU"
        for n, row in enumerate(items, 2):
            state, basin, sid, river, dt = [row[k] for k in [0, 1, 5, 8, 9]]
            assert dt.year == int(sheet.title)
            if state in ["JOHOR", "SELANGOR"]:
                check[(sheet.title, str(n))] = [
                    v.isoformat() if isinstance(v, (date, time)) else str(v) for v in row
                ]
                continue
            assert (state, basin, river) in [
                ("KEDAH", "PERAI", "KULIM"),
                ("KELANTAN", "KELANTAN", "KELANTAN"),
            ]
            rows.append(
                dict(
                    station=sid,
                    state=state,
                    river=river,
                    basin=basin,
                    date=pd.Timestamp(dt).normalize(),
                    **dict(zip(VARS, [str(row[i]) for i in [17, 15, 12, 13, 14, 16]])),
                )
            )
    wb.close()
    assert len(check) == 1500
    for _, r in src.iterrows():
        assert r.iloc[:27].to_list() == check.pop((r.source_sheet, r.source_row))
    assert not check
    d = pd.DataFrame(rows).sort_values(["station", "date"]).reset_index(drop=True)
    # A station appearing in both networks would undermine the geographical test.
    assert not set(d.station) & set(src.station)
    assert (
        len(d) == 360
        and d.station.nunique() == 12
        and (d.groupby(["station", d.date.dt.year]).size() == 6).all()
    )
    assert (
        not d.duplicated(["station", "date"]).any()
        and (d.groupby("station").river.nunique() == 1).all()
    )
    # For a reading reported as less than a limit, use half that limit. Check that the
    # reported bound cannot conceal an exceedance of either study threshold.
    raw = np.stack([d[c].str.lstrip("<").astype(float) for c in VARS], axis=1)
    cens = np.stack([d[c].str.startswith("<") for c in VARS], axis=1)
    assert np.isfinite(raw).all() and not ((raw[:, :2] > LIMIT) & cens[:, :2]).any()
    return d, np.where(cens, raw / 2, raw), cens


def get_scores(paper):
    """Return scores and planning values indexed by reporting delay and evaluation year."""
    s, sv, sc = load(paper)
    d, v, c = read_target(paper, s)
    # Each pair links measurements available from past visits to a later observation. The two
    # networks keep separate rows and feature matrices.
    m, X = pairs(s, sv, sc)
    u, Z = pairs(d, v, c)
    assert len(m) == 1450 and len(u) == 348 and X.shape[1] == Z.shape[1] == 35
    opt, err, valid = tune(m, X)
    assert opt == dict(C=0.1, nh=10, ss=100)
    ct, cv, va, vb = prepare(m, X, 2023, 7)
    # The alternative model uses only the 35 measurement and history features. Estimate its
    # paired 2023 errors separately so those errors match the model being tested.
    r0 = np.stack(
        [
            np.log1p(cv[k].to_numpy()) - ridge(ct, va[:, :35], vb[:, :35], opt[k], k)
            for k in ["nh", "ss"]
        ],
        axis=1,
    )
    assert len(r0) == len(err) == 300
    hist = history_fields(d, v)
    annual = {}
    checks = []
    original = []
    truth = paper / "Analysis" / "primary" / "tables" / "decisions.csv"
    for lag, year in product([7, 14], Y):
        cutoff = pd.Timestamp(year - 1, 12, 31)
        delay = pd.Timedelta(days=lag)
        tr, old, A, B = prepare(m, X, year, lag)
        q = u[u.year == year].copy()
        q["release"] = (q.previous_date + delay).clip(lower=cutoff)
        assert len(q) == 72 and (q.release < q.target_date).all()
        assert not set(tr.station) & set(q.station) and (tr.target_date + delay <= cutoff).all()
        assert (cv.target_date + delay <= cutoff).all()
        # No refitting on either transfer river. The penalty pushes unidentified deviations to zero.
        test = StandardScaler().fit(X[tr.index]).transform(Z[q.index])
        test = np.c_[test, np.zeros((len(q), A.shape[1] - test.shape[1]))]
        assert A.shape[1] == 85 and not test[:, 35:].any()
        if lag == 7:
            old_ref, _ = score(m, X, opt, err, year, lag)
            original.append(old_ref)
        # For each visit, add each historical error pair to its two forecasts. The fraction of
        # pairs exceeding either limit gives the estimated risk.
        for tag, dim, resid in [("", 85, err), ("_noid", 35, r0)]:
            q["logit" + tag] = logistic(tr, A[:, :dim], test[:, :dim], opt["C"])
            fit = np.stack(
                [ridge(tr, A[:, :dim], test[:, :dim], opt[k], k) for k in ["nh", "ss"]], axis=1
            )
            q["ridge" + tag] = (
                ((fit[:, None, :] + resid[None, :, :]) > np.log1p(LIMIT))
                .any(axis=2)
                .mean(axis=1)
            )
        # For future reservations, use only local results released by the start of this year.
        # Four extra observations at the local network rate moderate extreme station averages.
        prior = u[u.target_date + delay <= cutoff]
        assert prior.station.nunique() == 12
        for k in ["high", "new"]:
            st = prior.groupby("station")[k].agg(["sum", "size"])
            q["base_" + k] = q.station.map((st["sum"] + 4 * prior[k].mean()) / (st["size"] + 4))
            q["raw_" + k] = q.station.map(st["sum"] / st["size"])
        q = q.merge(hist, on=["station", "target_date"], validate="one_to_one")
        q["river"] = q.station.map(d.groupby("station").river.first())
        q["lead_days"] = (q.target_date - q.release).dt.days
        q["target_week"] = q.target_date.dt.to_period("W-SUN").astype(str)
        assert not q.isna().any().any() and q.lead_days.min() > 0
        annual[lag, year] = q
        checks.append(
            dict(
                year=year,
                lag=lag,
                source_fit_pairs=len(tr),
                last_fit_result=(tr.target_date + delay).max().date(),
                target_pairs_in_fit=0,
                local_pairs_for_planning=len(prior),
                last_planning_result=(prior.target_date + delay).max().date(),
                lead_min=q.lead_days.min(),
                lead_max=q.lead_days.max(),
                target_visits=len(q),
            )
        )
    source_diff = None
    if truth.exists():
        ix = ["station", "target_date"]
        columns = ["ridge", "logit"]
        old = (
            pd.read_csv(truth, parse_dates=["target_date"]).set_index(ix).sort_index()[columns]
        )
        new = pd.concat(original).set_index(ix).sort_index()[columns]
        assert old.index.equals(new.index)
        source_diff = (old - new).abs().max().max()
        assert source_diff < 1e-10
    write(
        dict(
            workbook_sha256=BOOK_HASH,
            source_csv_hashes=EXPECTED,
            source_rows_verified=1500,
            source_score_max_error=source_diff,
            transfer_rows=360,
            transfer_stations=12,
            selected_on_source=opt,
            source_validation=valid,
            folds=checks,
            variables=VARS,
            censored_counts=c.sum(0).tolist(),
            exact_N_SS=(v[:, :2] == LIMIT).sum(0).tolist(),
            versions=dict(
                python=platform.python_version(),
                pandas=pd.__version__,
                numpy=np.__version__,
                sklearn=sklearn.__version__,
                openpyxl=openpyxl.__version__,
            ),
        ),
        "source_and_time",
    )
    return annual


def settings():
    """Yield one configuration per sensitivity analysis, starting with the main comparison."""
    yield "main", {}
    for k in [7, 11, 15, 18]:
        yield "budget" + str(k), dict(budget=k)
    yield "split6_8", dict(split=True)
    for k in [0, 1]:
        yield "floor" + str(k), dict(floor=k)
    for k in [1, 2, 5]:
        yield "weight" + str(k), dict(weight=k)
    for k in [3, 12]:
        yield "half" + str(k), dict(half=k)
    yield "no_station_features", dict(noid=True)
    yield "delay14", dict(lag=14)
    yield "unpooled", dict(placeholder="raw")
    yield "retie", dict(seed=SEED + 1)


def at_year(annual, y, options):
    """Apply one set of assumptions and attach the matched decisions for a single year."""
    opts = dict(budget=14, weight=3, floor=2, half=6, lag=7, noid=False, split=False) | options
    q = annual[opts.pop("lag"), y].copy()
    if opts.pop("noid"):
        for a in ["ridge", "logit"]:
            q[a] = q[a + "_noid"]
    # This sensitivity check gives each river its own share of the 14 reviews. The main
    # comparison allows both rivers to compete for the same places.
    if opts.pop("split"):
        opts.pop("budget")
        z = pd.concat(
            [
                alloc(q[q.river == r].copy(), budget=k, **opts)
                for r, k in [("KULIM", 6), ("KELANTAN", 8)]
            ]
        ).sort_index()
        return rematch(z)
    return rematch(alloc(q, **opts))


def replay_all(annual):
    """Write decision tables for each scenario and return the main visit-level results."""
    sens = []
    matched = []
    records = []
    for scenario, kwargs in settings():
        a = pd.concat([at_year(annual, y, kwargs) for y in Y], ignore_index=True)
        assert (
            len(a) == 144
            and a.high.sum() == 48
            and a.new.sum() == 23
            and a.prior_high.sum() == 46
        )
        if scenario == "main":
            main = a
        for per, g in periods(a):
            for river, l in comparison_areas(g):
                for model in NAMES:
                    sens.append(
                        dict(
                            scenario=scenario,
                            period=per,
                            river=river,
                            rule=model,
                            **totals(l, model),
                        )
                    )
                # The first name determines how many places each group gets. The second orders
                # the visits competing for those places.
                for sch, rank in product(R, R):
                    matched.append(
                        dict(
                            scenario=scenario,
                            period=per,
                            river=river,
                            schedule=sch,
                            ranking=rank,
                            **totals(l, sch + "__" + rank),
                        )
                    )
        records.append(
            a[
                ["station", "target_date", "release"]
                + NAMES
                + [s + "__" + r for s in R for r in R]
            ].assign(scenario=scenario)
        )
    save(main, "decisions")
    save(sens, "sensitivities")
    save([r for r in sens if r["scenario"] == "main"], "primary")
    save(matched, "matched")
    save(pd.concat(records, ignore_index=True), "scenario_flags")
    return main


def diagnostics(a):
    """Summarise prior conditions, predictive accuracy, selections and station coverage."""
    strata = []
    slots = []
    metrics = []
    coverage = []
    for period, x in periods(a):
        for river, g in comparison_areas(x):
            fields = dict(period=period, river=river)
            z = g[g.prior_high == 0]
            for h, name in [
                (g, "all"),
                (z, "within1"),
                (z[z.clear3 == 1], "within3"),
                (z[z.clear6 == 1], "within6"),
                (z[z.clear6 == 0], "recent"),
                (g[g.prior_high == 1], "previous_high"),
            ]:
                strata.append(
                    dict(
                        **fields,
                        group=name,
                        visits=len(h),
                        stations=h.station.nunique(),
                        events=count(h.high),
                        rate=ratio(count(h.high), len(h)),
                        nh_only=count(h.nh_high * (1 - h.ss_high)),
                        ss_only=count(h.ss_high * (1 - h.nh_high)),
                        both=count(h.nh_high * h.ss_high),
                        first_observed=count(h.high * h.first_record),
                        **{p + "_reviews": count(h[p]) for p in NAMES},
                        **{p + "_hits": count(h[p] * h.high) for p in NAMES},
                    )
                )
                for name2, col in list(FAMILIES.items()) + [
                    ("concentration_noid", "ridge_noid"),
                    ("priority_noid", "logit_noid"),
                ]:
                    y = h.high
                    v = h[col]
                    ok = y.nunique() == 2
                    metrics.append(
                        dict(
                            **fields,
                            group=name,
                            model=name2,
                            n=len(y),
                            events=count(y),
                            prevalence=y.mean(),
                            mean_score=v.mean(),
                            brier=((v - y) ** 2).mean(),
                            auroc=roc_auc_score(y, v) if ok else np.nan,
                            average_precision=average_precision_score(y, v) if ok else np.nan,
                        )
                    )
            for s in R:
                k = z[s + "_n"]
                size = z.cohort_size
                ev = z.cohort_events
                # Only a partially reviewed group allows the ranking to change which visits
                # are selected. The count of flagged transitions can change only if the group
                # also has mixed outcomes.
                partial = (k > 0) & (k < size)
                mixed = (ev > 0) & (ev < size)
                for tag, flag in [
                    ("total", size > 0),
                    ("mixed", mixed),
                    ("none", k == 0),
                    ("full", size == k),
                    ("partial", partial),
                    ("partial_mixed", partial & mixed),
                ]:
                    b = z[flag]
                    slots.append(
                        dict(
                            **fields,
                            schedule=s,
                            group=tag,
                            groups=b.groupby(["release", "basin"]).ngroups,
                            visits=len(b),
                            events=count(b.high),
                            reviews=count(b[s]),
                            **{m: count(b[s + "__" + m] * b.high) for m in R},
                            history_to_concentration_swaps=count(
                                b[s + "__history"] > b[s + "__concentration"]
                            ),
                            history_to_logistic_swaps=count(
                                b[s + "__history"] > b[s + "__priority"]
                            ),
                            logistic_to_concentration_swaps=count(
                                b[s + "__priority"] > b[s + "__concentration"]
                            ),
                        )
                    )
            for p in NAMES:
                b = g[g[p] == 1]
                coverage.append(
                    dict(
                        **fields,
                        rule=p,
                        reviews=len(b),
                        stations=b.station.nunique(),
                        dates=b.release.nunique(),
                        peak_day=b.release.value_counts().max(),
                        median_lead=b.lead_days.median(),
                        ss_transitions=count(b.ss_high * b.new),
                        nh_transitions=count(b.nh_high * b.new),
                    )
                )
    save(strata, "history_and_indicators")
    save(slots, "ranking_opportunities")
    save(coverage, "coverage")
    save(metrics, "scores")
