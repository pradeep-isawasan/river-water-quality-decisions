"""Reproduce the study calculations and check them with a second implementation.

The study driver supplies a temporary working directory containing the input records and
earlier results. First rerun the analysis and compare file fingerprints. Then rebuild the
predictors, fit the models and select visits independently. The eight checks cover two
networks, two years and two assumed reporting delays. The JSON summary records differences
and counts.
"""

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = {"primary": "primary", "transfer": "transfer"}
VARS = ["nh3_n_mg_l", "ss_mg_l", "do_mg_l", "bod_mg_l", "cod_mg_l", "ph"]
INDEX = ["station", "target_date"]
BUDGET = {"primary": 60, "transfer": 14}
SCORES = {"equal": "logit", "priority": "logit", "concentration": "ridge", "history": "rate6"}
SEED = 20261212


def digest(path):
    """Return the SHA-256 fingerprint of the file contents."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reproduce(paper, work):
    """Run the archived computations, without figure generation, in clean directories."""
    source = paper / "Analysis"
    original = {area: source / name for area, name in ARCHIVES.items()}
    expected = {}
    for area, folder in original.items():
        hashes = json.loads((folder / "manifest.json").read_text())["sha256"]
        expected[area] = hashes
        for rel, value in hashes.items():
            if not rel.startswith(("code/", "recurrence/")) or not rel.endswith(".py"):
                continue
            target = work / area / rel
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(folder / rel, target)
            assert digest(target) == value, f"Archived source changed: {rel}"

    local = work / "primary"
    for program in ("recurrence/recurrence.py", "code/inference.py", "code/validation.py"):
        subprocess.run(
            [sys.executable, "-B", str(local / program), str(paper)],
            check=True,
            cwd=local,
            stdout=subprocess.DEVNULL,
        )

    # Run the same non-plotting stages as the archived geographical main() function.
    # Retain the unrounded scores for the 14-day replay, which has no separate score CSV.
    sys.path.insert(0, str(work / "transfer" / "code"))
    import analysis as geo
    import geography

    assert Path(geo.__file__).resolve().is_relative_to(work)
    assert Path(geography.__file__).resolve().is_relative_to(work)
    with redirect_stdout(io.StringIO()):
        annual = geo.get_scores(paper)
        visits = geo.replay_all(annual)
        geo.diagnostics(visits)
        geo.validate(annual, visits)
        geo.resample(visits)
        geo.concentration_checks(visits)
        geo.compare_networks(paper, visits)
    src = geo.load(paper)[0]
    ext = geography.read_target(paper, src)[0]

    checks = {}
    for area, folder in original.items():
        output = {}
        for rel, value in expected[area].items():
            if not rel.endswith((".csv", ".json")):
                continue
            assert digest(folder / rel) == value, f"Archived reference changed: {area}/{rel}"
            assert digest(work / area / rel) == value, f"Regenerated file differs: {area}/{rel}"
            output[rel] = value
        assert {"tables/decisions.csv", "tables/scenario_flags.csv"} <= output.keys()
        checks[area] = {
            "matched_csvs": sum(key.endswith(".csv") for key in output),
            "matched_checks": sum(key.endswith(".json") for key in output),
            "sha256": output,
        }
    return checks, {"primary": src, "transfer": ext}, annual


def reconstruct(raw):
    """Build features and outcomes separately from the archived pairing and scoring code."""
    raw = raw.sort_values(["station", "date"]).reset_index(drop=True)
    n = raw.station.nunique()
    assert len(raw) == 30 * n and not raw.duplicated(["station", "date"]).any()
    assert raw.groupby(["station", raw.date.dt.year]).size().eq(6).all()
    report = raw[VARS].astype(str)
    cens = report.apply(lambda x: x.str.startswith("<")).to_numpy()
    numbers = report.apply(lambda x: x.str.lstrip("<").astype(float)).to_numpy()
    limits = np.array([0.9, 150.0])
    assert np.isfinite(numbers).all() and not ((numbers[:, :2] > limits) & cens[:, :2]).any()
    # Substitute half the stated limit for a reading reported below that limit. Check that
    # this leaves the exceedance labels unchanged.
    values = np.where(cens, numbers / 2, numbers)
    flags = (numbers[:, :2] > limits) & ~cens[:, :2]
    assert np.array_equal(flags, values[:, :2] > limits)
    exact = (numbers[:, :2] == limits) & ~cens[:, :2]
    details = {
        "stations": n,
        "visits": len(raw),
        "exact_nh3_n": int(exact[:, 0].sum()),
        "exact_ss": int(exact[:, 1].sum()),
        "censored_by_variable": dict(zip(VARS, cens.sum(0))),
        "min_gap_days": int(raw.groupby("station").date.diff().dt.days.min()),
    }
    assert details["min_gap_days"] > 14
    rows, features = [], []
    for station, frame in raw.groupby("station"):
        idx = frame.index.to_numpy()
        days = frame.date.to_list()
        for t in range(1, len(idx)):
            p, j = idx[t - 1], idx[t]
            # The history ends immediately before the target visit j. Features use this
            # history. The measurement at j is used to label the outcome.
            h = idx[:t]
            high = flags[h].any(1)
            event = flags[j].any()
            angle = 2 * np.pi * (days[t - 1].dayofyear - 1) / 365.25
            gap = (days[t - 1] - days[t - 2]).days if t > 1 else 0
            features.append(
                np.concatenate(
                    [
                        np.log1p(values[p]),
                        np.log1p(values[h].mean(0)),
                        np.log1p(values[h[-3:]].mean(0)),
                        cens[p],
                        [np.sin(angle), np.cos(angle), gap, np.log1p(t)],
                        flags[p],
                        flags[h].mean(0),
                        [high[-1], high.mean(), high[-3:].mean()],
                    ]
                )
            )
            weights = np.exp2(np.arange(1 - t, 1) / 6)
            rows.append(
                dict(
                    station=station,
                    state=raw.at[j, "state"],
                    basin=raw.at[j, "basin"],
                    target_date=days[t],
                    year=days[t].year,
                    previous_date=days[t - 1],
                    ordinal=t % 6 + 1,
                    prior_high=int(high[-1]),
                    high=int(event),
                    new=int(event and not high[-1]),
                    other=int(event and high[-1]),
                    nh_high=int(flags[j, 0]),
                    ss_high=int(flags[j, 1]),
                    nh=values[j, 0],
                    ss=values[j, 1],
                    clear3=int(not high[-3:].any()),
                    clear6=int(not high[-6:].any()),
                    first_record=int(not high.any()),
                    rate6=np.average(high, weights=weights),
                )
            )
    pairs, matrix = pd.DataFrame(rows), np.stack(features)
    assert matrix.shape == (29 * n, 35) and np.isfinite(matrix).all()
    return pairs, matrix, details


def design(source, train, test_data, test, ids):
    """Fit the scaler on released primary pairs only. New station effects are zero."""
    m, features, _ = source
    scale = StandardScaler().fit(features[train.index])
    a = scale.transform(features[train.index])
    b = scale.transform(test_data[1][test.index])
    if ids:
        levels = np.sort(m.station.unique())
        a = np.column_stack([a, 5.0 * (train.station.to_numpy()[:, None] == levels)])
        b = np.column_stack([b, 5.0 * (test.station.to_numpy()[:, None] == levels)])
        if test_data is not source:
            assert not b[:, 35:].any()
    return a, b


def predict_logs(train, a, b):
    """Fit separate ridge regressions and predict log of one plus each concentration."""
    return np.column_stack(
        [
            Ridge(alpha=alpha).fit(a, np.log1p(train[col])).predict(b)
            for col, alpha in (("nh", 10), ("ss", 100))
        ]
    )


def validation_errors(source):
    """Return paired errors for the 2023 observations with and without station indicators."""
    m = source[0]
    train = m[m.target_date + pd.Timedelta(days=7) <= pd.Timestamp("2022-12-31")]
    tune = m[m.year == 2023]
    assert len(train) == 550 and len(tune) == 300
    assert tune.target_date.max() + pd.Timedelta(days=14) <= pd.Timestamp("2023-12-31")
    result = {}
    for ids in (True, False):
        a, b = design(source, train, source, tune, ids)
        result[ids] = np.log1p(tune[["nh", "ss"]].to_numpy()) - predict_logs(train, a, b)
    return result


def refit(source, train, test_data, test, residuals, ids):
    """Refit on primary data and return the logistic and concentration risk estimates."""
    a, b = design(source, train, test_data, test, ids)
    fit = LogisticRegression(C=0.1, max_iter=5000, tol=1e-8, random_state=SEED).fit(
        a, train.high
    )
    assert fit.n_iter_[0] < fit.max_iter
    yhat = predict_logs(train, a, b)
    # Keep the two errors from one visit together. For each forecast, count the fraction of
    # adjusted pairs that cross at least one limit.
    paired = yhat[:, None, :] + residuals[ids][None, :, :]
    probs = (paired > np.log1p([0.9, 150])).any(2).mean(1)
    return fit.predict_proba(b)[:, 1], probs


def choose(q, budget, rule):
    """Allocate from a fresh list on every date, committing only current releases."""
    ties = [
        hashlib.sha256(f"{SEED}|{r.year}|{r.station}|{r.ordinal}".encode()).hexdigest()
        for r in q.itertuples()
    ]
    extra = 0 if rule == "equal" else 2
    scores = q[SCORES[rule]].to_numpy() * (1 + extra * (1 - q.prior_high.to_numpy()))
    planned = (q.base_high + extra * q.base_new).to_numpy()
    basins = q.basin.to_numpy()
    left = {basin: 2 for basin in set(basins)}
    pending, accepted = set(range(len(q))), set()
    for _, group in q.groupby("release", sort=True):
        today = set(group.index)
        ordered = sorted(
            pending, key=lambda j: (-(scores[j] if j in today else planned[j]), ties[j])
        )
        picks = set()
        for name, floor in left.items():
            picks.update([j for j in ordered if basins[j] == name][:floor])
        free = budget - len(accepted) - len(picks)
        assert free >= 0
        picks.update([j for j in ordered if j not in picks][:free])
        for j in today & picks:
            accepted.add(j)
            left[basins[j]] = max(0, left[basins[j]] - 1)
        pending -= today
    assert len(accepted) == budget and not any(left.values())
    return q.index.isin(accepted).astype(int)


def compare_values(actual, expected, fields):
    """Compare one-to-one visit records. Return aggregate numerical discrepancies only."""
    x, y = (z.set_index(INDEX).sort_index() for z in (actual, expected))
    assert x.index.is_unique and x.index.equals(y.index)
    max_errors = {}
    for col in fields:
        if pd.api.types.is_float_dtype(x[col]):
            difference = float(np.abs(x[col] - y[col]).max())
            assert x[col].notna().all() and y[col].notna().all() and difference < 1e-10, (
                col,
                difference,
            )
            max_errors[col] = difference
        else:
            assert np.array_equal(x[col], y[col]), col
    return max_errors


def summarise(q, rules, cutoff):
    """Count releases, days until sampling, outcomes and flagged transitions for one group."""
    lead = (q.target_date - q.release).dt.days
    return {
        "stations": q.station.nunique(),
        "visits": len(q),
        "release_dates": q.release.nunique(),
        "at_opening": int((q.release == cutoff).sum()),
        "lead_min": int(lead.min()),
        "lead_max": int(lead.max()),
        "high": int(q.high.sum()),
        "transitions": int(q.new.sum()),
        "after_within": int((q.prior_high == 0).sum()),
        "reviews": {k: int(q[k].sum()) for k in rules},
        "transitions_flagged": {k: int(q[k] @ q.new) for k in rules},
    }


def watchlist(raw, cutoff, delay, q, saved):
    """The fixed list uses all released readings, including each station's first sample."""
    past = raw[raw.date + delay <= cutoff]
    selected = set()
    for col, limit in (("nh3_n_mg_l", 0.9), ("ss_mg_l", 150.0)):
        above = past[col].str.lstrip("<").astype(float).gt(limit)
        rates = above.groupby(past.station).mean()
        order = sorted(
            rates.index, key=lambda k: (-rates[k], hashlib.sha256(k.encode()).hexdigest())
        )
        selected.update(order[:5])
    flag = q.station.isin(selected)
    assert len(selected) == 10 and flag.sum() == 60
    assert int(q.loc[flag, "new"].sum()) == saved.transitions
    assert int(q.loc[flag, "high"].sum()) == saved.all_high
    return flag.astype(int)


def verify_folds(paper, work, networks, annual, raw):
    """Rebuild scores and choices for every network, evaluation year and reporting delay."""
    source = networks["primary"]
    residuals = validation_errors(source)
    old = work / "primary" / "tables" / "fold_scores.csv"
    scores = pd.read_csv(
        old, parse_dates=["target_date", "release"], float_precision="round_trip"
    )
    folds = []
    for area, test_data in networks.items():
        m = test_data[0]
        tables = work / area / "tables"
        main = pd.read_csv(
            tables / "decisions.csv", parse_dates=["previous_date", "target_date", "release"]
        )
        flags = pd.read_csv(
            tables / "scenario_flags.csv", parse_dates=["target_date", "release"]
        )
        base = {}
        for lag in (7, 14):
            delay = pd.Timedelta(days=lag)
            scenario = "main" if lag == 7 else ("lag14" if area == "primary" else "delay14")
            for year in (2024, 2025):
                cutoff = pd.Timestamp(year - 1, 12, 31)
                # Fit on primary stations only. Planning estimates can use measurements from
                # the network being evaluated if they were available at the annual opening.
                train = source[0][source[0].target_date + delay <= cutoff]
                local = m[m.target_date + delay <= cutoff]
                test = m[m.year == year]
                q = test.reset_index(drop=True).copy()
                q["release"] = (q.previous_date + delay).clip(lower=cutoff)
                assert (q.release < q.target_date).all() and train.year.max() < year
                assert len(q) == test_data[2]["stations"] * 6
                if area == "transfer":
                    assert set(train.station).isdisjoint(q.station)
                for label in ("high", "new"):
                    rates = local.groupby("station")[label].agg(["sum", "count"])
                    rate = (rates["sum"] + 4 * local[label].mean()) / (rates["count"] + 4)
                    q["base_" + label] = q.station.map(rate)
                q["logit"], q["ridge"] = refit(source, train, test_data, test, residuals, True)
                fields = ["release", "logit", "ridge", "base_high", "base_new"]
                if area == "primary":
                    ref = scores[(scores.year == year) & (scores.lag == lag)]
                else:
                    ref = annual[lag, year]
                    q["logit_noid"], q["ridge_noid"] = refit(
                        source, train, test_data, test, residuals, False
                    )
                    fields += ["logit_noid", "ridge_noid", "rate6"]
                errors = compare_values(q, ref, fields)
                for name in SCORES:
                    q[name] = choose(q, BUDGET[area], name)
                f = flags[(flags.scenario == scenario) & (flags.target_date.dt.year == year)]
                compare_values(q, f, ["release", *SCORES])
                compared = list(SCORES)
                if area == "primary":
                    watch = pd.read_csv(tables / "watchlist_ties.csv")
                    primary = watch[
                        (watch.year == year) & (watch.lag == lag) & watch["primary"]
                    ]
                    assert len(primary) == 1
                    q["fixed"] = watchlist(raw[area], cutoff, delay, q, primary.iloc[0])
                    compared.append("fixed")
                if lag == 7:
                    base[year] = q
                    main_err = compare_values(
                        q,
                        main[main.year == year],
                        [
                            "state",
                            "basin",
                            "previous_date",
                            "prior_high",
                            "high",
                            "new",
                            "other",
                            "nh_high",
                            "ss_high",
                            "nh",
                            "ss",
                            "clear3",
                            "clear6",
                            "first_record",
                            "rate6",
                            *fields,
                            *compared,
                        ],
                    )
                else:
                    main_err = None
                entry = {
                    "network": area,
                    "lag_days": lag,
                    "year": year,
                    "cutoff": str(cutoff.date()),
                    "fit_pairs": len(train),
                    "latest_fit_release": str((train.target_date.max() + delay).date()),
                    "planning_pairs": len(local),
                    "latest_planning_release": str((local.target_date.max() + delay).date()),
                    "max_absolute_error_unrounded": errors,
                    "max_absolute_error_main_csv": main_err,
                    **summarise(q, SCORES, cutoff),
                    "by_state": {
                        s: summarise(g, SCORES, cutoff) for s, g in q.groupby("state")
                    },
                }
                if area == "primary":
                    entry["fixed_watchlist"] = {
                        "reviews": int(q.fixed.sum()),
                        "transitions_flagged": int(q.fixed @ q.new),
                    }
                # Compare the longer assumed delay with the seven-day baseline for the same
                # visits. Count each newly selected visit as one replacement.
                if lag == 14:
                    main_q = base[year]
                    assert q[INDEX].equals(main_q[INDEX])
                    entry["dates_changed_from_7_days"] = int(
                        (q.release != main_q.release).sum()
                    )
                    entry["review_swaps_from_7_days"] = {
                        k: int((q[k] > main_q[k]).sum()) for k in compared
                    }
                folds.append(entry)
    return folds


def main():
    """Run both checks in temporary storage and save the verification summary."""
    if not __debug__:
        raise SystemExit("Run without -O. Assertions are required.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", type=Path, help="Path to the working directory")
    args = parser.parse_args()
    paper = args.paper.expanduser().resolve()
    assert (paper / "Dataset").is_dir()
    with (
        tempfile.TemporaryDirectory(dir=ROOT, prefix=".source_check_") as name,
        threadpool_limits(1),
    ):
        work = Path(name)
        os.environ["MPLCONFIGDIR"] = str(work)
        checks, raw, annual = reproduce(paper, work)
        networks = {k: reconstruct(frame) for k, frame in raw.items()}
        folds = verify_folds(paper, work, networks, annual, raw)
        fit = json.loads((work / "primary/checks/refit.json").read_text())
        geo = json.loads((work / "transfer/checks/source_and_time.json").read_text())
        result = {
            "passed": True,
            "versions": {**fit["versions"], **geo["versions"]},
            "input_sha256": {**fit["sources"], "workbook": geo["workbook_sha256"]},
            "primary_rows_compared_to_workbook": geo["source_rows_verified"],
            "fields_compared_per_row": 27,
            "selected": fit["selected"],
            "validation": fit["validation"],
            "thresholds_mg_l_strictly_above": {"nh3_n": 0.9, "ss": 150},
            "raw_summary": {k: value[2] for k, value in networks.items()},
            "archive_byte_checks": checks,
            "folds": folds,
            "independent_rules": list(SCORES),
            "absolute_score_tolerance": 1e-10,
            "release_and_review_flags_identical": True,
        }
    out = ROOT / "checks" / "source_verification.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        json.dumps(result, default=lambda x: x.item(), allow_nan=False, indent=2) + "\n"
    )
    print("Verified both archives and all eight network, year and lag combinations.")


if __name__ == "__main__":
    main()
