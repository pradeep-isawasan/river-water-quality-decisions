"""Predict the next sample at each station and allocate a limited number of reviews.

Read pairs() first to see what was known before sampling. prepare() separates
earlier results from the year being evaluated. tune() uses 2023 to choose model
settings. score() then refits for each evaluation year. Finally, solve() decides
which records to review as previous results become available.

A high sample exceeds either screening limit. A transition is a high sample
immediately after a sample where both indicators were within their limits.
"""

import os

for k in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[k] = "1"
import hashlib, json, sys, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss
from threadpoolctl import threadpool_limits

SEED = 20261212
# Keep the two outcome indicators first. Their limits below are in mg/L.
VARS = ["nh3_n_mg_l", "ss_mg_l", "do_mg_l", "bod_mg_l", "cod_mg_l", "ph"]
LIMIT = np.array([0.9, 150])
EXPECTED = {
    "Selangor": "35b7cdbb9a361d922eca95fe7c2af72408b026307ad4932d27b31e3b0108e47e",
    "Johor": "03149ad8848524f092ccb9c25bc0cb9453f3bc07f74ab50f16b9daa0b2588c01",
}


def sha(f):
    """Return the file fingerprint used to verify an exact copy of an input."""
    return hashlib.sha256(f.read_bytes()).hexdigest()


def load(paper):
    """Read the two verified primary extracts in station and date order.

    Return the visit table, six measurements per visit and a matching table of
    flags for values reported below a detection limit. Use half the reported
    limit for those values and keep the flag as a predictor.
    """
    files = {k: paper / "Dataset" / f"JAS_water_quality_{k}_2021-2025.csv" for k in EXPECTED}
    assert {k: sha(f) for k, f in files.items()} == EXPECTED
    visits = pd.concat(
        [pd.read_csv(f, dtype=str, keep_default_na=False) for f in files.values()],
        ignore_index=True,
    )
    visits["date"] = pd.to_datetime(visits.sample_datetime.str[:10])
    visits = (
        visits.rename(columns={"jas_station_id": "station"})
        .sort_values(["station", "date"])
        .reset_index(drop=True)
    )
    assert (
        len(visits) == 1500
        and visits.station.nunique() == 50
        and not visits.duplicated(["station", "date"]).any()
    )
    assert (visits.groupby(["station", visits.date.dt.year]).size() == 6).all()
    raw = np.stack([visits[c].str.lstrip("<").astype(float) for c in VARS], axis=1)
    below_limit = np.stack([visits[c].str.startswith("<") for c in VARS], axis=1)
    assert not ((raw[:, :2] > LIMIT) & below_limit[:, :2]).any()
    return visits, np.where(below_limit, raw / 2, raw), below_limit


def pairs(d, vals, cens):
    """Pair each visit with the next one at the same station.

    The first visit has no predecessor, so 30 visits produce 29 pairs.
    Row i of X contains only information through the earlier visit. Row i of
    the returned table holds the matching dates, station and outcomes. The
    models predict any high sample. The replay separately counts transitions.
    """
    records = []
    X = []
    for station, station_visits in d.groupby("station"):
        assert station_visits.state.nunique() == station_visits.basin.nunique() == 1
        indices = station_visits.index.to_numpy()
        for position, (previous, target) in enumerate(zip(indices, indices[1:])):
            history_rows = indices[: position + 1]
            measurements = vals[history_rows]
            indicator_high = measurements[:, :2] > LIMIT
            previous_date = d.at[previous, "date"]
            # With six rounds per year, the visit after round six starts the next year.
            year = previous_date.year + int((position + 1) % 6 == 0)
            angle = 2 * np.pi * (previous_date.dayofyear - 1) / 365.25
            any_high = indicator_high.any(axis=1)
            gap = (previous_date - d.at[indices[position - 1], "date"]).days if position else 0
            # The 35 inputs describe levels, censoring, season, sampling gaps and
            # earlier exceedances. The date and readings of the target stay out of X.
            features = np.r_[
                np.log1p(measurements[-1]),
                np.log1p(measurements.mean(axis=0)),
                np.log1p(measurements[-3:].mean(axis=0)),
                cens[previous].astype(int),
                np.sin(angle),
                np.cos(angle),
                gap,
                np.log1p(position + 1),
                indicator_high[-1].astype(int),
                indicator_high.mean(axis=0),
                int(any_high[-1]),
                any_high.mean(),
                any_high[-3:].mean(),
            ]
            X.append(features)
            # An exact match to a threshold counts as within limits.
            target_high = vals[target, :2] > LIMIT
            assert year == d.at[target, "date"].year
            records.append(
                dict(
                    station=station,
                    year=year,
                    round=(position + 1) % 6 + 1,
                    state=d.at[previous, "state"],
                    basin=d.at[previous, "basin"],
                    previous_date=previous_date,
                    target_date=d.at[target, "date"],
                    prior_high=int(any_high[-1]),
                    high=int(any(target_high)),
                    new=int(any(target_high) and not any_high[-1]),
                    other=int(any(target_high) and any_high[-1]),
                    nh_high=int(target_high[0]),
                    ss_high=int(target_high[1]),
                    nh_repeat=int(target_high[0] and indicator_high[-1, 0]),
                    ss_repeat=int(target_high[1] and indicator_high[-1, 1]),
                    nh=vals[target, 0],
                    ss=vals[target, 1],
                )
            )
    pairs_table = pd.DataFrame(records)
    X = np.array(X)
    assert len(pairs_table) == 29 * d.station.nunique() and np.isfinite(X).all()
    return pairs_table, X


def prepare(m, X, year, lag):
    """Return training pairs, evaluation pairs and their two predictor matrices.

    The annual fit uses outcomes available by 31 December of the previous year.
    A record enters the review queue when the preceding sample result becomes
    available after the assumed reporting delay, or at year-end if already known.
    """
    cutoff = pd.Timestamp(year - 1, 12, 31)
    training = m[m.target_date + pd.Timedelta(days=lag) <= cutoff].copy()
    evaluation = m[m.year == year].copy()
    evaluation["release"] = (evaluation.previous_date + pd.Timedelta(days=lag)).clip(
        lower=cutoff
    )
    assert (
        len(evaluation) == 300
        and (evaluation.release < evaluation.target_date).all()
        and not set(evaluation.index) & set(training.index)
    )
    assert (
        training.station.nunique() == 50
        and not evaluation.duplicated(["station", "round"]).any()
    )
    # Learn the centring and scaling from training rows only.
    scaler = StandardScaler().fit(X[training.index])
    # Each of the 50 known stations gets one indicator column, scaled by five.
    station_indicators = pd.get_dummies(m.station, dtype=float).to_numpy()
    design_matrix = lambda df: np.c_[
        scaler.transform(X[df.index]), 5 * station_indicators[df.index]
    ]
    return training, evaluation, design_matrix(training), design_matrix(evaluation)


def logistic(tr, A, B, c):
    """Estimate the chance that either limit is exceeded at the next visit.

    A holds training inputs and B holds the visits to score. A smaller value
    of c penalises large coefficients more strongly.
    """
    est = LogisticRegression(C=c, random_state=SEED, tol=1e-8, max_iter=5000).fit(A, tr.high)
    assert est.n_iter_[0] < 5000
    return est.predict_proba(B)[:, 1]


def ridge(tr, A, B, alpha, col):
    """Predict log(1 + concentration) for one indicator using ridge regression.

    A and B are the training and evaluation inputs. Larger alpha values shrink
    the fitted coefficients more strongly.
    """
    return Ridge(alpha=alpha).fit(A, np.log1p(tr[col])).predict(B)


def tune(m, X):
    """Use the 2023 visits to select penalties and collect paired forecast errors.

    Choose the smallest mean squared probability error (Brier score) for
    logistic regression. For each ridge model, minimise mean squared error
    on the log scale. Keep both errors from each validation visit together.
    """
    training, validation, train_inputs, validation_inputs = prepare(m, X, 2023, 7)
    assert (validation.target_date + pd.Timedelta(days=14) <= pd.Timestamp(2023, 12, 31)).all()
    brier = {
        c: brier_score_loss(
            validation.high, logistic(training, train_inputs, validation_inputs, c)
        )
        for c in [0.01, 0.1, 1.0]
    }
    penalties = dict(C=min(brier, key=brier.get))
    diagnostics = {
        "Brier": brier,
        "train": len(training),
        "validation": len(validation),
        "validation_new": int(validation.new.sum()),
    }
    errors = []
    for col in ["nh", "ss"]:
        residuals = {
            a: np.log1p(validation[col].to_numpy())
            - ridge(training, train_inputs, validation_inputs, a, col)
            for a in [1, 10, 100]
        }
        mse = {a: (r**2).mean() for a, r in residuals.items()}
        penalties[col] = min(mse, key=mse.get)
        diagnostics[col + "_log_mse"] = mse
        errors.append(residuals[penalties[col]])
    return penalties, np.stack(errors, axis=1), diagnostics


def score(m, X, opt, err, year, lag):
    """Refit both approaches and estimate the risk of a high sample.

    The logistic model estimates risk directly. The concentration approach
    uses paired 2023 errors to allow for uncertainty in both predicted values.
    Also calculate historical rates for planning reviews of future visits.
    """
    training, evaluation, train_inputs, evaluation_inputs = prepare(m, X, year, lag)
    evaluation["logit"] = logistic(training, train_inputs, evaluation_inputs, opt["C"])
    forecasts = np.stack(
        [ridge(training, train_inputs, evaluation_inputs, opt[k], k) for k in ["nh", "ss"]],
        axis=1,
    )
    # Combine every forecast with all 300 pairs of validation errors on the log
    # scale. For each forecast, count the fraction of pairs crossing either limit.
    evaluation["ridge"] = (
        ((forecasts[:, None, :] + err[None, :, :]) > np.log1p(LIMIT)).any(axis=2).mean(axis=1)
    )

    # This auxiliary rate conditions on the previous high/within status. In
    # replay.alloc(), "history" becomes a selection flag. The recent-history
    # ranking uses "history_score", built separately from past visits.
    counts = training.groupby(["station", "prior_high"]).high.agg(["sum", "size"])
    rates = training.groupby("prior_high").high.mean()

    def condition(s, h):
        """Blend a station rate with four observations at the pooled rate for prior status h."""
        stratum = counts.loc[(s, h), :] if (s, h) in counts.index else {"sum": 0, "size": 0}
        return (stratum["sum"] + 4 * rates[h]) / (stratum["size"] + 4)

    evaluation["history"] = [
        condition(s, h) for s, h in zip(evaluation.station, evaluation.prior_high)
    ]
    # Use pre-year rates for visits whose previous results are still unknown.
    # The main analysis smooths small samples toward the network rate. The
    # sensitivity analysis also tries each station's unadjusted rate.
    for col in ["high", "new", "prior_high"]:
        by_station = training.groupby("station")[col].agg(["sum", "size"])
        evaluation["base_" + col] = evaluation.station.map(
            (by_station["sum"] + 4 * training[col].mean()) / (by_station["size"] + 4)
        )
        evaluation["raw_" + col] = evaluation.station.map(
            by_station["sum"] / by_station["size"]
        )
    evaluation["lag"] = lag
    timing = dict(
        year=year,
        lag=lag,
        train_pairs=len(training),
        last_training_release=(training.target_date.max() + pd.Timedelta(days=lag)).date(),
        min_lead=int((evaluation.target_date - evaluation.release).dt.days.min()),
        max_lead=int((evaluation.target_date - evaluation.release).dt.days.max()),
    )
    return evaluation, timing


def tie(y, s, o, seed):
    """Give a station and visit round a repeatable tie-break key for the year."""
    return hashlib.sha256(f"{seed}|{y}|{s}|{o}".encode()).hexdigest()


def solve(q, budget, minimum, score, placeholder, tiebreak):
    """Select reviews in date order with a fixed capacity and a minimum for each basin.

    The budget counts records. Each pending record has an estimated value until
    its score becomes available. Replan each day, committing only to decisions
    for records released that day. Return one selection flag per input row.
    """
    # All arrays share the row positions of the annual or round-specific roster.
    total = len(q)
    basin_codes, basins = pd.factorize(q.basin, sort=True)
    remaining_minima = np.array([minimum[basin] for basin in basins], dtype=int)
    assert (
        np.all(remaining_minima <= np.bincount(basin_codes))
        and remaining_minima.sum() <= budget <= total
    )
    decisions = np.zeros(total, dtype=np.int8)
    pending = np.ones(total, dtype=bool)
    utility = placeholder.copy()
    reviews_left = budget
    for release_day, released in q.groupby("release", sort=True):
        today = released.index.to_numpy()
        # Only the current records switch from historical estimates to their live scores.
        utility[today] = score[today]
        candidates = np.flatnonzero(pending)
        order = candidates[np.lexsort((tiebreak[candidates], -utility[candidates]))]
        plan = np.zeros(total, dtype=bool)
        # Meet each basin minimum first, then fill spare places across all basins.
        if reviews_left:
            for basin_index, minimum_left in enumerate(remaining_minima):
                if minimum_left:
                    plan[order[basin_codes[order] == basin_index][:minimum_left]] = True
            assert plan.sum() == remaining_minima.sum() <= reviews_left
            plan[order[~plan[order]][: reviews_left - int(plan.sum())]] = True
        assert plan.sum() == reviews_left
        # A future reservation can change. An accepted or declined record is final.
        decisions[today] = plan[today]
        accepted = today[plan[today]]
        reviews_left -= len(accepted)
        remaining_minima = np.maximum(
            remaining_minima - np.bincount(basin_codes[accepted], minlength=len(basins)), 0
        )
        pending[today] = False
        assert remaining_minima.sum() <= reviews_left <= pending.sum()
        assert (
            np.bincount(basin_codes[pending], minlength=len(basins)) >= remaining_minima
        ).all()
    assert not pending.any() and reviews_left == 0
    return decisions
