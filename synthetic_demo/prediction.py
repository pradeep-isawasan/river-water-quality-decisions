"""Use earlier visits to estimate the risk of a high reading at the next visit."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss
from sklearn.preprocessing import StandardScaler

from synthetic import CHEMISTRY, NETWORKS, ROUNDS, START


# The first two CHEMISTRY columns are ammoniacal nitrogen and suspended solids in mg/L.
LIMITS = np.array([0.9, 150.0])
DELAY = pd.Timedelta(days=7)
VALID_YEAR = START + 2
TEST_YEARS = [START + 3, START + 4]


def make_pairs(records):
    """Pair each visit with the next visit at the same station.

    Each of the 27 stations contributes 29 pairs from 30 visits. Return a table
    of dates, scores and outcomes plus a separate 783 × 35 predictor matrix.
    Rows with the same index describe the same pair.
    """
    required = {"date", "station", "network", "basin", *CHEMISTRY}
    if set(records) != required or set(records.network) != set(NETWORKS):
        raise ValueError("Unexpected columns or network names. See SCHEMA.md.")
    if records.isna().any().any() or records.eq("").any().any():
        raise ValueError("Missing fields are unsupported.")

    visits = records.copy()
    visits["date"] = pd.to_datetime(visits.date, format="%Y-%m-%d")
    visits = visits.sort_values(["station", "date"]).reset_index(drop=True)
    if visits.duplicated(["station", "date"]).any():
        raise ValueError("Duplicate station and date.")
    visits_per_year = visits.groupby(["network", "station", visits.date.dt.year]).size()
    if (
        visits.network.groupby(visits.station).nunique().max() != 1
        or visits.basin.groupby(visits.station).nunique().max() != 1
        or visits.groupby("network").station.nunique().to_dict() != NETWORKS
        or set(visits.date.dt.year) != set(range(START, START + 5))
        or len(visits_per_year) != 5 * sum(NETWORKS.values())
        or not visits_per_year.eq(ROUNDS).all()
    ):
        raise ValueError("Expected a balanced demonstration roster.")

    # A value such as "<0.08" becomes 0.04 with a flag. Reject any reporting
    # limit that leaves us unable to tell whether the sample was high.
    raw = np.stack([visits[k].str.removeprefix("<").astype(float) for k in CHEMISTRY], axis=1)
    censored = np.stack([visits[k].str.startswith("<") for k in CHEMISTRY], axis=1)
    if (
        not np.isfinite(raw).all()
        or (raw < 0).any()
        or ((raw[:, :2] > LIMITS) & censored[:, :2]).any()
    ):
        raise ValueError("Invalid measurement or ambiguous screening result.")
    values = np.where(censored, raw / 2.0, raw)

    pairs, features = [], []
    for station, station_visits in visits.groupby("station"):
        indices = station_visits.index.to_numpy()
        for j in range(1, len(indices)):
            previous_index, target_index = indices[j - 1], indices[j]
            previous = visits.at[previous_index, "date"]
            # j is the next visit's position. The slice ends before that visit.
            prior = values[indices[:j]]
            above_limits = prior[:, :2] > LIMITS
            highs = above_limits.any(axis=1)
            angle = 2 * np.pi * (previous.dayofyear - 1) / 365.25
            gap_days = (previous - visits.at[indices[j - 2], "date"]).days if j > 1 else 0

            # 24 chemistry features (four sets of six), four timing and visit
            # features, and seven summaries of previous high readings.
            features.append(
                np.r_[
                    np.log1p(prior[-1]),
                    np.log1p(prior.mean(axis=0)),
                    np.log1p(prior[-3:].mean(axis=0)),
                    censored[previous_index].astype(int),
                    np.sin(angle),
                    np.cos(angle),
                    gap_days,
                    np.log1p(j),
                    above_limits[-1].astype(int),
                    above_limits.mean(axis=0),
                    int(highs[-1]),
                    highs.mean(),
                    highs[-3:].mean(),
                ]
            )

            # Keep next-visit measurements out of the predictors above.
            target = values[target_index, :2]
            high = int((target > LIMITS).any())
            pairs.append(
                dict(
                    network=visits.at[previous_index, "network"],
                    station=station,
                    basin=visits.at[previous_index, "basin"],
                    year=START + j // ROUNDS,
                    visit=1 + j % ROUNDS,
                    previous=previous,
                    target=visits.at[target_index, "date"],
                    prior_high=int(highs[-1]),
                    high=high,
                    transition=high * int(not highs[-1]),
                    nh=target[0],
                    ss=target[1],
                    # A result six visits older receives half the weight.
                    history=np.average(highs, weights=2.0 ** (-np.arange(j)[::-1] / 6)),
                )
            )

    frame, predictors = pd.DataFrame(pairs), np.asarray(features)
    assert predictors.shape == (len(frame), 35) and np.isfinite(predictors).all()
    assert frame.target.dt.year.eq(frame.year).all()
    return frame, predictors


def fold(frame, x, year):
    """Build training and scoring tables and predictor matrices for one year.

    Only development results released by 31 December of the preceding year
    enter training. The scoring year uses each station's own history as
    results become available, including at stations in the transfer network.
    """
    opening = pd.Timestamp(year - 1, 12, 31)
    prior = frame.loc[frame.target + DELAY <= opening]
    train = prior.loc[prior.network.eq("development")]
    use = frame.year.eq(year)
    if year == VALID_YEAR:
        use &= frame.network.eq("development")
    test = frame.loc[use].copy()
    # The first decision can be made at the annual opening. Otherwise, wait
    # seven days for the previous visit's result, then freeze that score.
    test["release"] = (test.previous + DELAY).clip(lower=opening)
    assert test.release.lt(test.target).all() and train.index.intersection(test.index).empty

    # Learn the scale on training rows only. Append one column per development
    # station (5 for a match, 0 otherwise). Transfer stations get all zeros.
    scaler = StandardScaler().fit(x[train.index])
    station = pd.get_dummies(train.station, dtype=float)
    indicators = station.columns
    train_x = np.c_[scaler.transform(x[train.index]), 5.0 * station.to_numpy()]
    test_station = pd.get_dummies(test.station, dtype=float).reindex(
        columns=indicators, fill_value=0
    )
    test_x = np.c_[scaler.transform(x[test.index]), 5.0 * test_station.to_numpy()]
    assert not test_station.loc[test.network.eq("transfer")].to_numpy().any()

    # Reserve places for later visits using rates known at the year's opening.
    # Add the equivalent of four observations at each network's average rate.
    for net, group in prior.groupby("network"):
        rows = test.network.eq(net)
        for col in ("high", "transition"):
            counts = group.groupby("station")[col].agg(["sum", "size"])
            rates = (counts["sum"] + 4 * group[col].mean()) / (counts["size"] + 4)
            test.loc[rows, "base_" + col] = test.loc[rows, "station"].map(rates)
    assert test[["base_high", "base_transition"]].notna().all().all()
    return train, test, train_x, test_x


def risk(train, a, b, strength):
    """Fit logistic regression on matrix a and score each row of matrix b.

    The outcome is any high reading, including a repeat high.
    """
    model = LogisticRegression(C=strength, tol=1e-8, max_iter=5000).fit(a, train.high)
    if model.n_iter_[0] >= 5000:
        raise RuntimeError("Logistic fit did not converge.")
    return model.predict_proba(b)[:, 1]


def level(train, a, b, col, penalty):
    """Fit ridge regression on a and predict log(1 + concentration) for b."""
    return Ridge(alpha=penalty).fit(a, np.log1p(train[col])).predict(b)


def score(frame, x):
    """Choose model settings in 2012, then refit for 2013 and 2014.

    Return scored test visits and the settings chosen on development data.
    The recent-history score already travels with each pair.
    """
    train, valid, train_x, score_x = fold(frame, x, VALID_YEAR)
    assert (valid.target + DELAY <= pd.Timestamp(VALID_YEAR, 12, 31)).all()
    # Direct prediction. Choose the smallest mean squared probability error.
    brier_scores = {
        c: brier_score_loss(valid.high, risk(train, train_x, score_x, c))
        for c in (0.01, 0.1, 1.0)
    }
    params = {"logistic_C": min(brier_scores, key=brier_scores.get)}

    # Concentration prediction. Choose each indicator's penalty separately.
    residuals = []
    for col in ("nh", "ss"):
        residual = {
            alpha: np.log1p(valid[col].to_numpy()) - level(train, train_x, score_x, col, alpha)
            for alpha in (1, 10, 100)
        }
        params[col] = min(residual, key=lambda k: np.mean(residual[k] ** 2))
        residuals.append(residual[params[col]])

    # Each row holds the two forecast errors from one validation visit.
    paired_errors = np.column_stack(residuals)
    annual_scores = []
    for year in TEST_YEARS:
        train, test, train_x, score_x = fold(frame, x, year)
        test["logistic"] = risk(train, train_x, score_x, params["logistic_C"])
        forecasts = np.column_stack(
            [level(train, train_x, score_x, col, params[col]) for col in ("nh", "ss")]
        )

        # Combine every forecast with every observed pair of errors, giving
        # 162 test visits × 108 validation visits × 2 indicators per year.
        scenarios = forecasts[:, None, :] + paired_errors[None, :, :]
        # Count a scenario once if either indicator is high. The share of
        # such scenarios gives one risk score for each test visit.
        test["concentration"] = (scenarios > np.log1p(LIMITS)).any(axis=2).mean(axis=1)
        test["fit_size"] = len(train)
        annual_scores.append(test)
    return pd.concat(annual_scores, ignore_index=True), params
