"""Compare simulated decisions and prediction scores on the same visits.

The bootstrap repeats whole stations or sampling weeks to reflect dependence
between visits. Each replicate reuses the fitted scores and recorded choices.
These intervals describe variation with the fits and decisions held fixed.
"""

from replay import *


def boot(a):
    """Draw 10,000 sets of station weights and 10,000 sets of week weights.

    Sampling weeks are drawn separately within each evaluation year. Each
    weight counts how often a cluster was drawn. The matching index assigns
    that weight to every row from the same cluster.
    """
    rng = np.random.default_rng(SEED)

    def draw(k):
        """Count how often each of k equally likely clusters appears in k draws."""
        return rng.multinomial(k, np.repeat(1 / k, k), size=10000)

    station_weights = draw(a.station.nunique())
    week_weights = np.column_stack(
        [draw(g.target_week.nunique()) for _, g in a.groupby("year")]
    )
    week = pd.MultiIndex.from_frame(a[["year", "target_week"]])
    return [
        (station_weights, pd.factorize(a.station, sort=True)[0]),
        (week_weights, pd.factorize(week, sort=True)[0]),
    ]


def ci(x):
    """Take empirical 2.5th and 97.5th percentiles, omitting undefined replicates."""
    if np.ndim(x) > 1:
        return np.nanquantile(x, [0.025, 0.975], axis=0, method="inverted_cdf")
    return np.nanquantile(x, [0.025, 0.975], method="inverted_cdf")


def paired(a, B):
    """Count gains and losses for two rules applied to the same records.

    Each eligible record contributes +1 when only the first rule selected
    it, −1 when only the reference selected it, and zero otherwise. Sum these
    changes within clusters, then apply the same resampling weights to both rules.
    """
    contributions = {}
    comparisons = []
    endpoints = {
        "transitions": a.new,
        "other_high": a.other,
        "all_high": a.high,
        "prior_within_reviews": 1 - a.prior_high,
        "non_high_reviews": 1 - a.high,
        "recent_transitions": a.new * (1 - a.clear6),
        "after_three": a.high * a.clear3,
        "after_six": a.high * a.clear6,
        "first_on_record": a.high * a.first_record,
        "nh_transitions": a.new * a.nh_high,
        "ss_transitions": a.new * a.ss_high,
    }
    contrasts_to_run = [
        ("H2", "priority", "equal"),
        ("H3", "history__concentration", "history"),
        ("H3_reverse", "concentration", "concentration__history"),
        ("independent", "concentration", "history"),
        ("logit_vs_history", "priority", "history"),
        ("matched_logit", "history__priority", "history"),
        ("history_vs_fixed", "history", "fixed"),
        ("priority_vs_fixed", "priority", "fixed"),
        ("model_vs_fixed", "concentration", "fixed"),
        ("basin_minimum", "priority", "no_floor"),
    ]
    a = a.copy()
    floor = (
        pd.read_csv(T / "scenario_flags.csv").query("scenario=='floor0'").reset_index(drop=True)
    )
    assert np.array_equal(floor.station, a.station) and np.array_equal(
        floor.target_date, a.target_date.astype(str)
    )
    a["no_floor"] = floor.priority
    for name, first, base in contrasts_to_run:
        diff = a[first] - a[base]
        for per, g in periods(a):
            for endpoint, e in endpoints.items():
                mask = e * a.index.isin(g.index)
                d = mask * diff
                contributions[len(comparisons)] = d
                comparisons.append(
                    dict(
                        contrast=name,
                        period=per,
                        endpoint=endpoint,
                        rule=first,
                        reference=base,
                        flagged=count(a[first] * mask),
                        reference_flagged=count(a[base] * mask),
                        gained=count(d > 0),
                        lost=count(d < 0),
                        net=count(d),
                    )
                )
    row_changes = pd.DataFrame(contributions)
    stats = pd.DataFrame(comparisons)
    for tag, (weights, idx) in zip(["station", "week"], B):
        totals = row_changes.groupby(idx).sum().to_numpy()
        lower, upper = ci(weights.astype(float) @ totals.astype(float))
        stats[tag + "_lo"] = lower
        stats[tag + "_hi"] = upper
    save(stats, "paired_differences")
    contrasts = {contrast_name: (a[v] - a[w]) for contrast_name, v, w in contrasts_to_run[:4]}
    # Omit one cluster at a time to check its influence on the difference.
    impact = []
    for field in ["station", "basin", "target_week"]:
        for label, g in a.groupby(field):
            for comparison, delta in contrasts.items():
                for endp in ("transitions", "all_high", "other_high"):
                    x = delta * endpoints[endp]
                    impact.append(
                        dict(
                            contrast=comparison,
                            omitted_unit=field,
                            omitted=label,
                            endpoint=endp,
                            observed=count(x),
                            remaining_net=count(x) - count(x[g.index]),
                        )
                    )
    save(impact, "influence")
    # Change the ranking once under each schedule, then average the two changes.
    # Do the same for the schedule. The two components add to the total difference.
    components = []
    for per, g in periods(a):
        for name, e in endpoints.items():
            v = e.loc[g.index]
            history_both = count(v * g.history)
            history_schedule = count(v * g.history__concentration)
            forecast_schedule = count(v * g.concentration__history)
            forecast_both = count(v * g.concentration)
            components.append(
                dict(
                    period=per,
                    outcome=name,
                    history_history=history_both,
                    history_concentration=history_schedule,
                    concentration_history=forecast_schedule,
                    concentration_concentration=forecast_both,
                    total_change=forecast_both - history_both,
                    ranking_component=(
                        (history_schedule - history_both) + (forecast_both - forecast_schedule)
                    )
                    / 2,
                    allocation_component=(
                        (forecast_schedule - history_both) + (forecast_both - history_schedule)
                    )
                    / 2,
                )
            )
    save(components, "allocation_components")
    # A transition requires the previous sample to be within both limits. Among
    # these records only a partially selected group with mixed outcomes can
    # yield a different event count when the ranking changes.
    choices = []
    for per, g in periods(a):
        for schedule in R:
            eligible = g[g.prior_high == 0]
            places = eligible[schedule + "_n"]
            size = eligible.cohort_size
            events = eligible.cohort_events
            partial = (0 < places) & (places < size)
            mixed = partial & (events > 0) & (events < size)
            for tag, mask in [
                ("all", size > 0),
                ("none", places == 0),
                ("full", places == size),
                ("partial", partial),
                ("mixed_partial", mixed),
            ]:
                v = eligible[mask]
                choices.append(
                    dict(
                        period=per,
                        schedule=schedule,
                        group=tag,
                        cohorts=v.groupby(["release", "basin"]).ngroups,
                        candidates=len(v),
                        reviews=count(v[schedule]),
                        events=count(v.high),
                        **{r: count(v.high * v[schedule + "__" + r]) for r in R},
                        changed_review_pairs=count(
                            v[schedule + "__history"] > v[schedule + "__concentration"]
                        ),
                    )
                )
    save(choices, "scope_for_ranking")
    return stats


def weighted_metrics(y, p, w):
    """Calculate ROC area, average precision and Brier score for each weight row.

    Group equal scores together from highest to lowest. ROC area gives half
    credit for ties, and average precision weights each precision by its gain
    in recall. A Brier score is the mean squared probability error.
    """
    # Sorting negated scores places the highest original risk first.
    labels, score_group = np.unique(-p, return_inverse=True)
    positives = np.zeros((len(w), len(labels)))
    negatives = np.zeros_like(positives)
    for j in range(len(score_group)):
        (positives if y[j] else negatives)[:, score_group[j]] += w[:, j]
    total_positive = positives.sum(1)
    total_negative = negatives.sum(1)
    positive_so_far = positives.cumsum(1)
    negative_so_far = negatives.cumsum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = (positives * (total_negative[:, None] - negative_so_far + 0.5 * negatives)).sum(
            1
        ) / (total_positive * total_negative)
        ap = (
            positives
            * np.divide(
                positive_so_far,
                positive_so_far + negative_so_far,
                out=np.zeros_like(positive_so_far),
                where=(positive_so_far + negative_so_far) > 0,
            )
        ).sum(1) / total_positive
        brier = (w @ (p - y) ** 2) / (total_positive + total_negative)
    return np.c_[auc, ap, brier]


def skill(a, B):
    """Compare the two models with recent history on identical resampled visits.

    The first row holds the observed metrics. Remaining rows are bootstrap
    replicates. Higher ROC area and average precision favour a model, whereas
    a lower Brier score means smaller probability errors.
    """
    result = []
    for scope, mask in [
        ("all", a.high >= 0),
        ("prior_within", a.prior_high == 0),
        ("after_six", a.clear6 == 1),
    ]:
        eligible = a[mask]
        y = eligible.high.to_numpy()
        for key, (weights, idx) in zip(["station", "week"], B):
            cluster_index = idx[mask.to_numpy()]
            scores = {}
            for model, col in zip(R, ["history_score", "logit", "ridge"]):
                p = eligible[col].to_numpy()
                rows = [weighted_metrics(y, p, np.ones((1, len(y))))]
                # Batch the replicates to limit memory use.
                for lo in range(0, len(weights), 250):
                    rows.append(
                        weighted_metrics(
                            y, p, weights[lo : lo + 250, cluster_index].astype(float)
                        )
                    )
                estimates = np.vstack(rows)
                assert np.allclose(
                    estimates[0],
                    [roc_auc_score(y, p), average_precision_score(y, p), np.mean((y - p) ** 2)],
                )
                scores[model] = estimates
            for model_name in ["concentration", "priority"]:
                delta = scores[model_name] - scores["history"]
                lo, hi = ci(delta[1:])
                for j, metric in enumerate(["auroc", "average_precision", "brier"]):
                    result.append(
                        dict(
                            scope=scope,
                            cluster=key,
                            model=model_name,
                            reference="history",
                            metric=metric,
                            estimate=scores[model_name][0, j],
                            baseline=scores["history"][0, j],
                            difference=delta[0, j],
                            lower=lo[j],
                            upper=hi[j],
                            valid_resamples=int(np.isfinite(delta[1:, j]).sum()),
                        )
                    )
    save(result, "score_differences")


def main(paper):
    """Run the replay, quantify paired differences and export full-precision scores."""
    decisions, annual = replay(paper)
    breakdowns(decisions)
    resamples = boot(decisions)
    stats = paired(decisions, resamples)
    skill(decisions, resamples)
    # Supply full-precision primary scores for the independent fold checks.
    cols = [
        "station",
        "target_date",
        "release",
        "year",
        "lag",
        "logit",
        "ridge",
        "base_high",
        "base_new",
    ]
    pd.concat(annual.values(), ignore_index=True)[cols].to_csv(
        T / "fold_scores.csv", index=False
    )
    assert len(decisions) == 600 and count(decisions.new) == 65 and count(decisions.high) == 134
    assert np.array_equal(decisions.high, decisions.new + decisions.other)
    assert len(set(decisions.station)) == 50
    print(
        stats.query(
            "period=='both' and contrast in ['H2','H3','H3_reverse','independent'] and endpoint in ['transitions','other_high','all_high']"
        ).to_string(index=False)
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parents[1])
