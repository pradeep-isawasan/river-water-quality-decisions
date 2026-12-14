"""Check timing, review capacity and sensitivity to grouping in the primary replay.

Reconstruct the recent histories directly from observed visits and compare
them with the saved decision table. Then change information that should have
been unavailable to an earlier decision and check that the choice is unchanged.
"""

from inference import *


def other_grouping(a):
    """Repeat the matched comparison with and without separate basin quotas.

    A shared pool allows a record from one basin to replace a record from
    another. Report the lowest annual basin count to show the effect on coverage.
    """
    out = []
    for cols in [["release", "basin", "prior_high"], ["release", "prior_high"]]:
        for schedule in ["history", "concentration"]:
            quota = a.groupby(cols)[schedule].transform("sum")
            for model, score_column in zip(R, ["history_score", "logit", "ridge"]):
                rank = (
                    a.sort_values([score_column, "tiebreak"], ascending=[False, True])
                    .groupby(cols)
                    .cumcount()
                    .reindex(a.index)
                )
                selected = a[rank < quota]
                basin_counts = (
                    selected.groupby(["year", "basin"])
                    .size()
                    .reindex(pd.MultiIndex.from_product([Y, a.basin.unique()]), fill_value=0)
                )
                out.append(
                    dict(
                        schedule=schedule,
                        basin_fixed="basin" in cols,
                        ranking=model,
                        reviews=len(selected),
                        transitions=count(selected.new),
                        all_high=count(selected.high),
                        lowest_basin_year=int(basin_counts.min()),
                    )
                )
    save(out, "match_sensitivity")


def composition(a, d, v):
    """Compare recent histories at a common mix of baseline station risk.

    Use three bands based on high samples in 2021–2023. Weight both groups by
    the proportion of eligible visits in each band. Report percentage-point
    differences and count replicates with empty cells.
    """
    base = pd.DataFrame(
        {"station": d.station, "year": d.date.dt.year, "high": (v[:, :2] > LIMIT).any(1)}
    )
    counts = base[base.year < 2024].groupby("station").high.sum()
    # The three bands contain 0, 1–2 and 3–18 earlier high samples.
    band = pd.cut(a.station.map(counts), [-1, 0, 2, 18], labels=False)
    eligible = a.prior_high == 0
    recent_high = eligible & (a.clear6 == 0)
    weights = np.array([count(eligible & (band == b)) / count(eligible) for b in range(3)])
    scores = []
    point = float(
        pd.read_csv(ROOT / "recurrence/baseline_standardised.csv").difference_pp.iloc[0]
    )
    for tag, (resamples, idx) in zip(["station", "week"], boot(a)):
        cells = []
        for b in range(3):
            for mask in [recent_high, eligible & ~recent_high]:
                in_group = mask & (band == b)
                cells.extend([in_group.astype(int), in_group * a.high])
        values = pd.concat(cells, axis=1).groupby(idx).sum().to_numpy(dtype=float)
        # Each row contains three bands × two history groups × (visits, high visits).
        draws = np.vstack([values.sum(0), resamples @ values]).reshape(-1, 3, 2, 2)
        with np.errstate(invalid="ignore"):
            rates = draws[:, :, :, 1] / draws[:, :, :, 0]
        diff = 100 * ((rates[:, :, 0] - rates[:, :, 1]) @ weights)
        assert abs(diff[0] - point) < 1e-6
        lo, hi = ci(diff[1:])
        scores.append(
            dict(
                cluster=tag,
                observed_pp=point,
                lower_pp=lo,
                upper_pp=hi,
                draws=len(resamples),
                valid=int(np.isfinite(diff[1:]).sum()),
                empty_cells=int(np.isnan(diff[1:]).sum()),
            )
        )
    save(scores, "standardisation_check")


def verify(paper):
    """Check the recorded outcomes and dates, then test decision timing.

    For every eighth release date in each year, alter all outcome flags and
    the scores, previous status and availability of later records. The choices
    through the selected date must stay the same.
    """
    a = pd.read_csv(
        T / "decisions.csv", parse_dates=["previous_date", "release", "target_date"]
    )
    d, v, c = load(paper)
    # An independent loop over the complete raw station record.
    decision_by_visit = {(row.station, row.target_date): row for row in a.itertuples()}
    for station, g in d.groupby("station"):
        idx = g.index.to_list()
        flags = (v[idx, :2] > LIMIT).any(1)
        for i in range(18, 30):
            day = d.at[idx[i], "date"]
            decision = decision_by_visit[station, day]
            assert decision.prior_high == flags[i - 1] and decision.high == flags[i]
            assert decision.clear6 == (not any(flags[i - 6 : i])) and decision.clear3 == (
                not any(flags[i - 3 : i])
            )
            assert decision.first_record == (not any(flags[:i]))
            assert (
                decision.release
                == max(
                    pd.Timestamp(day.year - 1, 12, 31),
                    d.at[idx[i - 1], "date"] + pd.Timedelta(days=7),
                )
                < day
            )
    # Repeat the allocation on a copy. The annual roster and tie breaks stay fixed.
    checks = 0
    for year, g in a.groupby("year"):
        annual = g.reset_index(drop=True)
        original = alloc(annual)
        for cutoff in sorted(annual.release.unique())[::8]:
            altered = annual.copy()
            future = annual.release > cutoff
            for col in ["logit", "ridge", "rate6", "prior_high"]:
                altered.loc[future, col] = 1 - altered.loc[future, col]
            altered.loc[future, "release"] = pd.Timestamp(year + 1, 1, 1)
            for col in ["new", "high", "other", "ss_high", "nh_high"]:
                altered[col] = 1 - altered[col]
            result = alloc(altered)
            assert np.array_equal(original.loc[~future, P[1:]], result.loc[~future, P[1:]])
            checks += 1
    for n, p in enumerate(P):
        assert a.groupby("year")[p].sum().eq(60).all()
        if n:
            assert a.groupby(["year", "basin"])[p].sum().min() >= 2
    scope = pd.read_csv(T / "scope_for_ranking.csv")
    assert (
        scope.query(
            'period=="both" and schedule=="history" and group=="mixed_partial"'
        ).reviews.item()
        == 28
    )
    other_grouping(a)
    composition(a, d, v)
    write(
        dict(
            raw_row_checks=len(decision_by_visit),
            perturbed_release_prefixes=checks,
            policy_budgets_verified=True,
            diagnostic="Alter later scores, release dates, prior status and all verification outcomes. Earlier decisions remain identical.",
        ),
        "validation",
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parents[1])
