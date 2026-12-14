"""Simulate station reviews and compare shortlists using fictional measurements."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from allocation import RANKS, bounds, outcome, paired_draws, replay
from prediction import make_pairs, score
from synthetic import generate
from comparisons import compare_daily

CALENDARS = (
    "daily",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


def evaluate(scores):
    """Measure prediction accuracy, then compare the resulting selections.

    Accuracy uses only visits after a sample within limits, pooled over
    both test years. Every visit competes for a review in its own year.
    """
    forecasts, schedules, matched, audit = [], [], [], []
    for net, group in scores.groupby("network"):
        eligible = group.loc[group.prior_high.eq(0)]
        for model in RANKS:
            forecasts.append(
                dict(
                    network=net,
                    score=model,
                    eligible=len(eligible),
                    transitions=eligible.transition.sum(),
                    auroc=roc_auc_score(eligible.transition, eligible[model]),
                    average_precision=average_precision_score(
                        eligible.transition, eligible[model]
                    ),
                    brier=brier_score_loss(eligible.transition, eligible[model]),
                )
            )

        for year, annual in group.groupby("year"):
            rows = annual.to_dict("records")
            for pos, name in enumerate(CALENDARS):
                # None means daily. Weekday numbers run from Monday (0) to Sunday (6).
                days, selected, inherited, groups = replay(rows, pos - 1 if pos else None)
                keys = dict(network=net, year=year, calendar=name)
                for rule, chosen in selected.items():
                    schedules.append(dict(**keys, policy=rule, **outcome(rows, chosen)))
                for (schedule, ranking), chosen in inherited.items():
                    limits = bounds(rows, chosen, groups)
                    result = outcome(rows, chosen)
                    assert limits["minimum"] <= result["transitions"] <= limits["maximum"]
                    matched.append(
                        dict(**keys, allocation=schedule, ranking=ranking, **result, **limits)
                    )

                # Retain one row per visit and calendar so readers can trace
                # each summary count back to the records selected.
                for i, r in enumerate(rows):
                    selection = {
                        f"pick_{rule}": int(i in ids) for rule, ids in selected.items()
                    }
                    matches = {f"{s}__{k}": int(i in ids) for (s, k), ids in inherited.items()}
                    audit.append(
                        dict(
                            **keys,
                            day=days[i],
                            station=r["station"],
                            visit=r["visit"],
                            basin=r["basin"],
                            **selection,
                            **matches,
                        )
                    )
    return {
        k: pd.DataFrame(v)
        for k, v in (
            ("prediction", forecasts),
            ("independent", schedules),
            ("matched", matched),
            ("choices", audit),
        )
    }


def save(out, name, data):
    """Write one named results table with consistent dates and precision."""
    data.to_csv(
        out / (name + ".csv"), index=False, float_format="%.12g", date_format="%Y-%m-%d"
    )


def run(out, draws):
    """Generate, score and replay the example, writing results to a new folder."""
    if not __debug__:
        raise RuntimeError("Use Python without -O so the consistency checks run.")
    if draws < 1:
        raise ValueError("Choose a positive number of draws.")
    out.mkdir(exist_ok=False, parents=True)

    # Read the saved visits as text to preserve entries such as "<0.08".
    source = out / "synthetic_visits.csv"
    generate().to_csv(source, index=False)
    records = pd.read_csv(source, dtype=str, keep_default_na=False)
    frame, predictors = make_pairs(records)
    with threadpool_limits(limits=1):
        scores, tuning = score(frame, predictors)
    save(out, "scores", scores)

    # Compare independent and matched choices across all eight calendars,
    # then examine what changed under daily decisions.
    report = evaluate(scores)
    for name, table in report.items():
        save(out, name, table)
    for name, table in compare_daily(scores).items():
        save(out, name, table)

    # In each resample, subtract the history count from the forecast count.
    # The middle 95% of the differences gives an illustrative interval.
    intervals, samples = [], []
    for net, group in scores.groupby("network"):
        sample = pd.DataFrame(paired_draws(group, draws))
        samples.append(sample.assign(network=net))
        for col in ("independent", "history", "concentration"):
            lo, hi = np.quantile(sample[col], [0.025, 0.975])
            intervals.append(dict(network=net, allocation=col, lower=lo, upper=hi))
    save(out, "draws", pd.concat(samples, ignore_index=True))
    save(out, "intervals", pd.DataFrame(intervals))

    meta = dict(
        source="Fully synthetic demonstration",
        visits=len(records),
        tuning=tuning,
        pairs=len(frame),
        draws_per_network=draws,
    )
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("Synthetic example only. Annual policy outcomes")
    daily = report["independent"].loc[lambda t: t.calendar.eq("daily")]
    print(daily.to_string(index=False))
    print(f"Saved synthetic outputs in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("demo_output"), help="New directory for results"
    )
    parser.add_argument(
        "--draws", type=int, default=200, help="Paired station resamples per network"
    )
    args = parser.parse_args()
    run(args.out, args.draws)
