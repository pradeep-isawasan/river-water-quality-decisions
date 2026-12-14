"""How often can a different ranking change a daily review decision?"""

from collections import Counter

import pandas as pd

from allocation import outcome, replay

METHODS = ("history", "concentration")
MULTIPLIERS = (0.90, 0.95, 1.00, 1.05, 1.10)


def opportunities(rows, groups, base, history, forecast):
    """Count changes in the selected records and in the number of transitions.

    Each group shares a decision date, basin and previous status. Only
    records after a result within limits can have a transition. The base
    selection fixes the number of places in each group.
    """
    totals = dict.fromkeys(
        (
            "groups",
            "none",
            "full",
            "partial",
            "mixed_partial",
            "different_lists",
            "different_counts",
            "history_led",
            "forecast_led",
        ),
        0,
    )
    for ids in groups:
        if rows[ids[0]]["prior_high"]:
            continue
        history_ids, forecast_ids = history.intersection(ids), forecast.intersection(ids)
        slots = len(base.intersection(ids))
        assert len(history_ids) == len(forecast_ids) == slots
        # Check later outcomes only after fixing both shortlists.
        events = {i for i in ids if rows[i]["transition"]}
        history_hits, forecast_hits = len(events & history_ids), len(events & forecast_ids)
        totals["groups"] += 1
        totals["none" if slots == 0 else "full" if slots == len(ids) else "partial"] += 1
        # A ranking can change the count only when some records are selected
        # and the group contains both transitions and other outcomes.
        totals["mixed_partial"] += int(0 < slots < len(ids) and 0 < len(events) < len(ids))
        totals["different_lists"] += int(history_ids != forecast_ids)
        totals["different_counts"] += int(history_hits != forecast_hits)
        totals["history_led"] += int(history_hits > forecast_hits)
        totals["forecast_led"] += int(history_hits < forecast_hits)
    assert totals["groups"] == totals["none"] + totals["full"] + totals["partial"]
    assert totals["different_counts"] == totals["history_led"] + totals["forecast_led"]
    assert totals["different_counts"] <= totals["mixed_partial"] <= totals["partial"]
    assert totals["different_counts"] <= totals["different_lists"] <= totals["partial"]
    return totals


def counts(rows, ids):
    """Separate newly high readings from highs following another high."""
    result = outcome(rows, ids)
    result["repeat_highs"] = result["all_high"] - result["transitions"]
    return result


def compare_daily(scores):
    """Run the choice, reservation and matching checks by network and test year."""
    choice, reserve, matching = [], [], []
    for (network, year), frame in scores.groupby(["network", "year"]):
        keys = dict(network=network, year=year)
        rows = frame.to_dict("records")
        days, selected, strict, groups = replay(rows)
        # Allow records with different previous results to compete while
        # keeping the number of reviews per date and basin unchanged.
        _, repeated_selection, relaxed, _ = replay(rows, match_status=False)
        assert selected == repeated_selection
        for policy in METHODS:
            original = selected[policy]
            numbers = opportunities(
                rows,
                groups,
                original,
                strict[policy, "history"],
                strict[policy, "concentration"],
            )
            choice.append(dict(**keys, allocation=policy, **numbers))
            for label, lists in [("date_basin_status", strict), ("date_basin", relaxed)]:
                for ranking in METHODS:
                    picked = lists[policy, ranking]
                    assert Counter((days[i], rows[i]["basin"]) for i in picked) == Counter(
                        (days[i], rows[i]["basin"]) for i in original
                    )
                    matching.append(
                        dict(
                            **keys,
                            grouping=label,
                            allocation=policy,
                            ranking=ranking,
                            **counts(rows, picked),
                        )
                    )

        # Vary the value of saving a place for a future record. A multiplier
        # of 1 must reproduce each method's original selection exactly.
        for factor in MULTIPLIERS:
            _, alternatives, _, _ = replay(rows, reserve_factor=factor)
            for policy in METHODS:
                ids = alternatives[policy]
                if factor == 1.0:
                    assert ids == selected[policy]
                reserve.append(
                    dict(**keys, multiplier=factor, policy=policy, **counts(rows, ids))
                )
    return {
        name: pd.DataFrame(table)
        for name, table in [
            ("opportunities", choice),
            ("reservations", reserve),
            ("matching", matching),
        ]
    }
