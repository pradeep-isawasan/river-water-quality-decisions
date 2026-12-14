"""Check when daily rankings can change a shortlist or its outcomes."""

import unittest
from collections import Counter

import numpy as np
from threadpoolctl import threadpool_limits

from allocation import CAPACITY, replay
from comparisons import METHODS, MULTIPLIERS, compare_daily, opportunities
from prediction import make_pairs, score
from synthetic import generate


class DailyComparisons(unittest.TestCase):
    """Compare alternative rankings and review counts on the same fictional visits."""

    @classmethod
    def setUpClass(cls):
        frame, features = make_pairs(generate())
        with threadpool_limits(limits=1):
            cls.scores, _ = score(frame, features)
        cls.panels = compare_daily(cls.scores)

    def test_different_lists_can_have_equal_yield(self):
        # Only record 0 becomes high. With two places, both lists include
        # it. With one place, only history includes it.
        rows = [dict(prior_high=0, transition=t) for t in (1, 0, 0)]
        two_places = opportunities(rows, [[0, 1, 2]], {0, 1}, {0, 1}, {0, 2})
        self.assertEqual(
            (two_places["different_lists"], two_places["different_counts"]), (1, 0)
        )
        one_place = opportunities(rows, [[0, 1, 2]], {0}, {0}, {2})
        self.assertEqual((one_place["different_counts"], one_place["history_led"]), (1, 1))

    def test_counts_and_reservations(self):
        choices = self.panels["opportunities"].set_index(["network", "year", "allocation"])
        # These four counts reproduce the worked example in the README.
        base = choices.loc["development", 2013, "history"]
        self.assertEqual(
            [base[k] for k in ("groups", "partial", "different_lists", "different_counts")],
            [49, 11, 5, 1],
        )
        reserve = self.panels["reservations"]
        self.assertEqual(len(reserve), 2 * 2 * len(METHODS) * len(MULTIPLIERS))
        self.assertEqual(set(reserve.multiplier), set(MULTIPLIERS))
        self.assertTrue(reserve.reviews.eq(reserve.network.map(CAPACITY)).all())
        ordinary = reserve.loc[reserve.multiplier.eq(1)]
        self.assertEqual(len(ordinary), 8)
        for (net, year), frame in self.scores.groupby(["network", "year"]):
            rows = frame.to_dict("records")
            _, selected, _, _ = replay(rows)
            for method in METHODS:
                result = ordinary.loc[
                    ordinary.network.eq(net)
                    & ordinary.year.eq(year)
                    & ordinary.policy.eq(method)
                ].iloc[0]
                self.assertEqual(
                    result.transitions, sum(rows[i]["transition"] for i in selected[method])
                )
        for invalid in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                replay(rows, reserve_factor=invalid)

    def test_relaxed_matching_preserves_date_and_basin(self):
        for _, frame in self.scores.groupby(["network", "year"]):
            rows = frame.to_dict("records")
            days, original, strict, _ = replay(rows)
            _, selected, relaxed, _ = replay(rows, match_status=False)
            self.assertEqual(original, selected)
            for key, chosen in relaxed.items():

                # Only the requirement to match previous status is removed.
                def quota(ids):
                    return Counter((days[i], rows[i]["basin"]) for i in ids)

                self.assertEqual(quota(chosen), quota(strict[key]))
                if key[0] == key[1]:
                    self.assertEqual(chosen, original[key[0]])

    def test_outcomes_do_not_change_choices(self):
        # Reverse the outcomes, keeping all prior information and scores
        # fixed. Every selection should stay exactly the same.
        data = self.scores.copy()
        data["high"] = 1 - data.high
        data["transition"] = data.high * (1 - data.prior_high)
        for (_, first), (_, second) in zip(
            self.scores.groupby(["network", "year"]),
            data.groupby(["network", "year"]),
            strict=True,
        ):
            for strict in (True, False):
                for multiplier in MULTIPLIERS:
                    settings = dict(reserve_factor=multiplier, match_status=strict)
                    self.assertEqual(
                        replay(first.to_dict("records"), **settings),
                        replay(second.to_dict("records"), **settings),
                    )


if __name__ == "__main__":
    unittest.main()
