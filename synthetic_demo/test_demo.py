"""Check the fictional example against known results and decision rules."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from allocation import CAPACITY, FLOOR, RANKS, RULES, allocate
from prediction import make_pairs
from run_demo import run
from synthetic import generate


class SyntheticChecks(unittest.TestCase):
    """Check the data, the timing of decisions and the annual limits on reviews."""

    def test_outcomes_are_excluded_from_features(self):
        source = generate()
        frame, x = make_pairs(source)
        changed = source.copy()
        # The final sample is never used as history. Changing its result
        # should change some outcomes while leaving all predictors intact.
        latest = changed.groupby("station").tail(1).index
        changed.loc[latest, "ss_mg_l"] = "900.0"
        other, y = make_pairs(changed)
        self.assertTrue((other.high != frame.high).any())
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(frame.history, other.history)

    def test_unknown_live_score_has_no_effect_today(self):
        # One basin. Only row zero is available today. The third value is
        # revealed tomorrow and must not affect today's commitment.
        def first(future):
            chosen = allocate(
                [1, 2, 2], ["g"] * 3, [0, 1, 2], [0.55, 0.7, future], [0, 0.6, 0.3], 2
            )
            return 0 in chosen

        self.assertTrue(first(0.0))
        self.assertTrue(first(1.0))

    def test_reject_ambiguous_limits(self):
        source = generate()
        # A value below 5 mg/L could be on either side of the 0.9 mg/L limit.
        source.loc[source.index[0], "nh3_n_mg_l"] = "<5"
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            make_pairs(source)

    def test_synthetic_reference_and_constraints(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "synthetic"
            run(out, 200)
            metadata = json.loads((out / "run.json").read_text(encoding="utf-8"))
            self.assertEqual((metadata["visits"], metadata["pairs"]), (810, 783))
            self.assertEqual(metadata["tuning"], {"logistic_C": 0.01, "nh": 100, "ss": 100})

            # Rows run by network then year, with one column per rule.
            annual = pd.read_csv(out / "independent.csv")
            daily = annual[annual.calendar.eq("daily")]
            counts = daily.pivot(
                index=["network", "year"], columns="policy", values="transitions"
            )
            self.assertEqual(
                counts[list(RULES)].to_numpy().tolist(),
                [[5, 6, 4, 5, 3], [3, 6, 5, 4, 0], [6, 3, 4, 2, 2], [1, 1, 1, 1, 1]],
            )
            self.assertEqual(len(annual), 2 * 2 * 8 * len(RULES))
            self.assertTrue(annual.reviews.eq(annual.network.map(CAPACITY)).all())

            # A visit appears once per calendar. Its score must be available
            # on the decision date and the next sample must still lie ahead.
            chosen = pd.read_csv(out / "choices.csv")
            scores = pd.read_csv(out / "scores.csv")
            keys = ["network", "year", "station", "visit"]
            info = chosen.merge(
                scores[keys + ["prior_high", "target", "release"]],
                on=keys,
                validate="many_to_one",
            )
            self.assertEqual(len(info), len(scores) * 8)
            self.assertTrue(((info.release <= info.day) & (info.day < info.target)).all())

            # Each rule meets the annual basin minimum. Reordering within
            # a group must preserve the original number of reviews.
            base = ["network", "year", "calendar", "basin"]
            quotas = info.groupby(base + ["day", "prior_high"]).sum(numeric_only=True)
            minima = info.groupby(base).sum(numeric_only=True)
            for rule in RULES:
                self.assertTrue((minima["pick_" + rule] >= FLOOR).all())
            for rule in RANKS:
                for rank in RANKS:
                    np.testing.assert_array_equal(
                        quotas["pick_" + rule], quotas[f"{rule}__{rank}"]
                    )

            draws = pd.read_csv(out / "draws.csv")
            self.assertEqual(len(draws), 400)
            self.assertGreater(draws.independent.nunique(), 1)
            matched = pd.read_csv(out / "matched.csv")
            self.assertTrue(
                (matched.transitions.between(matched.minimum, matched.maximum)).all()
            )
            with self.assertRaises(FileExistsError):
                run(out, 1)


if __name__ == "__main__":
    unittest.main()
