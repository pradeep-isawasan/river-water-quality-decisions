"""Check the historical example format using only fictional records."""

import json
import unittest

from cases import case


def sample_group(history_places):
    """The two rankings agree on the first record but disagree on the second."""
    group = []
    for rank, forecast_rank in enumerate([1, 3, 4, 2], 1):
        group.append(
            dict(
                risk={"history": 1 / rank, "concentration": 1 / forecast_rank},
                saved={"history": int(rank <= history_places), "concentration": int(forecast_rank <= 2)},
                high=int(rank == 4),
                tie=rank,
                station="private-station",
                observation="private-reading",
            )
        )
    return {("private-date", "private-region", False): group}


class ExampleTests(unittest.TestCase):
    def test_full_ranks_survive_filtering(self):
        report = case(sample_group(2), 4, 2, 2, "XYZ")
        self.assertEqual(list(report["stations"]), list("XYZ"))
        self.assertEqual(report["stations"]["Z"], {
            "history_rank": 4,
            "forecast_rank": 2,
            "selected_by": "Forecasts",
            "transition": "Yes",
        })
        self.assertNotIn("private-", json.dumps(report))

    def test_matched_and_independent_allocations(self):
        report = case(sample_group(3), 4, 3, 2, "WXYZ")
        self.assertEqual(report["independent"]["history"]["reviews"], 3)
        self.assertEqual(report["matched"]["2"]["history"]["reviews"], 2)
        self.assertEqual(report["stations"]["Y"]["selected_by"], "Neither")
        self.assertEqual(report["matched"]["2"]["concentration"]["flagged"], 1)
        self.assertEqual(report["matched"]["2"]["history"]["flagged"], 0)
        for row in report["stations"].values():
            self.assertEqual(set(row), {"history_rank", "forecast_rank", "selected_by", "transition"})

    def test_ambiguous_example_stops(self):
        groups = sample_group(2)
        groups["another-date", "another-region", False] = next(iter(groups.values()))
        with self.assertRaisesRegex(AssertionError, "exactly one"):
            case(groups, 4, 2, 2, "XYZ")


if __name__ == "__main__":
    unittest.main()
