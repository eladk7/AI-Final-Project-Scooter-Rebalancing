import unittest

import pandas as pd

from experiments.run_final_experiments import (
    OUTPUT,
    TEST_SEEDS,
    SCENARIOS,
    validate_results,
    validate_selection,
)


class TestFinalExperiments(unittest.TestCase):

    def test_selected_model(self):
        selected = validate_selection()

        self.assertIn(
            selected,
            [
                "Q-Learning-3000",
                "Q-Learning-10000",
                "Q-Learning-30000",
            ],
        )

    def test_independent_seeds(self):
        seeds = set(TEST_SEEDS)

        self.assertTrue(
            seeds.isdisjoint(range(10000, 40000))
        )

        self.assertTrue(
            seeds.isdisjoint(range(2000, 2030))
        )

        self.assertTrue(
            seeds.isdisjoint(range(100, 110))
        )

    def test_scenarios(self):
        self.assertEqual(
            list(SCENARIOS.values()),
            [0.5, 1.0, 1.5, 2.0],
        )

    def test_final_results(self):
        frame = pd.read_csv(
            OUTPUT / "final_results.csv"
        )

        validate_results(frame)

    def test_memory_results(self):
        frame = pd.read_csv(
            OUTPUT / "memory_results.csv"
        )

        self.assertEqual(len(frame), 60)

        self.assertEqual(
            frame["agent"].nunique(), 5
        )

        self.assertTrue(
            (frame["peak_traced_memory_mb"] > 0).all()
        )

        self.assertTrue(
            (frame["invalid_actions"] == 0).all()
        )

    def test_sensitivity_results(self):
        frame = pd.read_csv(
            OUTPUT / "sensitivity_results.csv"
        )

        self.assertEqual(len(frame), 80)

        self.assertEqual(
            frame["agent"].nunique(), 2
        )

        self.assertTrue(
            (frame["planning_horizon"] == 3).all()
        )

        self.assertTrue(
            (frame["invalid_actions"] == 0).all()
        )


if __name__ == "__main__":
    unittest.main()
