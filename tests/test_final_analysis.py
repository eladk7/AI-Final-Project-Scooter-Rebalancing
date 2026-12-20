"""Tests for final statistical analysis artifacts."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.analyze_final_results import (
    OUTPUT,
    FIGURES,
    METRICS,
    confidence_interval,
    paired_analysis,
)


class TestFinalAnalysis(unittest.TestCase):

    def test_constant_confidence_interval(self):

        low, high = confidence_interval(
            np.full(50, 7.0)
        )

        self.assertAlmostEqual(low, 7.0)
        self.assertAlmostEqual(high, 7.0)

    def test_reproducible_bootstrap(self):

        values = np.arange(50)

        self.assertEqual(
            confidence_interval(values),
            confidence_interval(values),
        )

    def test_descriptive_records(self):

        frame = pd.read_csv(
            OUTPUT / "descriptive_with_ci.csv"
        )

        self.assertEqual(
            len(frame),
            4 * 5 * len(METRICS),
        )

        self.assertTrue((frame["n"] == 50).all())

        self.assertTrue(
            (frame["ci95_low"] <= frame["ci95_high"]).all()
        )

    def test_paired_records(self):

        frame = pd.read_csv(
            OUTPUT / "paired_vs_greedy.csv"
        )

        self.assertEqual(
            len(frame),
            4 * 4 * len(METRICS),
        )

        self.assertTrue((frame["n"] == 50).all())

        self.assertTrue(
            (
                frame["wins"]
                + frame["ties"]
                + frame["losses"]
                == 50
            ).all()
        )

        np.testing.assert_allclose(
            frame["mean"],
            frame["candidate_mean"] - frame["baseline_mean"],
            atol=1e-9,
        )

    def test_overall_paired_records(self):

        frame = pd.read_csv(
            OUTPUT / "overall_paired_vs_greedy.csv"
        )

        self.assertEqual(
            len(frame),
            4 * len(METRICS),
        )

        self.assertTrue((frame["n"] == 50).all())

    def test_sensitivity_records(self):

        frame = pd.read_csv(
            OUTPUT / "sensitivity_paired_analysis.csv"
        )

        self.assertEqual(
            len(frame),
            4 * len(METRICS),
        )

        self.assertTrue((frame["n"] == 10).all())

    def test_rankings(self):

        frame = pd.read_csv(
            OUTPUT / "final_rankings.csv"
        )

        self.assertEqual(len(frame), 5)

        self.assertEqual(
            frame["agent"].nunique(), 5
        )

        self.assertEqual(
            frame["reward_rank"].min(), 1
        )

    def test_figures(self):

        figures = list(
            FIGURES.glob("final_*.png")
        )

        self.assertGreaterEqual(len(figures), 12)

        for figure in figures:
            self.assertGreater(
                figure.stat().st_size, 1000
            )

    def test_key_findings(self):

        path = OUTPUT / "key_findings.json"

        self.assertTrue(path.is_file())
        self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
