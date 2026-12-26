"""Integrity checks on committed measurement files and derived statistics."""
import csv
import unittest
from pathlib import Path
import numpy as np

from analyze import paired, summarize, latent_summary


def load(name):
    with (Path("results") / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


class RecordedResults(unittest.TestCase):
    def test_synthetic_grid(self):
        for name in ("pilot", "fresh", "target", "benchmark"):
            seeds = range(10, 30) if name in ("fresh", "target") else range(10)
            modes = ("direct", "staged", "short") if name == "pilot" else ("direct", "staged")
            expected = {(seed, mode, step) for seed in seeds for mode in modes
                        for step in (3000, 6000, 10000)}
            rows = load(name)
            self.assertEqual(len(rows), len(expected))
            self.assertEqual({(int(r["seed"]), r["regime"], int(r["step"])) for r in rows}, expected)
            for r in rows:
                value = float(r["error"])
                self.assertTrue(np.isfinite(value) and value >= 0)
                self.assertAlmostEqual(value, float(r["mean_term"])+float(r["covariance_term"]))

    def test_tables(self):
        rows = load("summary")
        self.assertEqual(len(rows), 5)
        for row in rows:
            x, y = paired(row["study"], row["regime"], int(row["n"]))
            for key, value in summarize(x, y).items():
                self.assertAlmostEqual(float(row[key]), value)
        derived = list(latent_summary("draft_ffhq", [41])) + list(latent_summary("ffhq", [41, 42, 43]))
        for row, expected in zip(load("latent_summary"), derived, strict=True):
            for key, value in expected.items():
                if isinstance(value, str):
                    self.assertEqual(row[key], value)
                else:
                    self.assertAlmostEqual(float(row[key]), value)
