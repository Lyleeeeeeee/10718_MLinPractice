"""Checks that the report's pilot, power and temporal-shift reference results agree with the code."""
import csv
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


class PilotContracts(unittest.TestCase):
    def test_pilot_table_reproduces_from_ratings(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, "-B", str(ROOT / "pilot/analyze_responses.py"),
                            "--ratings", str(ROOT / "pilot/pilot_ratings.csv"), "--output", tmp],
                           check=True, capture_output=True)
            self.assertEqual(read(pathlib.Path(tmp) / "pilot_results.csv"), read(ROOT / "results/pilot_results.csv"))

    def test_pilot_headline_numbers(self):
        table = {row["group"]: row for row in read(ROOT / "results/pilot_results.csv")}
        self.assertEqual((table["WikiFlow list"]["surged"], table["WikiFlow list"]["useful_catches"]), ("29", "19"))
        self.assertEqual((table["Volume list"]["surged"], table["Volume list"]["useful_catches"]), ("17", "8"))

    def test_ratings_hold_no_rater_information(self):
        with (ROOT / "pilot/pilot_ratings.csv").open() as stream:
            header = next(csv.reader(stream))
        self.assertEqual(header, ["survey", "position", "title", "source", "surged", "answer", "need", "substantial", "interest"])


class BacktestListContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "pilot"))
        from power_simulation import list_surges
        cls.surges = list_surges()

    def test_power_inputs_match_backtest(self):
        self.assertEqual(self.surges.shape, (26, 2))
        self.assertEqual(tuple(int(v) for v in self.surges.sum(axis=0)), (230, 136))

    def test_temporal_shift_reference_uses_the_same_backtest(self):
        rows = read(ROOT / "results/temporal_shift_cutoff_sweep.csv")
        self.assertEqual([int(r["train_months"]) for r in rows], list(range(2, 12)))
        self.assertTrue(all(int(r["expanding_hits"]) == int(self.surges[:, 0].sum()) for r in rows))

    def test_planned_trial_has_80_percent_power(self):
        planned = [r for r in read(ROOT / "results/power_simulation_final.csv")
                   if r["scenario"] == "pilot q by list" and r["months"] == "3"
                   and float(r["monthly_dropout"]) == 0.1 and r["volunteers_per_arm"] == "10"]
        self.assertEqual(len(planned), 1)
        self.assertGreaterEqual(float(planned[0]["power"]), 0.8)


if __name__ == "__main__":
    unittest.main()
