import json
import tempfile
import unittest
from pathlib import Path

from training_log import save_metrics


class TrainingLogTests(unittest.TestCase):
    def test_nested_output(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder, "plots", "curve.png")
            path = save_metrics(output, [(1, .5, .1), (2, .6, .2)], seed=43, steps=2)
            data = json.loads(path.read_text())
            self.assertEqual(data["settings"]["seed"], 43)
            self.assertEqual(data["history"][-1]["test_accuracy"], .2)
            self.assertEqual(path.name, "curve.png.json")

    def test_rejects_incomplete_or_nonfinite_series(self):
        for rows in ([], [(1, 0, 0)], [(2, float("nan"), 0)]):
            with self.assertRaises(ValueError):
                save_metrics("invalid.png", rows, steps=2)
