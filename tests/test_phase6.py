import unittest, csv
from pathlib import Path
import numpy as np


class Replay(unittest.TestCase):
    def test_replay(self):
        for d in Path("evidence/replay").glob("phase*"):
            f = "symbolic.csv" if d.name.startswith("phase01") else "results.csv"

            def read(path):
                with path.open() as stream:
                    return list(csv.DictReader(stream))

            a, b = read(d / f), read(Path("experiments") / d.name / f)
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                for k in {
                    "task",
                    "seed",
                    "model",
                    "dim",
                    "method",
                    "accuracy",
                    "top1",
                    "agreement",
                    "match",
                    "experts",
                } & x.keys():
                    self.assertEqual(x[k], y[k])
        self.assertEqual(
            Path("experiments/pilot_digits/results.csv").read_text(),
            Path("evidence/replay/pilot_digits/run.log").read_text(),
        )

    def test_predictions(self):
        files = list(Path("evidence/p6").glob("*.npz"))
        self.assertEqual(len(files), 15)
        for path in files:
            with np.load(path) as r:
                for m in ("compose", "dict"):
                    np.testing.assert_array_equal(
                        r[m].argmax(1), r["sequence"].argmax(1)
                    )


if __name__ == "__main__":
    unittest.main()
