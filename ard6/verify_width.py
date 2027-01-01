"""Verify that the width comparison uses identical teachers and test examples."""
import sys
from pathlib import Path

import numpy as np


def verify(narrow, wide):
    for seed in range(301, 306):
        filename = f"digits-{seed}.npz"
        with np.load(narrow / filename) as a, np.load(wide / filename) as b:
            for key in ("y", "teacher", "shallow"):
                np.testing.assert_array_equal(a[key], b[key])


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
