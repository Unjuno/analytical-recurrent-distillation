from experiments.phase05_dynamic_routing.experiment import data
from sklearn.model_selection import train_test_split
import numpy as np


def split(task, seed):
    x, y, n, c = data(task, seed)
    i, j = train_test_split(
        np.arange(n), test_size=0.2, stratify=y[:n], random_state=seed
    )
    return x, y, c, (i, j, np.arange(n, len(x)))
