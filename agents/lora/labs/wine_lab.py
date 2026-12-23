"""wine_lab: the SOM toolkit for the wine data (178 wines of three grape varieties, 13 chemical measurements).

The functions are those of som_lab.py (in the same folder); only the data and the default
settings differ. Baseline: seed 7, 7 x 6 grid, 8,000 steps.

    from wine_lab import load_wine, train_som, train_many, evaluate, evaluate_many
    X, Xz, y = load_wine()
    W, info = train_som(Xz, seed=7)
    print(evaluate(Xz, W, y, 7, 6))
"""
import csv
import os

import numpy as np

import som_lab
from som_lab import (distances, evaluate, evaluate_many, purity, quantisation_error,  # noqa: F401
                     schedule, topographic_error)

DEFAULTS = dict(rows=7, cols=6, steps=8000, alpha=(0.4, 0.02), sigma=(3.0, 0.6), seed=7)


def load_wine(path=None):
    """(X as measured, Xz z-scored column by column, y the variety). X: 178 x 13."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = path or next(p for p in ("wine.csv", os.path.join(here, "wine.csv"),
                                    os.path.join(here, "..", "..", "data", "wine.csv")) if os.path.exists(p))
    with open(path, newline="") as f:
        rows = list(csv.reader(f))[1:]
    X = np.array([[float(v) for v in r[:-1]] for r in rows])
    sd = X.std(axis=0)
    return X, (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1), np.array([r[-1] for r in rows])


def train_som(X, **settings):
    """One map. settings: rows, cols, steps, alpha, sigma, seed, init, init_scale, record_every."""
    return som_lab.train_som(X, **{**DEFAULTS, **settings})


def train_many(X, seeds, **settings):
    """One map per seed, in parallel: weights of shape (n_seeds, rows*cols, n_features)."""
    return som_lab.train_many(X, seeds, **{**{k: v for k, v in DEFAULTS.items() if k != "seed"}, **settings})
