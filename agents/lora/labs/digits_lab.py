"""digits_lab: the SOM toolkit for handwritten digits (600 small images, 8 x 8 grey values, 60 of every digit).

The functions are those of som_lab.py (in the same folder); only the data and the default
settings differ. Baseline: seed 3, 10 x 8 grid, 15,000 steps.

    from digits_lab import load_digits, train_som, train_many, evaluate, evaluate_many
    X, Xz, y = load_digits()
    W, info = train_som(Xz, seed=3)
    print(evaluate(Xz, W, y, 10, 8))
"""
import csv
import os

import numpy as np

import som_lab
from som_lab import (distances, evaluate, evaluate_many, purity, quantisation_error,  # noqa: F401
                     schedule, topographic_error)

DEFAULTS = dict(rows=10, cols=8, steps=15000, alpha=(0.5, 0.01), sigma=(4.0, 0.7), seed=3)


def load_digits(path=None):
    """(X as measured, Xz z-scored column by column, y the digit). X: 600 x 64."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = path or next(p for p in ("digits.csv", os.path.join(here, "digits.csv"),
                                    os.path.join(here, "..", "..", "data", "digits.csv")) if os.path.exists(p))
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
