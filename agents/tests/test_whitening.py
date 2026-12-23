"""Whitening: the features must not repeat each other afterwards, and the test rows must not be looked at."""
import numpy as np

from experiments.whitening import whiten


def test_no_correlations_are_left():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4000, 3))
    a = 0.4 * np.column_stack([x[:, 0], x[:, 0] + 0.5 * x[:, 1], x[:, 2] - x[:, 0]])        # they repeat each other
    assert abs(np.corrcoef(a.T)[0, 1]) > 0.8
    z, _ = whiten(a, a, floor=0)
    assert np.allclose(np.cov(z.T), np.eye(3), atol=1e-6)


def test_learned_from_the_training_rows_only():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(200, 5)), rng.normal(size=(50, 5))
    alone = np.vstack([whiten(a, b[k:k + 1])[1] for k in range(len(b))])
    assert np.allclose(whiten(a, b)[1], alone)                       # a test row does not depend on the others
