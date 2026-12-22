import os

import pytest

from evals.compare import compare, sign_test

EVALS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "evals")


def test_sign_test():
    assert sign_test(5, 0) == pytest.approx(2 / 32) and sign_test(1, 1) == 1 and sign_test(0, 0) == 1


def test_compare_committed_runs():
    a, b = (os.path.join(EVALS, n) for n in ("som_iris_v1_20261218-104920", "som_iris_v1_20261218-130219_v60"))
    t = compare([a, b])
    assert "13 items in all runs" in t and "| som_iris_v1_20261218-104920 | 12 of 13 |" in t
    assert "| 1 / 0 | 1.00 |" in t and "setosa_corner" in t
