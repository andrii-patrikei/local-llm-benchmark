"""The movement lab: same maps as the R code, and a scorer that cannot be fooled."""
import os
import sys

import numpy as np
import pytest

import movement_lab as lab
import som_core

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
import movement_reading as mr  # noqa: E402

needs_core = pytest.mark.skipif(som_core.lib() is None, reason="needs the compiled loop")


def test_r_random_numbers():
    """R 4: set.seed(42); runif(3)   and   set.seed(42); sample(10) - 1"""
    assert np.allclose(lab.RRandom(42).runif(3), [0.914806, 0.9370754, 0.2861395], atol=1e-6)
    assert [x + 1 for x in lab.RRandom(42).shuffled(10)] == [1, 5, 10, 8, 2, 4, 6, 9, 7, 3]


def test_no_child_is_on_both_sides():
    dev, locked = (set(lab.load("rqa", mr.FILES[p])[2]) for p in ("dev", "locked"))
    assert len(dev) == 54 and len(locked) == 27 and not dev & locked
    _, y, child = lab.load("mix")
    parts = lab.folds(child, seed=4)
    assert sorted(np.concatenate(parts)) == list(range(len(y)))
    assert not any(set(child[a]) & set(child[b]) for i, a in enumerate(parts) for b in parts[:i])


@needs_core
@pytest.mark.parametrize("name", lab.SETS)
def test_same_groups_as_the_r_code(name):
    """648 predictions of movement_classification_v2026 (l1_huber:article, seed 101), one by one."""
    X, y, child = mr.whole(name)
    pred = np.zeros(len(y), int)
    for te in lab.folds(child, 101):
        tr = np.setdiff1d(np.arange(len(y)), te)
        g, h = lab.robust_map(*lab.standardize(X[tr], X[te]), 101)
        pred[te] = lab.name_groups(g, y[tr])[h]
    with np.load(os.path.join(HERE, "data", "robust_map_R_seed101.npz")) as ref:
        assert np.array_equal(pred, ref[name])


@needs_core
def test_numpy_loop_gives_the_same_map(monkeypatch):
    Z, _ = lab.standardize(*[lab.load("spectr")[0]] * 2)
    fast = [lab.train_map(Z, 3, robust=r, passes=4) for r in (True, False)]
    monkeypatch.setenv("SOM_CORE", "off")
    slow = [lab.train_map(Z, 3, robust=r, passes=4) for r in (True, False)]
    assert all(np.allclose(a, b, atol=1e-10) for a, b in zip(fast, slow))


def test_pam_on_a_clear_example():
    x = np.array([0, 1, 2, 10, 11, 12, 30, 31.0])[:, None]
    lab_ = lab.pam(np.abs(x - x.T), 3)
    assert [len(set(lab_[s])) for s in (slice(0, 3), slice(3, 6), slice(6, 8))] == [1, 1, 1] and len(set(lab_)) == 3


def test_scorer_rules():
    y = np.array([1, 1, 2, 2])
    assert lab.hits([0, 0, 1, 1], [1, 0, 3], y, np.array([2, 1, 1])).tolist() == [True, True, False]   # group 3: no training rows
    with pytest.raises(ValueError):
        lab.hits(range(8), [0], np.arange(8) % 7 + 1, np.array([1]))          # 8 groups
    with pytest.raises(ValueError):
        lab.hits([0, 0], [0], y, np.array([1]))                               # a row is missing


def test_reading_through_links_beats_the_prototypes():
    r = [lab.score(f, sets=("autocorr",), seeds=(1,))["mean"] for f in (lab.robust_map, lab.robust_links)]
    assert r[1] > r[0]


def test_every_child_compared_with_itself_gives_better_groups():
    """experiments/child_zscore.py: no label is used, and it still works when recordings are missing."""
    from experiments import child_zscore as cz
    ok = {scale: cz.job(("dev", scale, "kmeans_7", "autocorr", 1))[1] for scale in cz.SCALES}
    assert ok["own"].mean() > ok["all"].mean() + 0.08
    few = cz.missing((6, "kmeans_7", "autocorr", 1))[1]
    assert len(few) == 54 * 6 and few.mean() > ok["all"].mean()
    A, y = np.vstack([np.eye(3) * 4 + d for d in np.random.default_rng(0).normal(0, .3, (20, 3, 3))]), np.tile([1, 2, 3], 20)
    assert (cz.lda(A, A, y) == y).all()
