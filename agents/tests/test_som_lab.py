"""som_lab must reproduce the benchmark exactly, and the init options must be fair."""
import numpy as np
import pytest

import som_lab
from som_lab import evaluate, load_iris, train_som

X, Xz, y = load_iris()


def test_benchmark_numbers():
    W, _ = train_som(Xz)
    m = evaluate(Xz, W, y, 8, 5)
    assert round(m["qe"], 4) == 0.3706
    assert round(m["te"], 4) == 0.0267
    assert m["nodes_used"] == 35 and m["nodes_total"] == 40
    assert round(m["purity"], 4) == 0.9667


def test_data_shape_and_scaling():
    assert X.shape == (150, 4) and Xz.shape == (150, 4)
    assert np.allclose(Xz.mean(axis=0), 0) and np.allclose(Xz.std(axis=0), 1)   # ddof=0
    assert sorted(set(y)) == ["setosa", "versicolor", "virginica"]


def test_default_init_is_data_rows():
    W, info = train_som(Xz, seed=3, steps=10)
    rng = np.random.default_rng(3)
    rows = rng.integers(0, 150, size=40)
    assert np.array_equal(info["W0"], Xz[rows])


@pytest.mark.parametrize("init", ["uniform", "normal", "pca"])
def test_sample_order_does_not_depend_on_init(init):
    _, a = train_som(Xz, seed=5, steps=500)
    _, b = train_som(Xz, seed=5, steps=500, init=init)
    assert np.array_equal(a["sample_idx"], b["sample_idx"])


def test_small_init_gives_the_same_map_up_to_a_mirror():
    """Found by the agent and checked by hand: with sigma starting at 3.0 the start
    does not matter. Same QE exactly, same weights after a grid flip."""
    Wd, _ = train_som(Xz, seed=1)
    Wu, _ = train_som(Xz, seed=1, init="uniform")
    assert evaluate(Xz, Wd, y, 8, 5)["qe"] == evaluate(Xz, Wu, y, 8, 5)["qe"]
    g, h = Wd.reshape(8, 5, 4), Wu.reshape(8, 5, 4)
    flips = [h, h[::-1], h[:, ::-1], h[::-1, ::-1]]
    assert min(np.abs(g - f).max() for f in flips) == 0.0


def test_init_options():
    for init in ("uniform", "normal", "pca"):
        W0 = som_lab.initial_weights(Xz, 8, 5, init, seed=0)
        assert W0.shape == (40, 4)
    u = som_lab.initial_weights(Xz, 8, 5, "uniform", seed=0, init_scale=0.05)
    assert np.abs(u).max() <= 0.05
    arr = np.ones((40, 4))
    assert np.array_equal(som_lab.initial_weights(Xz, 8, 5, arr, seed=0), arr)
    with pytest.raises(ValueError):
        som_lab.initial_weights(Xz, 8, 5, np.ones((3, 4)), seed=0)
    with pytest.raises(ValueError):
        train_som(Xz, init="zeros", steps=1)


def test_metrics_on_a_tiny_hand_example():
    """2 x 3 map, 4 points; answers worked out by hand."""
    W = np.array([[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1]], float)
    P = np.array([[0, 0], [2.1, 0], [0, 1], [1.4, 0.5]], float)
    d2 = som_lab.distances(P, W)
    # (1.4, 0.5) is equally far from node 1 (1,0) and node 4 (1,1): argmin takes the first
    assert np.argmin(d2, axis=1).tolist() == [0, 2, 3, 1]
    # QE = mean distance to the best node: 0, 0.1, 0, sqrt(0.16 + 0.25)
    assert abs(som_lab.quantisation_error(d2) - (0 + 0.1 + 0 + np.sqrt(0.41)) / 4) < 1e-12


def test_topographic_error_by_hand():
    """1 x 3 map with values 0, 5, 1 (node 2 holds 1). The point 0.4 has best node 0 and
    second best node 2, which is 2 columns away: not neighbours, so TE = 1. The point 4.9
    has best node 1 and second node 2, neighbours: TE = 0."""
    W = np.array([[0.0], [5.0], [1.0]])
    assert som_lab.topographic_error(som_lab.distances(np.array([[0.4]]), W), cols=3) == 1.0
    assert som_lab.topographic_error(som_lab.distances(np.array([[4.9]]), W), cols=3) == 0.0
    y = np.array(["a", "a", "b"])
    d2 = som_lab.distances(np.array([[0.0], [0.1], [4.9]]), W)
    assert som_lab.purity(d2, y) == 1.0
