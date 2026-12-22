"""The compiled loops must give exactly the numbers of the NumPy loops."""
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

import som_core
from som_lab import evaluate, evaluate_many, load_iris, train_many, train_som

_, XZ, Y = load_iris()
needs_core = pytest.mark.skipif(som_core.lib() is None, reason="no compiler here")


def both(monkeypatch, X, **kw):
    fast = train_som(X, **kw)
    monkeypatch.setenv("SOM_CORE", "off")
    slow = train_som(X, **kw)
    monkeypatch.delenv("SOM_CORE")
    return fast, slow


@needs_core
@pytest.mark.parametrize("kw", [
    {}, {"seed": 7, "rows": 10, "cols": 10}, {"steps": 20_000}, {"steps": 1}, {"sigma": (3.0, 0.25)},
    {"alpha": (0.1, 0.01), "rows": 4, "cols": 4}, {"init": "uniform"}, {"init": "pca", "steps": 3000},
    {"alpha": (0.02, 0.02), "sigma": (1.0, 1.0), "steps": 2000}, {"rows": 1, "cols": 12}])
def test_same_bits_on_iris(monkeypatch, kw):
    (W, a), (V, b) = both(monkeypatch, XZ, **kw)
    assert np.array_equal(W, V)
    assert np.array_equal(a["bmus"], b["bmus"])


@needs_core
@pytest.mark.parametrize("p", [1, 2, 7, 8, 9, 13, 16, 30, 64, 100])
def test_same_bits_for_any_number_of_features(monkeypatch, p):
    """NumPy adds a row differently from 8 features on; the C code must follow."""
    X = np.random.default_rng(p).normal(size=(90, p))
    (W, _), (V, _) = both(monkeypatch, X, steps=1500, seed=p)
    assert np.array_equal(W, V)


@needs_core
def test_qe_trace_is_the_same(monkeypatch):
    (_, a), (_, b) = both(monkeypatch, XZ, steps=5500, record_every=1000)
    assert a["qe_trace"] == b["qe_trace"] and [t for t, _ in a["qe_trace"]] == [1000, 2000, 3000, 4000, 5000]


@needs_core
def test_going_on_from_a_finished_map(monkeypatch):
    W0, _ = train_som(XZ, seed=3)
    keep = W0.copy()
    (W, _), (V, _) = both(monkeypatch, XZ[50:], init=W0, alpha=(0.05, 0.05), sigma=(0.7, 0.7), steps=2000, seed=9)
    assert np.array_equal(W, V)
    assert np.array_equal(W0, keep)              # the finished map itself is not changed


def test_train_many_equals_one_by_one():
    Ws = train_many(XZ, seeds=[0, 5, 9], steps=2000)
    assert Ws.shape == (3, 40, 4)
    for W, s in zip(Ws, (0, 5, 9)):
        assert np.array_equal(W, train_som(XZ, seed=s, steps=2000)[0])
    m = evaluate_many(XZ, Ws, Y, 8, 5)
    assert m["qe"][1] == evaluate(XZ, Ws[1], Y, 8, 5)["qe"] and len(m["purity"]) == 3


@needs_core
def test_run_folder_copy_works_without_the_source(tmp_path):
    """What the sandbox sees: the lab, the library and the data, no .c file and no compiler."""
    from tasks import load_task
    names = [os.path.basename(shutil.copy(f, tmp_path)) for f in load_task("som_iris").files]
    assert {"som_lab.py", "som_core.py", "libsom_core.so", "iris.csv"} == set(names)
    code = "import som_core, som_lab; print(som_core.library_path(build=False)); som_lab.train_som(som_lab.load_iris()[1])"
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True,
                         env={"PATH": "", "PYTHONPATH": str(tmp_path)})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == str(tmp_path / "libsom_core.so")
