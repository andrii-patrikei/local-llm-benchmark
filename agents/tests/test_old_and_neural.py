"""experiments/old_and_neural/run.py with invented signals: every task has its own rhythm, every child its own strength."""
import importlib.util
import os

import numpy as np
import pytest

from conftest import AGENTS

pytest.importorskip("sklearn")
spec = importlib.util.spec_from_file_location("old_and_neural", os.path.join(AGENTS, "experiments", "old_and_neural", "run.py"))
x = importlib.util.module_from_spec(spec)
spec.loader.exec_module(x)


def invented(kids=9):
    rng, signals, child, task = np.random.default_rng(0), [], [], []
    for k in range(kids):
        strength = rng.uniform(0.5, 2)
        for a in (1, 2, 3, 4, 5, 6, 7, 2):
            t = np.arange(1400)[:, None] / 100
            signals.append(strength * np.sin(2 * np.pi * (0.8 * a * t + rng.random(6))) * (1 + np.arange(6) % a) + 0.3 * rng.normal(size=(1400, 6)))
            child.append(k)
            task.append(a)
    return signals, np.array(child), np.array(task)


def test_spectra_and_looks_are_those_of_the_pairs_map(tmp_path):
    signals, child, task = invented(2)
    raw = tmp_path / "raw.csv"
    with open(raw, "w") as f:
        f.write(",".join(["student_id", "activity_id", *x.pm.CHANNELS]) + "\n")
        for i, s in enumerate(signals):
            f.writelines(f"{child[i]},{i % 8 + 1}," + ",".join(map(repr, map(float, r))) + "\n" for r in s)
    Q, rec, c, _ = x.pm.recordings(raw, ["0", "1"])
    w, r = x.looks(signals)
    assert np.allclose(x.spectra(w), Q) and (r == rec).all() and (c == child).all()


def test_rca_makes_the_scatter_inside_the_recordings_round():
    rng = np.random.default_rng(1)
    rec = np.repeat(np.arange(200), 10)
    A0 = rng.normal(size=(200, 4))
    L = A0[rec] + rng.normal(size=(2000, 4)) @ np.diag([5, 1, 1, 0.5])
    A = x.means(L, rec)
    Z = (L - A[rec]) @ x.rca(A, L, rec)
    s = Z.std(0)
    assert s.max() / s.min() < 2.2 and (L - A[rec]).std(0).max() / (L - A[rec]).std(0).min() > 8


def test_the_whole_way_and_the_rule():
    signals, child, y = invented()
    nets = importlib.util.find_spec("torch") is not None
    total = x.run(signals, child, y, nets, parts=3, starts=1, steps=(5, 20))
    assert len(total) == 4 + 16 * nets and all((v >= 0).all() and (v <= 1 + 1e-9).all() for v in total.values())
    assert total["pairs map"][0].mean() > 0.8
    text, v = x.report(total, child, ("RCA", "network") if nets else ("RCA",))
    assert "By the rule" in text and v in ("survives", "does not survive", "not decided, a family is missing")


def test_verdict():
    child = np.repeat(np.arange(54), 8)
    full, weak = np.ones((3, 432)), np.zeros((3, 432))
    assert x.report({"usual map, distance": weak, "pairs map": full, "RCA, walks": weak, "network, a": weak}, child)[1] == "survives"
    assert x.report({"usual map, distance": weak, "pairs map": full, "RCA, walks": weak, "network, a": full, "network, b": weak}, child)[1] == "does not survive"
