"""experiments/locked_pairs_map/run.py: the rule, and the look with invented children. The real locked children are not read here."""
import importlib.util
import json
import os

import numpy as np
import pytest

from conftest import AGENTS

pytest.importorskip("sklearn")
spec = importlib.util.spec_from_file_location("locked_pairs_map", os.path.join(AGENTS, "experiments", "locked_pairs_map", "run.py"))
x = importlib.util.module_from_spec(spec)
spec.loader.exec_module(x)


def test_the_rule():
    assert x.verdict(0.85, 20, 2, 0.001) == "confirmed" and x.verdict(0.84, 20, 2, 0.001) == "partly"
    assert x.verdict(0.95, 14, 6, 0.1) == "not confirmed" and x.verdict(0.95, 2, 20, 0.001) == "not confirmed"
    a, b, child = np.ones(8, bool), np.zeros(8, bool), np.repeat(np.arange(4), 2)
    assert x.sign_test(a, b, child) == (4, 0, 0.125) and x.sign_test(a, a, child) == (0, 0, 1.0)


def test_the_look_works_once(monkeypatch, tmp_path, capsys):
    asked = []

    def invented(raw, kids):
        asked.append(len(kids))
        rng, task = np.random.default_rng(len(kids)), np.tile([1, 2, 3, 4, 5, 6, 7, 2], len(kids))
        child, rec = np.repeat(np.arange(len(kids)), 8), np.repeat(np.arange(8 * len(kids)), 4)
        centre = np.random.default_rng(1).normal(size=(8, 243))
        person = rng.normal(size=(len(kids), 243))
        return (3 * centre[task] + person[child])[rec] + 0.3 * rng.normal(size=(len(rec), 243)), rec, child, task
    log = tmp_path / "log.md"
    log.write_text("# Looks\n\n## Look 6\n")
    monkeypatch.setattr(x, "recordings", invented)
    monkeypatch.setattr(x, "LOG", str(log))
    monkeypatch.setattr(x, "OUT", str(tmp_path / "result.json"))
    x.look("raw.csv")
    assert asked == [54, 27] and "## Look 7" in log.read_text() and "of 216" in log.read_text()
    kept = json.loads((tmp_path / "result.json").read_text())
    assert all(len(v) == 27 for m in kept["right_of_8_per_child_by_node_and_by_group"].values() for v in m) and "By the rule" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="only once"):
        x.look("raw.csv")
    assert asked == [54, 27]


def test_the_real_log_still_has_six_looks_or_the_seventh_with_its_result():
    with open(x.LOG, encoding="utf-8") as f:
        assert ("## Look 7" in f.read()) == os.path.exists(x.OUT)
