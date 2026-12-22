"""The movement eval set: well formed, and its cheaper answers can be recomputed."""
import json
import os

import numpy as np
import pytest

import movement_lab as lab
import som_core
from step5_agent import MAX_FILE_OUTPUT
from tasks import list_tasks, load_task

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "..", "evals", "movement_v1.json"), encoding="utf-8") as f:
    SET = json.load(f)
BEST = {i["id"]: i["best"] for i in SET["items"]}


def test_well_formed():
    assert SET["task"] == "movement" and len(BEST) == len(SET["items"]) == 12
    for i in SET["items"]:
        assert i["best"] in i["accept"] and i["facts"] and i["hypothesis"].endswith(".")
    assert max(list(BEST.values()).count(v) for v in set(BEST.values())) <= 6      # no answer is right half the time


@pytest.mark.skipif(som_core.lib() is None, reason="needs the compiled loop")
def test_answers_on_seeds_that_were_not_used():
    s = (77, 78)
    r = {n: lab.score(lab.METHODS[n], seeds=s, jobs=2) for n in ("robust_map", "robust_links", "kmeans_7")}
    assert r["robust_map"]["mean"] < r["kmeans_7"]["mean"] + 0.02 and BEST["map_beats_kmeans"] == "REJECTED"
    assert r["robust_links"]["mean"] > r["robust_map"]["mean"] + 0.02 and BEST["links_gain"] == "SUPPORTED"
    X, y, child = lab.load("rqa")                          # nearest neighbour with the true tasks
    ok = []
    for te in lab.folds(child, 77):
        tr = np.setdiff1d(np.arange(len(y)), te)
        A, B = lab.standardize(X[tr], X[te])
        ok.append(y[tr][lab.dist(B, A).argmin(1)] == y[te])
    assert np.concatenate(ok).mean() > 0.8 and BEST["rqa_knows_nothing"] == "REJECTED"


def test_score_is_the_same_with_several_processes():
    a, b = (lab.score(lab.kmeans_7, sets=("spectr", "rqa"), seeds=(5,), jobs=j) for j in (1, 3))
    assert a == b


def test_the_agent_can_read_every_lab_module_whole():
    for name in list_tasks():
        for f in load_task(name).files:
            if f.endswith(".py"):
                assert os.path.getsize(f) < MAX_FILE_OUTPUT, f
