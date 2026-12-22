"""The harder eval set: well formed, and its answers can be recomputed."""
import json
import os

import numpy as np
import pytest

import som_core
from som_lab import evaluate_many, load_iris, train_many

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "..", "evals", "hypotheses_v2.json"), encoding="utf-8") as f:
    SET = json.load(f)
ITEMS = {i["id"]: i for i in SET["items"]}
XR, XZ, Y = load_iris()


def test_well_formed():
    assert SET["task"] == "som_iris" and len(ITEMS) == len(SET["items"]) == 24
    for i in SET["items"]:
        assert i["best"] in i["accept"] and i["facts"] and i["hypothesis"].endswith(".")
    share = [i["best"] for i in SET["items"]].count("REJECTED") / 24
    assert share < 0.5                       # "always REJECTED" must not be a good answer


def test_a_quick_look_is_a_trap():
    w = [i["wrong_with"] for i in SET["items"] if "wrong_with" in i]
    assert sum(x["5 seeds"] for x in w) > 4 and sum(x["200 seeds"] for x in w) < 1


@pytest.mark.skipif(som_core.lib() is None, reason="needs the compiled lab")
def test_answers_can_be_recomputed_on_other_seeds():
    seeds = range(3000, 3400)

    def m(rows=8, cols=5, X=XZ, **kw):
        return evaluate_many(X, train_many(X, seeds, rows=rows, cols=cols, **kw), Y, rows, cols)
    B, long, raw, side = m(), m(20, 2), m(X=XR), m(5, 8)
    assert m(10, 4)["te"].mean() < B["te"].mean() and ITEMS["te_10x4"]["best"] == "SUPPORTED"
    assert m(alpha=(0.7, 0.01))["qe"].mean() < B["qe"].mean() and ITEMS["qe_alpha0_07"]["best"] == "REJECTED"
    assert long["qe"].mean() < B["qe"].mean() and long["te"].mean() > B["te"].mean()
    assert ITEMS["long_grid"]["best"] == "PARTLY_SUPPORTED"
    assert raw["purity"].mean() > B["purity"].mean() and ITEMS["raw_cm"]["best"] == "SUPPORTED"
    assert np.array_equal(side["qe"], B["qe"]) and ITEMS["transpose"]["best"] == "REJECTED"
