import json
import os

import step6_compare as c6

GOOD = {"ok": True, "testable": True, "new": True, "consistent": True, "specific": 2,
        "interest": 2, "predicted_verdict": "SUPPORTED", "confidence": 0.5}


def write_run(folder, hyps):
    os.makedirs(folder)
    with open(os.path.join(folder, "ideas.jsonl"), "w") as f:
        for h in hyps:
            f.write(json.dumps({"hypothesis": h, "prediction": "p", "role": "r", "dup_of": None,
                                "near_tested": "", "check": GOOD}) + "\n")


def test_own_angles_overlap_and_merged_queue(tmp_path):
    a, b = str(tmp_path / "qwen_20261220"), str(tmp_path / "bolt_20261220")
    write_run(a, ["Unused nodes sit on the map corners across ten seeds",
                  "Final sigma 1.0 lowers topographic error over ten seeds"])
    write_run(b, ["Final sigma 1.0 lowers topographic error across ten seeds",
                  "Raw unscaled features let sepal length dominate the map layout"])
    runs = [c6.load_run(a), c6.load_run(b)]
    how, own, pair = c6.compare(runs)
    assert how == "word overlap"
    own_b = [i["hypothesis"] for i in runs[1][1] if i["own_angle"]]
    assert own_b == ["Raw unscaled features let sepal length dominate the map layout"]
    assert pair[0][1] == 0.5 and pair[1][0] == 0.5
    text = c6.report(runs, how, own, pair)
    assert "Own angles of bolt_20261220" in text and "sepal length" in text
    q = c6.merged_queue(runs)
    assert len(q) == 3 and {x["source"] for x in q} == {"qwen_20261220", "bolt_20261220"}


def test_rows_without_a_hypothesis_are_skipped(tmp_path):
    a = str(tmp_path / "r")
    write_run(a, ["One real idea about grids"])
    with open(os.path.join(a, "ideas.jsonl"), "a") as f:
        f.write(json.dumps({"role": "broken", "error": "no usable answer"}) + "\n")
    assert [i["hypothesis"] for i in c6.load_run(a)[1]] == ["One real idea about grids"]


def test_queue_dedup_threshold_and_own_only(tmp_path):
    a, b = str(tmp_path / "qwen_x"), str(tmp_path / "bolt_x")
    write_run(a, ["Unused nodes sit on the map corners across ten seeds",
                  "Final sigma 1.0 lowers topographic error over ten seeds"])
    write_run(b, ["Final sigma 1.0 lowers topographic error across ten seeds",
                  "Raw unscaled features let sepal length dominate the map layout"])
    runs = [c6.load_run(a), c6.load_run(b)]
    c6.compare(runs)

    class FakeEmb:                     # every pair looks 0.7 alike, like real embeddings
        def embed_docs(self, docs):
            import numpy as np
            n = len(docs)
            v = np.full((n, n), 0.7) + 0.3 * np.eye(n)
            return np.linalg.cholesky(v)
    assert len(c6.merged_queue(runs, embedder=FakeEmb())) == 4       # 0.7 < 0.90: all kept
    own = c6.merged_queue(runs, own_only=True)
    assert [x["hypothesis"] for x in own] == [
        "Unused nodes sit on the map corners across ten seeds",
        "Raw unscaled features let sepal length dominate the map layout"]
