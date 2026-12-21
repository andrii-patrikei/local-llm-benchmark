"""step9_checker_test.py: collecting real verdicts and scoring, without any model."""
import csv
import json
import os

import step9_checker_test as s9


def write_batch(root, name, queue, rows):
    d = root / name
    d.mkdir(parents=True)
    (d / "summary.md").write_text(f"# Batch\n\nQueue: `{queue}`. 2 ideas\n")
    with open(d / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["idea", "mode", "hypothesis", "verdict"])
        w.writeheader()
        w.writerows(rows)


def test_collect_scores_and_compare(tmp_path):
    q = tmp_path / "ideas" / "nemochonk_1" / "queue.json"
    q.parent.mkdir(parents=True)
    q.write_text(json.dumps([{"hypothesis": "A", "prediction": "pa", "why": "w"},
                             {"hypothesis": "B", "prediction": "pb", "source": "qwen_fast_x"}]))
    write_batch(tmp_path / "batch", "b1", str(q), [
        {"idea": 1, "mode": "nolib", "hypothesis": "A", "verdict": "REJECTED"},
        {"idea": 2, "mode": "nolib", "hypothesis": "B", "verdict": "SUPPORTED"},
        {"idea": 2, "mode": "lib", "hypothesis": "B", "verdict": "REJECTED"},
        {"idea": 3, "mode": "nolib", "hypothesis": "C", "verdict": "RUN_FAILED"}])
    write_batch(tmp_path / "batch", "b2", "gone.json", [
        {"idea": 1, "mode": "nolib", "hypothesis": "A", "verdict": "PARTLY_SUPPORTED"}])
    ideas = {i["hypothesis"]: i for i in s9.collect(str(tmp_path / "batch"))}
    assert set(ideas) == {"A", "B"}
    assert ideas["A"]["family"] == "NemoChonk" and ideas["A"]["prediction"] == "pa"
    assert ideas["B"]["family"] == "Qwen" and ideas["B"]["verdict"] == "SUPPORTED"
    assert not ideas["A"]["agreed"] and ideas["B"]["agreed"]

    rows = [{"hypothesis": "A", "verdict": "REJECTED", "predicted": "REJECTED", "confidence": 0.8, "family": "x", "agreed": True},
            {"hypothesis": "B", "verdict": "SUPPORTED", "predicted": "PARTLY_SUPPORTED", "confidence": 0.9, "family": "y", "agreed": True},
            {"hypothesis": "C", "verdict": "REJECTED", "predicted": None, "confidence": None, "family": "y", "agreed": True}]
    s = s9.score(rows)
    assert (s["exact"], s["direction"], s["baseline"], s["failed"]) == (1, 2, 2, 1)
    for name, rs in (("one", rows), ("two", [dict(r, predicted="REJECTED") for r in rows])):
        d = tmp_path / name
        d.mkdir()
        (d / "predictions.jsonl").write_text("\n".join(json.dumps(r) for r in rs))
    text = s9.compare([str(tmp_path / "one"), str(tmp_path / "two")])
    assert "| one | 1/3 | 2/3 |" in text and "| two | 2/3 | 2/3 |" in text
    assert "every checker got wrong: 1 of 3" in text
    assert "Checker test" in s9.summary(rows, {"tag": "t", "checker": "c", "model": "m",
                                               "thinking": "off", "date": "d"})
