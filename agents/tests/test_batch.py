import csv
import json
import os
import subprocess
import sys

import step5b_batch as b

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_batch(tmp_path, *extra):
    q = tmp_path / "queue.json"
    q.write_text(json.dumps([
        {"hypothesis": "Training 3x longer lowers QE", "prediction": "p", "checker_predicts": "SUPPORTED"},
        {"hypothesis": "A 10x10 grid lowers TE", "prediction": "p", "checker_predicts": "REJECTED"}]))
    p = subprocess.run([sys.executable, os.path.join(HERE, "step5b_batch.py"), "--queue", str(q),
                        "--modes", "nolib", "--dry-run", "--out", str(tmp_path / "b"), *extra],
                       capture_output=True, text=True, cwd=HERE, timeout=600)
    assert p.returncode == 0, p.stderr
    out = tmp_path / "b" / os.listdir(tmp_path / "b")[0]
    return list(csv.DictReader(open(out / "results.csv"))), (out / "summary.md").read_text()


def test_batch_table_and_surprise(tmp_path):
    rows, summary = run_batch(tmp_path)
    assert [r["verdict"] for r in rows] == ["SUPPORTED", "SUPPORTED"]
    assert all(r["folder"] for r in rows)
    assert "checker surprised" in summary and "1/2" in summary


def test_failed_run_is_recorded_not_fatal(tmp_path):
    rows, summary = run_batch(tmp_path, "--max-steps", "not-a-number")
    assert [r["verdict"] for r in rows] == ["RUN_FAILED", "RUN_FAILED"]
    assert "| nolib | 2 | 2 |" in summary


def test_several_runs_at_once_do_not_mix(tmp_path, monkeypatch):
    """--jobs 3: every run has its own folder and its own row, in the order of the queue."""
    ideas = [{"hypothesis": f"idea number {i}", "checker_predicts": "REJECTED"} for i in range(1, 6)]
    q = tmp_path / "queue.json"
    q.write_text(json.dumps(ideas))
    monkeypatch.setattr(sys, "argv", ["step5b_batch.py", "--queue", str(q), "--modes", "nolib", "--jobs", "3",
                                      "--out", str(tmp_path / "b"), "--dry-run", "--sandbox", "none"])
    b.main()
    folder = next((tmp_path / "b").iterdir())
    with open(folder / "results.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["hypothesis"] for r in rows] == [i["hypothesis"] for i in ideas]
    assert len({r["folder"] for r in rows}) == 5 and all(r["verdict"] == "SUPPORTED" for r in rows)
    assert all((folder / r["folder"] / "record.json").exists() for r in rows)
