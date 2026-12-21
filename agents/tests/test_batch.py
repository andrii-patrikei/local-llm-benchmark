import csv
import json
import os
import subprocess
import sys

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
