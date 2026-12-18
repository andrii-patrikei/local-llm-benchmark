"""The test sets are well formed, and the scoring counts correctly."""
import glob
import json
import os
import subprocess
import sys

from conftest import AGENTS

sys.path.insert(0, os.path.join(AGENTS, "evals"))
import run_eval            # noqa: E402
import run_reviewer_eval   # noqa: E402

VERDICTS = {"SUPPORTED", "PARTLY_SUPPORTED", "REJECTED", "INCONCLUSIVE"}


def test_hypothesis_sets_are_well_formed():
    sets = ["hypotheses_v1.json", "fractals_v1.json"]
    for name in sets:
        s = json.load(open(os.path.join(AGENTS, "evals", name)))
        assert s["task"] in ("som_iris", "fractals")
        ids = [i["id"] for i in s["items"]]
        assert len(ids) == len(set(ids)) >= 10, name
        for i in s["items"]:
            assert i["best"] in i["accept"] and set(i["accept"]) <= VERDICTS
            assert i["hypothesis"] and i["facts"]


def test_eval_scoring():
    item = {"id": "x", "best": "PARTLY_SUPPORTED", "accept": ["PARTLY_SUPPORTED", "REJECTED"]}
    rec = {"result": {"verdict": "REJECTED"}, "first_verdict": {"verdict": "SUPPORTED"},
           "summary": {"review_status": "CORRECTIONS", "corrected": True}}
    r = run_eval.score(item, rec, 1, "")
    assert (r["correct_first"], r["correct_final"], r["best_final"]) == (0, 1, 0)
    r = run_eval.score(item, None, 1, "", "timeout")
    assert r["correct_final"] == 0 and r["error"] == "timeout"


def test_reviewer_cases_exist_and_are_real():
    cases = sorted(glob.glob(os.path.join(AGENTS, "evals", "reviewer_cases", "*", "case.json")))
    assert len(cases) >= 8
    for f in cases:
        c = json.load(open(f))
        d = os.path.dirname(f)
        assert c["clean"] != c["planted"] and c["keywords"] and c["mistake"]
        outs = glob.glob(os.path.join(d, "scripts", "step*_output.txt"))
        assert outs and all("exit code: 0" in open(o).read() for o in outs)


def test_reviewer_scoring():
    case = {"keywords": ["total", "per seed"]}
    major = {"issues": [{"severity": "major", "problem": "13 is the total", "claim": "", "evidence": ""}]}
    minor = {"issues": [{"severity": "minor", "problem": "wording"}]}
    other = {"issues": [{"severity": "major", "problem": "something else", "claim": "", "evidence": ""}]}
    assert run_reviewer_eval.score_review(case, "planted", major)["right_issue"] == 1
    assert run_reviewer_eval.score_review(case, "planted", other)["caught"] == 1
    assert run_reviewer_eval.score_review(case, "planted", other)["right_issue"] == 0
    assert run_reviewer_eval.score_review(case, "planted", minor)["caught"] == 0
    assert run_reviewer_eval.score_review(case, "clean", major)["false_alarm"] == 1
    assert run_reviewer_eval.score_review(case, "clean", minor)["false_alarm"] == 0


def test_step2_dry_run(tmp_path):
    p = subprocess.run([sys.executable, os.path.join(AGENTS, "step2_one_hypothesis.py"),
                        "--dry-run", "--runs-dir", str(tmp_path)],
                       cwd=AGENTS, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "VERDICT: SUPPORTED" in p.stdout


def test_step5_dry_run(tmp_path):
    p = subprocess.run([sys.executable, os.path.join(AGENTS, "step5_agent.py"),
                        "--dry-run", "--runs-dir", str(tmp_path)],
                       cwd=AGENTS, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "VERDICT: SUPPORTED" in p.stdout and "REVIEW: OK" in p.stdout
