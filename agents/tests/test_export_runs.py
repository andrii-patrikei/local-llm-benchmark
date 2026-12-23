"""tools/export_runs.py: evidence goes to git, private things do not."""
import json
import os
import subprocess
import sys

from conftest import AGENTS

sys.path.insert(0, os.path.join(AGENTS, "tools"))
import export_runs as ex  # noqa: E402


def make(root, path, text):
    p = root / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def test_export(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "results"
    rec = {"hypothesis": {"hypothesis": "h"}, "result": {"verdict": "REJECTED"}, "steps": ["long"], "summary": {"turns": 3},
           "coder": {"server": {"model_path": "/home/someone/.cache/x/Qwen.gguf", "build_info": "b13146", "n_ctx": 262144}}}
    for sub in ("20261220_agent_old", "01_nolib/20261222_agent_new"):      # before and after --jobs
        make(runs, f"batch/20261221-1/{sub}/record.json", json.dumps(rec))
        make(runs, f"batch/20261221-1/{sub}/scripts/step01.py", "print('/home/someone/LLMs')")
        make(runs, f"batch/20261221-1/{sub}/messages.json", "[]")
    make(runs, "batch/20261221-1/summary.md", "server http://100.99.1.2:8081/v1, version 100.5.1.2")
    make(runs, "ideas/q/ideas.jsonl", "a passage from a book")
    make(runs, "ideas/q/summary.md", "x" * 200_000)
    make(runs, "scout/s/report.md", "ok")
    cmd = [sys.executable, os.path.join(AGENTS, "tools", "export_runs.py"), "--runs", str(runs), "--out", str(out)]
    assert "Nothing copied" in subprocess.run(cmd, capture_output=True, text=True, check=True).stdout and not out.exists()
    subprocess.run([*cmd, "--write"], capture_output=True, text=True, check=True)
    got = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
    assert "batches/20261221-1/20261220_agent_old/verdict.json" in got
    assert "batches/20261221-1/01_nolib/20261222_agent_new/scripts/step01.py" in got
    assert not any("messages" in g or "jsonl" in g for g in got)
    v = json.loads((out / "batches/20261221-1/20261220_agent_old/verdict.json").read_text())
    assert v["model"] == {"file": "Qwen.gguf", "build": "b13146", "context": 262144} and "steps" not in v
    assert (out / "batches/20261221-1/summary.md").read_text() == "server http://100.x.x.x:8081/v1, version 100.5.1.2"
    assert "someone" not in "".join(p.read_text() for p in out.rglob("*") if p.is_file())
    assert len((out / "ideas/q/summary.md").read_text()) < 61_000
    assert "0 new or changed files" in subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def test_export_of_the_role_tests_keeps_data_files_whole(tmp_path):
    line = json.dumps({"rater": "bio_cells", "note": "/home/someone/x"}) + "\n"
    make(tmp_path, "roles/20261222-1_rate/ratings.jsonl", line * 3000)
    make(tmp_path, "roles/20261222-1_rate/summary.md", "ok")
    make(tmp_path, "improve/20261222-2/proposals.jsonl", line * 3000)
    got = ex.plan(str(tmp_path))
    assert set(got) == {"roles/20261222-1_rate/ratings.jsonl", "roles/20261222-1_rate/summary.md", "improve_runs/20261222-2/proposals.jsonl"}
    for name in ("roles/20261222-1_rate/ratings.jsonl", "improve_runs/20261222-2/proposals.jsonl"):
        rows = [json.loads(x) for x in got[name].splitlines()]
        assert len(rows) == 3000 and rows[0]["note"] == "~/x"


def test_wrong_verdicts_and_only_the_interesting_transcripts(tmp_path):
    evals = tmp_path / "results" / "evals"
    run = "results/evals/e1/runs/crawling_r1/20261221_agent_x"
    make(tmp_path, run + "/record.json", json.dumps({"hypothesis": "h", "result": {"verdict": "PARTLY_SUPPORTED"}}))
    make(tmp_path, run + "/scripts/step01.py", "print(1)")
    make(tmp_path, "results/evals/e1/results.csv", "item,repeat,correct_final,run_dir\ncrawling,1,0," + run + "\nother,1,1,results/evals/e1/runs/other_r1/x\n")
    for i, fresh in ((1, None), (2, {"diff": 0.001}), (3, "no file")):
        make(tmp_path, f"runs/improve/20261222-1/idea_{i:03d}/transcript.md", "t")
        make(tmp_path, f"runs/improve/20261222-1/idea_{i:03d}/cluster_1.py", "c")
        if fresh != "no file":
            make(tmp_path, f"runs/improve/20261222-1/idea_{i:03d}/result.json", json.dumps({"fresh": fresh}))
    got = set(ex.plan(str(tmp_path / "runs"), str(evals)))
    assert {"evals/e1/wrong/crawling_r1/verdict.json", "evals/e1/wrong/crawling_r1/scripts/step01.py"} <= got and not [g for g in got if "other" in g]
    assert {g for g in got if g.endswith("transcript.md")} == {"improve_runs/20261222-1/idea_002/transcript.md", "improve_runs/20261222-1/idea_003/transcript.md"}
    assert len([g for g in got if g.endswith("cluster_1.py")]) == 3


def test_runs_without_a_verdict_keep_their_transcript(tmp_path):
    """A model that ran out of time leaves no record.json; only the transcript shows what it did."""
    evals = tmp_path / "evals"
    make(tmp_path, "evals/e1/results.csv", "item,repeat,correct_final,verdict_final,run_dir\nlost,1,0,,\nwrong,1,0,REJECTED,\n")
    for item in ("lost", "wrong"):
        make(tmp_path, f"evals/e1/runs/{item}_r1/20261222_agent_x/transcript.md", "round and round")
    assert set(ex.plan(str(tmp_path / "runs"), str(evals))) == {"evals/e1/wrong/lost_r1/transcript.md"}


def test_clean_leaves_ordinary_text_alone():
    assert ex.clean("QE 100.70 -> 0.37; D:\\LLMs\\x") == "QE 100.70 -> 0.37; D:\\LLMs\\x"
