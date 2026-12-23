"""LoRA experiment: the exam table, the check which model runs, and the step script."""
import csv
import json
import os
import subprocess
import sys

import pytest

from conftest import AGENTS
from evals.run_eval import FIELDS
from lora import exam


def write(folder, answers):
    """answers: {claim: (expected, given, correct)}"""
    os.makedirs(folder)
    with open(os.path.join(folder, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for i, (best, said, ok) in answers.items():
            w.writerow({"item": i, "repeat": 1, "expected_best": best, "verdict_final": said, "correct_final": ok, "coder_tokens": 100, "seconds": 10})


def test_exam_table(tmp_path):
    S, P, R, I = exam.KINDS
    write(tmp_path / "som_iris_v2_20261223-100000_small_4B", {"a": (R, S, 0), "b": (S, "", 0), "c": (I, S, 0), "d": (S, S, 1)})
    write(tmp_path / "som_iris_v2_20261224-100000_small_tuned", {"a": (R, R, 1), "b": (S, S, 1), "c": (I, I, 1), "d": (S, I, 0)})
    write(tmp_path / "som_iris_v2_20261224-110000_small_tuned", {"a": (R, R, 1), "b": (S, S, 1), "c": (I, I, 1), "d": (S, S, 1)})
    assert exam.names(str(tmp_path)) == ["4B", "tuned"]                        # in the order of the exams
    t = exam.table(str(tmp_path))
    assert "| Small: 4B | 1 of 4 | not run | not run | **1 of 4** | 100 | 10 |" in t
    assert "| Small: tuned | 3.5 of 4 | not run | not run | **3.5 of 4** |" in t  # two runs, averaged claim by claim
    assert "| tuned | 3 | 1 | 0.625 |" in t
    assert "| 4B | 1 | 1 | 0 | 0 | 1 |" in t                                     # none, too positive, too negative, gave up, other
    assert "always SUPPORTED | 8 of 24 | 5 of 12 | 8 of 13 | 21 of 49" in t


def test_exam_of_the_big_model_is_there():
    big = {s: exam.load(os.path.join(exam.EVALS, d)) for s, d in exam.BIG.items()}
    assert "| 22 of 24 | 11 of 12 | 13 of 13 | **46 of 49** |" in exam.line("big", big)
    assert {s: len(r) for s, r in big.items()} == {s: len(exam.claims(s)) for s in exam.SETS}


@pytest.fixture
def config(tmp_path, fake_server):
    with fake_server(lambda body, srv: {"role": "assistant", "content": "hi"}) as srv:
        (tmp_path / "key.txt").write_text("k\n")
        (tmp_path / "config.json").write_text(json.dumps({"researcher": {"url": srv.url}, "coder": {"url": srv.url}, "api_key_file": str(tmp_path / "key.txt")}))
        yield dict(os.environ, AGENTS_CONFIG=str(tmp_path / "config.json"), HOME=str(tmp_path))


def test_which_model_runs(config, tmp_path):
    ask = [sys.executable, os.path.join(AGENTS, "lora", "server.py")]
    r = subprocess.run(ask, env=config, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "/models/fake.gguf"
    c = json.loads((tmp_path / "config.json").read_text())
    c["coder"]["url"] = "http://127.0.0.1:9/v1"                                # nobody there
    (tmp_path / "config.json").write_text(json.dumps(c))
    r = subprocess.run(ask, env=config, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == ""
    assert subprocess.run([*ask, "--wait", "1"], env=config, capture_output=True, text=True).returncode == 1


@pytest.mark.skipif(sys.platform != "linux", reason="shell script for the PC")
def test_never_examines_the_wrong_model(config, tmp_path):
    """Another model is running: the script must stop and say so, not examine that one."""
    model = tmp_path / "my_tuned.gguf"
    model.write_text("x")
    r = subprocess.run(["bash", os.path.join(AGENTS, "lora.sh"), "exam", str(model)], env=config, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "Another model is running: fake.gguf" in r.stdout, r.stdout + r.stderr
    r = subprocess.run(["bash", os.path.join(AGENTS, "lora.sh")], env=config, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "bash lora.sh exam" in r.stdout
