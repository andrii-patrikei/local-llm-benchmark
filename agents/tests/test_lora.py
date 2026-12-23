"""LoRA experiment: the exam table, the check which model runs, and the step script."""
import csv
import json
import os
import subprocess
import sys

import pytest

from conftest import AGENTS
from evals.run_eval import FIELDS
from lora import claims, exam, examples, text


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
    assert "| tuned | 4B | 3 | 1 | 0.625 |" in t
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


def test_trained_model_is_compared_with_its_own_base(tmp_path, monkeypatch):
    evals = tmp_path / "results" / "evals"
    for name, ok in (("4B", 1), ("2B", 0), ("lora_20261223-120000", 1)):
        write(evals / f"som_iris_v2_2026122{len(name) % 7}-100000_small_{name}", {"a": ("REJECTED", "REJECTED", ok)})
    os.makedirs(tmp_path / "results" / "lora")
    (tmp_path / "results" / "lora" / "train_20261223-120000.json").write_text(json.dumps({"settings": {"base": "unsloth/Qwen3.5-2B"}}))
    monkeypatch.setattr(exam, "AGENTS", str(tmp_path))
    monkeypatch.setattr(exam, "claims", lambda s: [])
    t = exam.table(str(evals))
    assert "| 2B + our training (lora_20261223-120000) | 2B | 1 | 0 | 1.000 |" in t


# examples --------------------------------------------------------------------------------
def test_numbers_must_come_from_the_scripts():
    seen = "mean QE 1.82693 se 0.0005\nshare 0.941\n200 seeds\nfor s in range(300)"
    assert examples.not_found("QE 1.827 (1.8269), 94.1% of 200 seeds, seeds 0 to 299, p < 0.05", seen) == []
    assert examples.not_found("QE 1.837, a factor of 7.77", seen) == ["1.837", "7.77"]
    assert examples.not_found("the difference is +0.0312", "difference -0.03118") == []         # the sign may be said in words


def run(verdict="REJECTED", evidence="mean 0.123 on 200 seeds", scripts=1, failed=0, extra=()):
    """(record, messages) of a finished run of step5_agent.py"""
    def call(k, name, args):
        return {"role": "assistant", "content": "", "reasoning_content": "think", "tool_calls": [{"id": str(k), "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
    m = [{"role": "system", "content": "rules"}, {"role": "user", "content": "claim"}]
    for k in range(scripts):
        m += [call(k, "run_python", {"code": "print(1)"}), {"role": "tool", "tool_call_id": str(k), "content": "mean 0.1234, 200 seeds"}]
    m += [*extra, call(99, "submit_verdict", {"verdict": verdict}), {"role": "tool", "tool_call_id": "99", "content": "saved"}]
    return {"result": {"verdict": verdict, "evidence": evidence}, "summary": {"scripts_run": scripts, "scripts_failed": failed, "max_context_used": 5000}}, m


def test_only_good_solutions_become_examples():
    claim = {"id": "x_1", "task": "som_wine", "kind": "direction", "best": "REJECTED", "accept": ["REJECTED"]}

    def why(**k):
        return examples.judge(claim, *run(**k), 9000)
    assert why() == ""
    assert why(verdict="SUPPORTED") == "wrong"
    assert why(evidence="mean 0.555") == "number not in the outputs"
    assert why(scripts=0) == "no script"
    assert why(failed=3) == "not straight"
    assert why(extra=[{"role": "user", "content": "Please submit a verdict."}]) == "not straight"
    record, m = run()
    assert examples.judge(claim, record, m, 4000) == "too long"
    assert examples.judge({**claim, "best": "INCONCLUSIVE", "accept": ["INCONCLUSIVE"]}, *run("INCONCLUSIVE", "nobody has such data", scripts=0), 9000) == ""
    e = examples.example(claim, m)
    assert [x["role"] for x in e["messages"]] == ["system", "user", "assistant", "tool", "assistant"]       # ends with the verdict
    assert e["messages"][2]["tool_calls"][0]["function"]["arguments"] == {"code": "print(1)"}               # a table, not text
    assert [t["function"]["name"] for t in e["tools"]] == list(examples.GIVEN)
    e["messages"][3]["content"] = "written to /home/somebody/run, 0.1234"
    page = examples.readable(e, {**claim, "hypothesis": "More is better.", "facts": "0.123"})
    assert "## Learn: a script" in page and "~~~python\nprint(1)\n~~~" in page and "/home/somebody" not in page


# text ------------------------------------------------------------------------------------
def render(messages, tools, start):
    """A small stand-in for a chat template."""
    out = f"<tools {len(tools)}>\n" + "".join(f"<|{m['role']}|>{m['content']}<end>\n" for m in messages)
    return out + ("<|assistant|>" if start else "")


def test_only_the_models_own_words_are_learned():
    m = [{"role": r, "content": c} for r, c in (("system", "rules"), ("user", "claim"), ("assistant", "script"), ("tool", "output"), ("assistant", "verdict"))]
    parts = text.pieces({"id": "x", "messages": m, "tools": [1]}, render)
    assert [t for t, learn in parts if learn] == ["script<end>", "verdict<end>"]
    assert "".join(t for t, _ in parts) + "\n" == render(m, [1], False)          # nothing is lost or changed

    class Tok:                                                                   # one token per letter
        def apply_chat_template(self, messages, tools, tokenize, add_generation_prompt, **_):
            return render(messages, tools, add_generation_prompt)

        def __call__(self, t, add_special_tokens):
            return {"input_ids": [ord(c) for c in t]}
    ids, labels = text.tokens({"id": "x", "messages": m, "tools": [1]}, Tok())
    assert "".join(chr(y) for y in labels if y != text.SKIP) == "script<end>verdict<end>"
    assert all(y in (x, text.SKIP) for x, y in zip(ids, labels))
    with pytest.raises(ValueError, match="rewrites"):                            # a template that hides old turns
        text.pieces({"id": "x", "messages": m, "tools": []}, lambda ms, t, s: render(ms[-2:], t, s))


# training claims ---------------------------------------------------------------------------
def test_training_claims_give_nothing_of_the_exam_away():
    train = examples.claims()
    assert len(train) >= 250 and len({c["id"] for c in train}) == len(train) == len({(c["task"], c["hypothesis"]) for c in train})
    asked = {i["hypothesis"] for s in exam.SETS for i in exam.claims(s)}
    assert not asked & {c["hypothesis"] for c in train}
    assert not {c["task"] for c in train} & set(exam.SETS) and {c["task"] for c in train} == {"som_wine", "som_cells", "som_digits"}
    words = ("iris", "setosa", "versicolor", "virginica", "crawl", "fractal", "mandelbrot", "child")
    assert not [c["id"] for c in train for w in words if w in c["hypothesis"].lower() and c["task"] != "som_digits"]
    for c in train:
        assert c["best"] in c["accept"] and set(c["accept"]) <= set(exam.KINDS)
    share = {k: sum(c["best"] == k for c in train) / len(train) for k in exam.KINDS}
    assert all(v > 0.07 for v in share.values()) and max(share.values()) < 0.5   # no answer is right by habit


def test_training_claims_leave_out_what_the_exam_asks():
    """The exam asks, for example, what a constant learning rate does to QE. The training must not, on any data."""
    for task in claims.TASKS:
        changes = claims.changes(task)
        for c in (c for c in examples.claims() if c["task"] == task):
            for kind, says, _, _ in changes:
                if c["hypothesis"].startswith(says):
                    for (k, m) in claims.EXAM:
                        if k == kind and m in claims.NAME:
                            assert claims.NAME[m] not in c["hypothesis"], c["id"]
