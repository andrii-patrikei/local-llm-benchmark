"""The agent loop, the reviewer and the correction round, against a fake Qwen."""
import glob
import json
import os
import subprocess
import sys

import llm
from conftest import AGENTS, tool_call
from step5_agent import (Toolbox, agent_loop, consistency_issues, correction_message,
                         review_material)

HYP = {"hypothesis": "test hypothesis", "prediction": ""}


def run_agent(tmp_path, extra=()):
    runs = tmp_path / "runs"
    env = dict(os.environ)
    p = subprocess.run([sys.executable, os.path.join(AGENTS, "step5_agent.py"),
                        "--hypothesis", "test hypothesis", "--runs-dir", str(runs),
                        "--sandbox", "none", *extra],
                       cwd=AGENTS, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr
    rec = glob.glob(str(runs / "*" / "record.json"))
    with open(rec[0], encoding="utf-8") as f:
        return json.load(f), p.stdout, os.path.dirname(rec[0])


def scripted(coder_steps, reviews):
    """coder_steps: list of (tool, args); reviews: list of review dicts, used in order."""
    def reply(body, srv):
        st = srv.state
        if "tools" in body:
            i = st.get("c", 0)
            st["c"] = i + 1
            name, args = coder_steps[min(i, len(coder_steps) - 1)]
            return tool_call(name, args, i)
        j = st.get("r", 0)
        st["r"] = j + 1
        return {"role": "assistant", "content": json.dumps(reviews[min(j, len(reviews) - 1)])}
    return reply


OK = {"status": "OK", "verdict_ok": True, "issues": []}
MAJOR = {"status": "CORRECTIONS", "verdict_ok": False,
         "issues": [{"claim": "13 per seed", "problem": "13 is the total over 10 seeds",
                     "evidence": "total over 10 seeds: 13", "severity": "major"}]}
MINOR = {"status": "CORRECTIONS", "verdict_ok": True,
         "issues": [{"claim": "x", "problem": "loose wording", "evidence": "-", "severity": "minor"}]}
BASELINE = ("run_python", {"purpose": "baseline", "code":
            "import som_lab; X, Xz, y = som_lab.load_iris(); W, _ = som_lab.train_som(Xz); "
            "print(round(som_lab.evaluate(Xz, W, y, 8, 5)['qe'], 4))"})


def test_full_run_ok(fake_server, config_file, tmp_path):
    steps = [BASELINE, ("submit_verdict", {"verdict": "SUPPORTED", "evidence": "QE 0.3706",
                                           "parts": [{"part": "a", "holds": "yes"}]})]
    with fake_server(scripted(steps, [OK])) as srv:
        config_file(srv.url)
        rec, out, run_dir = run_agent(tmp_path)
    assert rec["result"]["verdict"] == "SUPPORTED"
    assert rec["summary"]["review_status"] == "OK" and not rec["summary"]["corrected"]
    assert rec["summary"]["scripts_run"] == 1 and rec["summary"]["scripts_failed"] == 0
    assert "0.3706" in open(os.path.join(run_dir, "scripts", "step01_output.txt")).read()
    assert rec["coder"]["server"]["model_path"] == "/models/fake.gguf"
    assert "code_version" in rec and rec["coder_prompt"] == "coder_agent_v6.0.md"
    assert os.path.exists(os.path.join(run_dir, "transcript.md"))


def test_major_issue_triggers_one_correction_round(fake_server, config_file, tmp_path):
    steps = [BASELINE, ("submit_verdict", {"verdict": "SUPPORTED", "evidence": "13 per seed"}),
             ("run_python", {"code": "print('per seed 1-2, total 13')"}),
             ("submit_verdict", {"verdict": "SUPPORTED", "evidence": "1-2 per seed, 13 in total"})]
    with fake_server(scripted(steps, [MAJOR, OK])) as srv:
        config_file(srv.url)
        rec, out, _ = run_agent(tmp_path)
        coder_msgs = [r["messages"] for r in srv.requests if "tools" in r]
    assert rec["first_verdict"]["evidence"] == "13 per seed"
    assert rec["result"]["evidence"] == "1-2 per seed, 13 in total"
    assert rec["summary"]["corrected"] and rec["summary"]["review_after_fix_status"] == "OK"
    # the correction round continued the SAME conversation, with the reviewer's issues
    last = coder_msgs[-1]
    assert any(m["role"] == "user" and "13 is the total" in str(m["content"]) for m in last)


def test_minor_issues_do_not_trigger_a_correction_round(fake_server, config_file, tmp_path):
    steps = [BASELINE, ("submit_verdict", {"verdict": "REJECTED", "evidence": "x"})]
    with fake_server(scripted(steps, [MINOR])) as srv:
        config_file(srv.url)
        rec, out, _ = run_agent(tmp_path)
        n_coder = sum(1 for r in srv.requests if "tools" in r)
    assert n_coder == 2 and not rec["summary"]["corrected"]
    assert rec["summary"]["review_issues"] == 1 and rec["summary"]["review_major"] == 0


def test_no_review_flag(fake_server, config_file, tmp_path):
    steps = [("submit_verdict", {"verdict": "INCONCLUSIVE", "evidence": "x"})]
    with fake_server(scripted(steps, [MAJOR])) as srv:
        config_file(srv.url)
        rec, _, _ = run_agent(tmp_path, ["--no-review"])
        assert not [r for r in srv.requests if "tools" not in r]
    assert rec["summary"]["review_status"] == "skipped"


def loop(srv, run_dir, max_steps=3):
    coder = llm.Model("coder", srv.url, "k", "qwen")
    b = Toolbox(run_dir, timeout=30, sandbox_mode="none")
    return agent_loop(coder, HYP, b, max_steps, "system", lambda t: None)


def test_nudges_then_gives_up(fake_server, run_dir):
    with fake_server(lambda b, s: {"role": "assistant", "content": "I think it is true."}) as srv:
        verdict, steps, _ = loop(srv, run_dir)
        n = len(srv.requests)
    assert verdict is None and n == 3                    # asked, reminded twice, stopped
    assert "Please use a tool" in str(srv.requests[-1]["messages"][-1]["content"])


def test_step_limit_forces_a_verdict(fake_server, run_dir):
    def reply(body, srv):
        last = str(body["messages"][-1].get("content"))
        if "Step limit reached" in last:
            return tool_call("submit_verdict", {"verdict": "INCONCLUSIVE", "evidence": "out of steps"})
        return tool_call("run_python", {"code": "print(1)"})
    with fake_server(reply) as srv:
        verdict, steps, _ = loop(srv, run_dir, max_steps=3)
    assert verdict["verdict"] == "INCONCLUSIVE"
    assert sum(1 for s in steps for t in s["tools"] if t["tool"] == "run_python") == 3


def test_review_material_has_scripts_outputs_and_verdict(run_dir):
    b = Toolbox(run_dir, timeout=30, sandbox_mode="none")
    b.run_python("print('hello 42')")
    text = review_material(HYP, {"verdict": "SUPPORTED", "evidence": "e"}, run_dir)
    assert "scripts/step01.py" in text and "hello 42" in text and "VERDICT TO CHECK" in text


def test_correction_message_lists_issues():
    msg = correction_message(MAJOR)
    assert "13 is the total" in msg and "submit_verdict" in msg


def test_code_check_rules():
    part = lambda h: {"part": "p", "holds": h}
    assert consistency_issues({"verdict": "SUPPORTED", "parts": [part("yes"), part("partly")]})
    assert consistency_issues({"verdict": "SUPPORTED", "parts": [part("no")]})
    assert not consistency_issues({"verdict": "SUPPORTED", "parts": [part("yes"), part("yes")]})
    assert consistency_issues({"verdict": "REJECTED", "parts": [part("yes")]})
    assert not consistency_issues({"verdict": "REJECTED", "parts": [part("yes"), part("no")]})
    assert consistency_issues({"verdict": "PARTLY_SUPPORTED", "parts": [part("yes")]})
    assert consistency_issues({"verdict": "PARTLY_SUPPORTED", "parts": [part("no"), part("no")]})
    assert not consistency_issues({"verdict": "PARTLY_SUPPORTED", "parts": [part("yes"), part("no")]})
    assert not consistency_issues({"verdict": "INCONCLUSIVE"})          # no parts: nothing to check
    assert consistency_issues({"verdict": "SUPPORTED", "parts": [part("partly")]})[0]["severity"] == "major"


def test_parts_mismatch_forces_a_correction_even_if_reviewer_says_minor(fake_server, config_file, tmp_path):
    """The setosa_corner miss: SUPPORTED with a part marked 'partly', reviewer called it minor."""
    parts_bad = [{"part": "connected", "holds": "yes"}, {"part": "separate", "holds": "partly"},
                 {"part": "corner", "holds": "no"}]
    steps = [BASELINE,
             ("submit_verdict", {"verdict": "SUPPORTED", "evidence": "e", "parts": parts_bad}),
             ("submit_verdict", {"verdict": "PARTLY_SUPPORTED", "evidence": "e", "parts": parts_bad})]
    with fake_server(scripted(steps, [MINOR, OK])) as srv:
        config_file(srv.url)
        rec, out, run_dir = run_agent(tmp_path)
        last = [r for r in srv.requests if "tools" in r][-1]["messages"]
    assert "[code check]" in out
    assert rec["first_verdict"]["verdict"] == "SUPPORTED"
    assert rec["result"]["verdict"] == "PARTLY_SUPPORTED"
    assert rec["summary"]["corrected"] and rec["summary"]["review_after_fix_status"] == "OK"
    assert any("SUPPORTED means every part holds" in str(m.get("content")) for m in last)
    assert "Code check" in open(os.path.join(run_dir, "transcript.md")).read()


def test_code_check_runs_even_without_reviewer(fake_server, config_file, tmp_path):
    steps = [("submit_verdict", {"verdict": "REJECTED", "evidence": "e",
                                 "parts": [{"part": "a", "holds": "yes"}]}),
             ("submit_verdict", {"verdict": "SUPPORTED", "evidence": "e",
                                 "parts": [{"part": "a", "holds": "yes"}]})]
    with fake_server(scripted(steps, [OK])) as srv:
        config_file(srv.url)
        rec, out, _ = run_agent(tmp_path, ["--no-review"])
        assert not [r for r in srv.requests if "tools" not in r]       # no reviewer call
    assert rec["result"]["verdict"] == "SUPPORTED" and rec["summary"]["corrected"]


def test_context_budget_forces_a_verdict(fake_server, run_dir):
    """The fake server reports 11 + 7 = 18 tokens per turn; a budget of 10 is hit at once."""
    def reply(body, srv):
        if "Context budget reached" in str(body["messages"][-1].get("content")):
            return tool_call("submit_verdict", {"verdict": "INCONCLUSIVE", "evidence": "budget"})
        return tool_call("run_python", {"code": "print(1)"})
    with fake_server(reply) as srv:
        coder = llm.Model("coder", srv.url, "k", "qwen")
        b = Toolbox(run_dir, timeout=30, sandbox_mode="none")
        verdict, steps, _ = agent_loop(coder, HYP, b, 10, "system", lambda t: None, max_context=10)
    assert verdict["verdict"] == "INCONCLUSIVE"
    assert sum(1 for s in steps for t in s["tools"] if t["tool"] == "run_python") == 1
