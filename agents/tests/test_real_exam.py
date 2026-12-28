"""evals/real_exam.py: the key, the verdict, and a whole test with a fake model whose programs are right, wrong or missing."""
import json
import os
import shutil
import sys

import pytest

pytest.importorskip("numpy")
import llm  # noqa: E402
import pair  # noqa: E402
import sandbox  # noqa: E402
from conftest import tool_call  # noqa: E402
from evals import real_exam as x  # noqa: E402


def test_the_key_comes_out_twice(capsys):
    x.check()
    out = capsys.readouterr().out
    assert out.count("fine") == len(x.NAMES) + bool(shutil.which("g++"))


def test_the_tasks_name_exactly_the_results_of_the_key(tmp_path):
    for task, want in x.answers().items():
        text = pair.read(os.path.join(x.TEXTS, task + ".md"))
        asked = text.split("with exactly these names:")[1]
        assert all(n in asked for n in want) and len(want) <= 10, task
        assert not any(str(v) in text for v in want.values() if isinstance(v, float)), task          # the text does not give the answer away
        assert os.path.basename(x.data(str(tmp_path))[task][0]) in text
    kids = {line.split(",")[0] for line in (tmp_path / "movement.csv").read_text().splitlines()[1:]}
    assert len(kids) == 54


def test_the_verdict():
    good = x.answers()["own_scale"]
    v = [{"name": "1_cpp", "numbers": good}, {"name": "2_python", "numbers": {**good, "right_own": 1}}, {"name": "3_cpp", "numbers": None}]
    assert x.judge("both agree", "1_cpp", v, "own_scale") == {"verdict": x.RIGHT, "mistakes": {"1_cpp": {}, "2_python": {"right_own": [1, good["right_own"]]}, "3_cpp": None}}
    assert x.judge("both agree", "2_python", v, "own_scale")["verdict"] == x.WRONG and x.judge("open", None, v, "own_scale")["verdict"] == x.OPEN
    fine = x.answers()["children_map"]
    assert x.mistakes({**fine, "quantization_error": fine["quantization_error"] * (1 + 1e-9)}, "children_map") == {} and "quantization_error" in x.mistakes({**fine, "quantization_error": 2.3}, "children_map")
    assert "empty_nodes" in x.mistakes({k: v for k, v in fine.items() if k != "empty_nodes"}, "children_map")          # a number that was never named


def test_a_whole_test(monkeypatch, fake_server, config_file, tmp_path, capsys):
    before = set(sandbox.HIDE)
    if sandbox.resolve_mode("auto")[0] != "bwrap":
        pytest.skip("needs the sandbox")
    monkeypatch.setattr(x, "RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(x, "RUNS", str(tmp_path / "runs"))
    key, seen = x.answers(), set()

    def reply(body, srv):
        text, question, turn = body["messages"][0]["content"], body["messages"][1]["content"], sum(m["role"] == "assistant" for m in body["messages"])
        task = next(t for t in x.NAMES if pair.read(os.path.join(x.TEXTS, t + ".md")).split("\n")[0] in question)
        if not body.get("tools"):
            return {"role": "assistant", "content": json.dumps({"decided": [], "results": [{"name": n, "meaning": "x", "tolerance": 1e-9} for n in key[task]]})}
        if turn:
            return tool_call("finish", {"verdict": "wrong", "mistakes": "x", "summary": "x"}, turn)
        numbers = dict(key[task])
        if task == "growing_map":                              # both misread the same sentence
            numbers["empty_normal"] = 0
        if task == "short_test":                               # nobody agrees
            seen.add(len(seen))
            numbers["enough"] = 100 + len(seen)
        name = "a.cpp" if "program in C++" in text or "a.cpp" in question else "a.py"
        return tool_call("run", {"command": f"echo x > {name} && cat > run.sh <<'E'\ncat > results.json <<'F'\n{json.dumps(numbers)}\nF\nE"}, 0)
    with fake_server(reply) as srv:
        config_file(srv.url)
        monkeypatch.setattr(llm.Model, "server_info", lambda self: {"model_path": "/m/Muse-30B.gguf", "build_info": "b1", "n_ctx": 9000, "total_slots": 3})
        monkeypatch.setattr(sys, "argv", ["x", "--tries", "2", "--tasks", "own_scale", "short_test", "growing_map"])
        x.main()
        out, asked = capsys.readouterr().out, len(srv.requests)
        x.main()
        assert len(srv.requests) == asked and "6 are there already" in capsys.readouterr().out          # it goes on where it stopped
        monkeypatch.setattr(sys, "argv", ["x", "--context", "9"])
        with pytest.raises(SystemExit, match="another --context"):
            x.main()
    sandbox.HIDE.clear()
    sandbox.HIDE.update(before)
    assert "| **Answers completely right** | **2 of 6** |" in out and "(open) | 2 of 6 |" in out and "| **Wrong with a green light** | **2 of 6** |" in out
    assert "growing_map, try 1, 1_cpp: empty_normal is 0, right is 52" in out and "By the rule" not in out
    place = tmp_path / "results" / "real_v1_Muse-30B"
    assert len((place / "answers.jsonl").read_text().splitlines()) == 6 and (place / "answers" / "own_scale_1" / "1_cpp" / "run.sh").exists()


def test_the_rule():
    def rows(right, wrong=0):
        kinds = [x.RIGHT] * right + [x.WRONG] * wrong
        kinds += [x.OPEN] * (12 - len(kinds))
        return [{"task": x.NAMES[i % 6], "try": 1 + i // 6, "verdict": k, "end": "both agree", "minutes": 1, "tokens": 10, "mistakes": {"1_cpp": {}, "2_python": {}}, "programs": []} for i, k in enumerate(kinds)]
    assert "is ready" in x.report("m", rows(10)) and "is not ready" in x.report("m", rows(9)) and "is not ready" in x.report("m", rows(11, 1))
