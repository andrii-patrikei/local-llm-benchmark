"""evals/line_exam.py: the 15 wrong programs, what plain code says about them, and a whole run with two models."""
import json
import os
import shutil
import sys

import pytest

pytest.importorskip("numpy")
import llm  # noqa: E402
import sandbox  # noqa: E402
from conftest import tool_call  # noqa: E402
from evals import line_exam as x  # noqa: E402


def test_the_programs_and_the_comparison():
    every = x.programs()
    wrong = [p for p in every if not p["test"]["solved"]]
    assert len(every) == 96 and len(wrong) == 15 and len({p["name"] for p in every}) == 96 and all(p["text"] for p in every if p["test"]["solved"])
    said = {p["name"]: x.compare(p["test"]["numbers"], p["task"], every) for p in wrong}
    assert "1247598901" in said["hard_islands_cpp_1"] and "2495175758" in said["hard_islands_cpp_1"]
    assert "gives no complete" in said["hard_centres_cpp_1"] and "2010" in said["hard_centres_cpp_1"] and "other files" in said["hard_doubling_julia_1"] and "other files" in said["short_library_islands_julia_4"]
    assert "agree on any" in x.compare(None, "islands", [])


def test_the_rule():
    names = "abcde"

    def r(name, ok):
        return {"name": name, "seconds": 60, "after": {"solved": ok}}
    first = [r(n, n == "e") for n in names]

    def table(muse, qwen):
        return x.report(first, {w: [r(n, k < right) for n, right in zip("abcd", R) for k in range(3)] for w, R in (("Muse", muse), ("Qwen4", qwen))})
    assert "**1 of 5**" in table((0, 0, 0, 0), (2, 3, 0, 0)) and "**Only Qwen repairs 2 of them (a, b): Qwen gets the third line.**" in table((0, 0, 3, 0), (2, 3, 3, 1))
    assert "no third line for Qwen" in table((1, 0, 0, 0), (3, 3, 1, 0))
    assert "too few" in x.report(first[2:], {})


@pytest.mark.skipif(not shutil.which("g++") or not shutil.which("taskset"), reason="needs C++ on Linux")
def test_a_whole_run(monkeypatch, fake_server, config_file, tmp_path, capsys):
    before = set(sandbox.HIDE)
    if sandbox.resolve_mode("auto")[0] != "bwrap":
        pytest.skip("needs the sandbox")
    key = x.e.source(os.path.join(x.e.TEXTS, "key"), "doubling", "cpp")
    good = {"solved": True, "numbers": {"delta": 7.28468, "limit": 1.594901356228856}, "checks": {"runs": True}}
    pool = [{"name": n, "task": "doubling", "lang": "cpp", "text": t, "test": v} for n, t, v in (("a", key, good), ("b", key, good), ("c", "int main() {}", {**good, "solved": False, "numbers": None}))]
    monkeypatch.setattr(x, "programs", lambda: pool)
    monkeypatch.setattr(x, "RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(x, "RUNS", str(tmp_path / "runs"))

    def start(name):
        def reply(body, srv):
            turn = sum(m["role"] == "assistant" for m in body["messages"])
            assert "2 other programs of this task agree on" in body["messages"][1]["content"]
            if name == "Qwen4" and turn == 0:
                return tool_call("write_file", {"name": "doubling.cpp", "text": key}, 0)
            return tool_call("finish", {"verdict": "wrong", "mistakes": "x"}, turn)
        monkeypatch.setattr(llm.Model, "server_info", lambda self: {"model_path": f"/m/{name}-30B.gguf"})
        monkeypatch.setattr(sys, "argv", ["x"])
        with fake_server(reply) as srv:
            config_file(srv.url)
            x.main()
            return len(srv.requests)
    with pytest.raises(SystemExit, match="Muse first"):
        start("Qwen4")
    assert start("Muse") == 1 + 3 and start("Muse") == 0 and start("Qwen4") == 6
    out = capsys.readouterr().out
    assert "| c | 0 of 3 | 3 of 3 |" in out and "too few" in out
    rows = [json.loads(l) for l in (tmp_path / "results" / "lines_v1" / "checks.jsonl").read_text().splitlines()]
    assert len(rows) == 7 and "source" not in rows[0] and (tmp_path / "results" / "lines_v1" / "again" / "Qwen4" / "c_1" / "doubling.cpp").exists()
    sandbox.HIDE.clear()
    sandbox.HIDE.update(before)
