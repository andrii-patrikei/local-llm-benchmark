"""pair.py: two languages, one task."""
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

import llm
import pair
import sandbox
from conftest import AGENTS, tool_call

SPEC = {"decided": ["count from 1"], "results": [{"name": "total", "meaning": "the sum", "tolerance": 0, "example": "2 and 5 give 7"}, {"name": "mean", "meaning": "the mean", "tolerance": 1e-9}]}


def test_the_comparison():
    s = pair.same
    assert s(3, 3, 0) and not s(3, 4, 0) and s(3, 3.0, 0) and s(1.0, 1 + 1e-10, 1e-9) and not s(1.0, 1 + 1e-8, 1e-9) and s(0.0, 1e-15, 1e-9) and not s(0.0, 1e-15, 0)
    assert s([1, 2.0], [1, 2.0], 0) and not s([1], [1, 2], 0) and not s([1], 1, 0) and s("a", "a", 0) and not s("1", 1, 0) and not s(True, 1, 0)
    assert not s(float("nan"), float("nan"), 0.1) and not s(float("inf"), float("inf"), 0.1) and not s(2 ** 60, 2 ** 60 + 1, 0)
    assert pair.different({"total": 1, "mean": 2}, {"total": 1, "mean": 3}, SPEC) == ["mean"] and pair.different(None, {}, SPEC) is None
    for bad in ({"results": []}, {"results": [{"name": "a"}, {"name": "a"}]}, {"results": [{"name": "a", "tolerance": 5}]}):
        with pytest.raises(ValueError):
            pair.right_spec(bad)


def test_long_numbers_keep_their_digits():
    """x_128_at_10 and x_256_at_10 of the first real run part after 38 digits. As floats they looked the same."""
    s, n = pair.same, pair.number
    x128, x256 = n("0.1478365599132721253306695538138948998514098767941495"), n("0.1478365599132721253306695538138948998745162773190846")
    assert not s(x128, x256, 0) and s(x128, x128 + "77", 0) and s(x128, x256, 1e-9) and s(x128, 0.14783655991327213, 0) and not s(x128, 0.1478365599132853, 0)
    assert n("0.5") == 0.5 and n("0.00000000000000000000025") == 2.5e-22 and n("-1.25e-30") == -1.25e-30 and not s("a long word with more than 17 letters", 1.0, 0)
    assert not s(n("1.000000000000000000001"), n("-1.000000000000000000001"), 0) and s(n("1.000000000000000000001e-5"), n("0.00001000000000000000000001"), 0)


def test_the_example_has_one_answer():
    """The three numbers of README.md, with whole numbers only: a p bit number is m * 2^e."""
    from fractions import Fraction as F

    def rnd(x, p):
        e = x.numerator.bit_length() - x.denominator.bit_length() - p
        while x / F(2) ** e >= 2 ** p:
            e += 1
        while x / F(2) ** e < 2 ** (p - 1):
            e -= 1
        return round(x / F(2) ** e) * F(2) ** e

    def orbit(p):
        x = rnd(F(1, 10), p)
        out = [x]
        for _ in range(250):
            x = rnd(rnd(4 * x, p) * rnd(1 - x, p), p)
            out.append(x)
        return out
    right = orbit(2048)
    assert [next(n for n, (a, b) in enumerate(zip(orbit(p), right)) if abs(a - b) > F(1, 10 ** 6)) for p in (53, 128, 256)] == [36, 115, 241]


@pytest.fixture
def run(monkeypatch, fake_server, config_file, tmp_path, capsys):
    before = set(sandbox.HIDE)
    if sandbox.resolve_mode("auto")[0] != "bwrap":
        pytest.skip("needs the sandbox")
    monkeypatch.setattr(pair, "RUNS", str(tmp_path / "pairs"))
    monkeypatch.setitem(pair.LANGUAGES, "cpp", ("C++", (".cpp",), "x"))
    (tmp_path / "sum.md").write_text("Add the numbers in data.csv.")
    (tmp_path / "data.csv").write_text("1\n2\n3\n")

    asked = []

    def start(totals, checked=()):
        """totals: what the C++, Python and second C++ program print (None: no program). checked: what the checks make of it."""
        asked.clear()
        todo = {"C++": [totals[0], *totals[2:]], "Python": [totals[1]], "check": list(checked)}

        def reply(body, srv):
            text, turn = body["messages"][0]["content"], sum(m["role"] == "assistant" for m in body["messages"])
            if "tools" not in body or not body["tools"]:
                return {"role": "assistant", "content": "Here: " + json.dumps(SPEC)}
            who = "check" if text.startswith("You check") else re.search(r"program in (\S+),", text)[1]
            assert "total: the sum Small example: 2 and 5 give 7" in body["messages"][1]["content"] and "the task is right" in body["messages"][1]["content"] and "count from 1" in body["messages"][1]["content"] and "data.csv" in body["messages"][1]["content"]
            if turn == 0:
                total = todo[who].pop(0)
                if who == "C++":
                    asked.append("too slow" in body["messages"][1]["content"])
                assert who != "check" or "No two programs" in body["messages"][1]["content"]
                if total == "slow":
                    return tool_call("run", {"command": "echo x > a.cpp && echo sleep 60 > run.sh"}, 0)
                if total is not None:
                    name = "a.py" if who == "Python" else "a.cpp"
                    return tool_call("run", {"command": f"test $(wc -l < data.csv) = 3 && echo x > {name} && echo 'echo \"{{\\\"total\\\": {total}, \\\"mean\\\": 2.0}}\" > results.json' > run.sh"}, 0)
            return tool_call("finish", {"summary": "x"}, turn)
        with fake_server(reply) as srv:
            config_file(srv.url)
            monkeypatch.setattr(sys, "argv", ["pair", str(tmp_path / "sum.md"), str(tmp_path / "data.csv")])
            pair.main()
            return len(srv.requests), capsys.readouterr().out
    start.asked = asked
    yield start
    sandbox.HIDE.clear()
    sandbox.HIDE.update(before)


def folder(tmp_path):
    return next(p for p in (tmp_path / "pairs").iterdir() if p.is_dir())


def test_both_agree_and_it_goes_on(run, tmp_path, monkeypatch, capsys):
    n, out = run((6, 6, None))
    assert n == 1 + 2 * 2 and "# Both agree" in out and "1_cpp/test/" in out and "count from 1" in out
    assert run((0, 0, 0))[0] == 0                                       # everything is there
    spec = folder(tmp_path) / "spec.json"
    spec.write_text(spec.read_text().replace("the mean", "the mean of all"))
    assert run((6, 6, None))[0] == 4                                     # you have changed it: both programs are written again
    monkeypatch.setattr(sys, "argv", ["pair", "--log"])
    pair.main()
    assert "1 tasks. both agree: 1" in capsys.readouterr().out


@pytest.mark.parametrize("totals, checked, end, odd", [
    ((6, 7, 6), (), "two of three agree", ["2_python"]), ((7, 6, 6), (), "two of three agree", ["1_cpp"]), ((None, 6, 6), (), "two of three agree", ["1_cpp"]),
    ((5, 6, 7), (5, 6), "agrees after a check", ["1_cpp", "3_cpp"]), ((5, 6, 7), (8, 9), "open", []), ((None, None, None), (None, None), "open", [])])
def test_when_they_differ(run, tmp_path, totals, checked, end, odd):
    out = run(totals, checked)[1]
    row = json.loads((tmp_path / "pairs" / "log.jsonl").read_text())
    assert row["end"] == end and [o["name"] for o in row["odd"]] == odd and (end != "open" or "Do not use these numbers" in out)


@pytest.mark.parametrize("totals, end, counts, programs", [
    (("slow", 6, "slow", 6), "agrees with a new program", "4_cpp", 4), (("slow", 6, 7, 7), "agrees with a new program", "4_cpp", 4), (("slow", 6, "slow", 8, 6), "agrees with a new program", "5_cpp", 5),
    (("slow", "slow", "slow", 6, 6), "agrees with a new program", "5_cpp", 5), (("slow", 6, 7, 8, 9), "open", None, 5)])
def test_a_slow_program_is_written_anew(run, tmp_path, monkeypatch, totals, end, counts, programs):
    monkeypatch.setattr(pair, "LIMIT", 2)
    out = run(totals)[1]
    row = json.loads((tmp_path / "pairs" / "log.jsonl").read_text())
    assert (row["end"], row["counts"]) == (end, counts) and run.asked == [False, False] + [True] * (programs - 3) and "is it what you mean? 2 and 5 give 7" in out
    assert len([p for p in folder(tmp_path).iterdir() if p.is_dir()]) == programs


def test_a_broken_program_is_checked_if_only_one_has_a_result(run, tmp_path):
    run((None, 6, None), (6,))
    assert json.loads((tmp_path / "pairs" / "log.jsonl").read_text())["end"] == "agrees after a check"


@pytest.mark.skipif(not shutil.which("bash") or os.name == "nt", reason="needs bash")
def test_the_script(tmp_path):
    r = subprocess.run(["bash", os.path.join(AGENTS, "pair.sh"), "not_there.md"], cwd=tmp_path, capture_output=True, text=True, env={**os.environ, "PATH": os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"]})
    assert r.returncode == 1 and "Name a file with the task" in r.stderr
