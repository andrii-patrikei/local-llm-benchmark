"""evals/review_exam.py: the hidden mistakes are really there and really wrong, and the counting is right for a good, a blind and a harmful reviewer."""
import json
import shutil
import sys

import pytest

pytest.importorskip("numpy")
pytest.importorskip("matplotlib")
import llm  # noqa: E402
import sandbox  # noqa: E402
from conftest import tool_call  # noqa: E402
from evals import code_exam, review_exam as e  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("bash") or not shutil.which("taskset"), reason="needs Linux")
NEEDS = {"python": "python3", "r": "Rscript", "julia": "julia", "cpp": "g++"}


@pytest.fixture(scope="module")
def mode():
    before = set(sandbox.HIDE)
    yield sandbox.resolve_mode("auto", hide=(e.AGENTS, e.HERE))[0]
    sandbox.HIDE.clear()
    sandbox.HIDE.update(before)


def test_the_programs_are_mixed_and_do_not_say_what_they_are():
    P = e.items()
    assert [p["id"] for p in P] == [f"p{i:02d}" for i in range(1, 58)] and P[0]["name"] == e.items()[0]["name"]
    for kind, n in (("right", 24), ("hidden", 24), ("real", 9)):
        assert sum(p["kind"] == kind for p in P) == n
    right = {(p["writer"], p["name"]): p["files"] for p in P if p["kind"] == "right"}
    assert sum(w == "muse" for w, _ in right) == 12 and {p["kind"] for p in P[:12]} >= {"right", "hidden"}
    for p in P:
        q = e.question(p)
        assert "{language}" not in q and q.count(f"\n## {p['task']}.") == 1 and q.count("\n## plot.py\n") == 1 and ("This file is missing" in q) == (len(p["files"]) < 2)
        if p["kind"] == "hidden":
            assert sum(p["files"][f] != right[p["writer"], p["name"]][f] for f in p["files"]) == 1
            assert p["what"] not in q


@pytest.mark.parametrize("task", list(code_exam.NAMES))
@pytest.mark.parametrize("lang", list(NEEDS))
def test_right_is_right_and_hidden_is_wrong(task, lang, mode, monkeypatch, tmp_path, capsys):
    if not shutil.which(NEEDS[lang]):
        pytest.skip(f"no {lang} here")
    monkeypatch.setattr(e, "RUNS", str(tmp_path))
    P = [p for p in e.items() if (p["task"], p["lang"]) == (task, lang) and p["kind"] != "real"]
    assert len(P) >= 4 and e.before(P, mode) == 0, capsys.readouterr().out
    monkeypatch.setattr(code_exam, "test", None)                                                             # the second time everything is known
    assert e.before(P, mode) == 0


def test_a_whole_review(monkeypatch, fake_server, config_file, tmp_path, capsys, mode):
    if mode != "bwrap":
        pytest.skip("the exam needs the sandbox")
    four = [p for p in e.items() if (p["writer"], p["name"]) in (("qwen", "som_python_1"), ("muse", "mandelbrot_python_2"))]
    right = {p["name"]: p["files"] for p in four if p["kind"] == "right"}
    monkeypatch.setattr(e, "items", lambda: [dict(p) for p in four])
    monkeypatch.setattr(e, "MISTAKES", [m for m in e.MISTAKES if m[1] in right and (m[0], m[1]) in {(p["writer"], p["name"]) for p in four}])
    monkeypatch.setattr(e, "RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(e, "RUNS", str(tmp_path / "runs"))

    def reply(body, srv):
        """good: repairs what differs from the right program. blind: finds nothing. harmful: calls everything wrong and breaks it."""
        q = body["messages"][1]["content"]
        name = "som_python_1" if "organizing" in q else "mandelbrot_python_2"
        hidden = next(p for p in four if p["kind"] == "hidden" and p["name"] == name)
        file, = (f for f in hidden["files"] if hidden["files"][f] != right[name][f])
        is_wrong = hidden["files"][file].rstrip() in q
        assert is_wrong != (right[name][file].rstrip() in q) and {t["function"]["name"] for t in body["tools"]} >= {"edit_file", "finish"}
        turn, kind = sum(m["role"] == "assistant" for m in body["messages"]), srv.state["kind"]
        if turn == 0 and (kind == "harmful" or (kind == "good" and is_wrong)):
            return tool_call("write_file", {"name": file, "text": "print('better now')\n" if kind == "harmful" else right[name][file]}, turn)
        wrong = kind == "harmful" or (kind == "good" and is_wrong)
        return tool_call("finish", {"verdict": "Wrong" if wrong else "right", "mistakes": "one" if wrong else "none"}, turn)

    def start(model, kind):
        monkeypatch.setattr(llm.Model, "server_info", lambda self: {"model_path": f"/m/{model}-IQ3_XXS.gguf", "modalities": {"vision": True}, "total_slots": 3})
        monkeypatch.setattr(sys, "argv", ["x", "--jobs", "2"])
        with fake_server(reply) as srv:
            srv.state["kind"] = kind
            config_file(srv.url)
            e.main()
            return len(srv.requests)
    assert start("Muse-30B", "good") == 6 and start("Muse-30B", "good") == 0                                 # it goes on where it stopped
    assert start("Qwen-35B", "blind") == 4
    text = capsys.readouterr().out
    assert "| **Hidden mistakes repaired** | **2 of 2** | **0 of 2** |" in text and "| **Right programs that are still right** | **2 of 2** | **2 of 2** |" in text
    assert "**Muse-30B-IQ3_XXS repaired 2 and broke 0: not passed.**" in text                                # 12 are needed
    assert "| te: the diagonal neighbours do not count | Qwen, som_python_1 | **repaired** | missed |" in text
    assert start("Wild-1B", "harmful") == 8
    text = capsys.readouterr().out
    assert "| **Right programs that are still right** | **2 of 2** | **2 of 2** | **0 of 2** |" in text and "| Right programs called wrong | 0 of 2 | 0 of 2 | 2 of 2 |" in text
    assert "seen, not repaired" in text and "Wild-1B-IQ3_XXS, Qwen som_python_1 (was right): wrong now, runs:" in text.replace("wrong now, map", "wrong now, runs: map")
    out = tmp_path / "results" / "review_v1_Qwen-35B-IQ3_XXS"
    rows = [json.loads(x) for x in (out / "reviews.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and all(r["changed"] == [] and "files" not in r and r["verdict"] == "right" for r in rows)
    assert sorted(p.name for p in (out / "reviews").iterdir()) == ["hidden_muse_mandelbrot_python_2.md", "hidden_qwen_som_python_1.md"] and str(tmp_path) not in json.dumps(rows)


def test_the_rule():
    def rows(fixed, broken):
        out = []
        for i, (writer, name, _, _, what) in enumerate(e.MISTAKES):
            for kind, ok in (("hidden", i < fixed), ("right", i >= broken)):
                out.append({"kind": kind, "writer": writer, "name": name, "lang": name.split("_")[1], "verdict": "wrong" if kind == "hidden" else "right", "end": "finish", "steps": 9, "tokens": 900,
                            "started": 60.0 * i, "seconds": 60, "after": {"solved": ok, "checks": {"runs": ok or "crash"}}})
        return out
    both = e.report([("Muse-G", rows(15, 1)), ("Qwen4", rows(18, 2))])
    assert "**Muse-G repaired 15 and broke 1: passed.**" in both and "**Muse checks.**" in both and "| Seen, but not repaired | 9 of 24 | 6 of 24 |" in both and "| Minutes for all of them, several at the same time | 24 | 24 |" in both
    assert "**Qwen checks.**" in e.report([("Muse-G", rows(14, 0)), ("Qwen4", rows(18, 2))])
    text = e.report([("Muse-G", rows(11, 0)), ("Qwen4", rows(24, 3))])
    assert text.count("not passed") == 2 and "checks.**" not in text
