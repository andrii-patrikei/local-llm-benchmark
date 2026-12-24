"""evals/hard_exam.py: the right programs pass, planted mistakes are found, and the gain of a check is counted right."""
import json
import os
import shutil
import sys

import pytest

np = pytest.importorskip("numpy")
import llm  # noqa: E402
import sandbox  # noqa: E402
from conftest import tool_call  # noqa: E402
from evals import hard_exam as e  # noqa: E402
from evals.hard_tasks.mistakes import MISTAKES, plant  # noqa: E402

QUICK = ["centres", "doubling", "dtwsom", "hexsom"]                             # a second or less. HARD=all also takes the large ones, that is about 10 minutes
CHOSEN = list(e.NAMES) if os.environ.get("HARD") == "all" else QUICK
NEEDS = {"cpp": "g++", "julia": "julia"}
linux = pytest.mark.skipif(not shutil.which("bash") or not shutil.which("taskset"), reason="needs Linux")


@pytest.fixture(scope="module")
def mode():
    before = set(sandbox.HIDE)
    yield sandbox.resolve_mode("auto", hide=(e.AGENTS, e.HERE))[0]
    sandbox.HIDE.clear()
    sandbox.HIDE.update(before)


def key(task, lang):
    return e.source(os.path.join(e.TEXTS, "key"), task, lang)


def test_the_task_texts():
    assert set(e.NAMES) == set(e.TESTS) == set(e.answers()[0]) and set(e.INPUTS) <= set(e.NAMES)
    for task in e.NAMES:
        for lang, (language, *_) in e.LANGUAGES.items():
            text = e.task_text(task, lang)
            assert language in text and text.count(f"Your file: {e.file_name(task, lang)}") == 1 and "\u2014" not in text and "\u2013" not in text
            assert not any("{" + name + "}" in text for name in ("language", "file", "note", "threads", "limit", "ram_gb", "inputs", "commands"))
            assert f"use {e.RAM.get(task, 2)} GB of memory and 4 threads:\n  " in text and all(name in text for name in e.INPUTS.get(task, []) + e.NUMBERS[task])
            assert ("fresh copy" in text) == (task in e.INPUTS) and all(os.path.isfile(os.path.join(e.TEXTS, "input", f)) for f in e.INPUTS.get(task, []))
            assert len(key(task, lang)) > 500


@linux
@pytest.mark.parametrize("task", CHOSEN)
@pytest.mark.parametrize("lang", list(NEEDS))
def test_the_key_is_right(task, lang, mode, tmp_path):
    if not shutil.which(NEEDS[lang]):
        pytest.skip(f"no {lang} here")
    t = e.test(key(task, lang), str(tmp_path / "x"), task, lang, mode)
    assert t["solved"] and t["warnings"] == 0 and list(t["checks"]) == ["runs"] + [name for name, _ in e.TESTS[task]], t
    assert list(t["numbers"]) == e.NUMBERS[task]


@linux
@pytest.mark.skipif(not shutil.which("g++"), reason="no C++ here")
@pytest.mark.parametrize("task", CHOSEN)
def test_planted_mistakes_are_found(task, mode, tmp_path):
    mine = [m for m in MISTAKES if m[0] == task and shutil.which(NEEDS[m[1]])]
    assert len(mine) >= 4
    for i, (_, lang, changes, what) in enumerate(mine):
        t = e.test(plant(key(task, lang), changes), str(tmp_path / str(i)), task, lang, mode)
        assert t["checks"]["runs"] is True and not t["solved"], f"{what}: {t}"


def write(folder, name, columns):
    rows = zip(*columns.values())
    (folder / name).write_text(",".join(columns) + "\n" + "".join(",".join(str(v) for v in r) + "\n" for r in rows))


def test_checks_of_the_large_tasks(tmp_path):
    numbers, arrays = e.answers()
    c = arrays["counts"].copy()

    def zoom(c, **more):
        c.astype("<u2").tofile(tmp_path / "counts.bin")
        (tmp_path / "results.json").write_text(json.dumps({"inside": int((c == 0).sum()), "smallest": int(c[c > 0].min()), "total": int(c.sum())} | more))
        return e.zoom_counts(str(tmp_path)), e.zoom_numbers(str(tmp_path))
    assert zoom(c) == (True, True) and int(c.sum()) == numbers["deepzoom"]["total"]
    assert zoom(c, inside=1)[1] == f"inside is 1, right is {(c == 0).sum()}"
    c.flat[:38] += 1
    assert zoom(c) == (True, True)                                              # 38 of 38400: one in 1000 may be wrong
    c.flat[:40] += 1
    assert "0.1 % of the counts are wrong" in zoom(c)[0] and "90" in zoom(arrays["counts"][::-1])[0]
    assert zoom(c[:, 1:])[0] == "counts.bin has 38240 numbers"

    L = arrays["islands"].copy()
    names = ("size", "left", "right", "top", "bottom")
    write(tmp_path, "islands.csv", dict(zip(names, L.T)))
    assert e.island_list(str(tmp_path)) is True and L[0, 0] > 100_000_000 and (np.diff(L[:, 0]) <= 0).all()
    L[[5, 6]] = L[[6, 5]]
    write(tmp_path, "islands.csv", dict(zip(names, L.T)))
    assert e.island_list(str(tmp_path)).startswith("2 of 200 islands are wrong, the first one is number 6")

    np.zeros(480000, "<u4").tofile(tmp_path / "maps.bin")
    assert "map 0: 100 %, map 1: 100 %, map 2: 100 %" in e.visits(str(tmp_path))
    r = dict(numbers["recurrence"])
    for change, good in ((1, True), (1 + 1e-7, False)):
        (tmp_path / "results.json").write_text(json.dumps(r | {"entropy": r["entropy"] * change}))
        assert (e.right_numbers("recurrence")(str(tmp_path)) is True) == good


def program(name, solved, numbers, k=1, **more):
    task, lang, k = name.split("_")
    return {"name": name, "task": task, "lang": lang, "try": int(k), "end": "finish", "steps": 9, "tokens": 9000, "started": 60.0 * int(k), "seconds": 60, **more,
            "test": {"solved": solved, "numbers": numbers, "checks": {"runs": True, "numbers": solved or "wrong"}}}


def test_the_vote_of_plain_code():
    right, other = {"centres": 2010, "real": 170}, {"centres": 2009, "real": 170}

    def v(*programs):
        return e.vote([program(f"centres_cpp_{i}", ok, n) for i, (ok, n) in enumerate(programs)])
    assert v((True, right), (False, other), (True, right), (False, None)) is True
    assert v((True, right), (False, other), (False, other), (False, None)) is False       # two make the same mistake
    assert v((True, right), (False, other), (False, None), (False, None)) is None         # programs without numbers do not agree with each other
    assert v((True, right), (True, right), (False, other), (False, other)) is None
    a = {"delta": 7.28468, "limit": 1.594901356228856}
    assert e.agree("doubling", a, a | {"delta": 7.28472}) and not e.agree("doubling", a, a | {"limit": 1.5949013446})
    assert e.agree("deepzoom", {"inside": 3656, "smallest": 1311, "total": 57490888}, {"inside": 3656, "smallest": 1311, "total": 57490999}) and not e.agree("islands", {"land": 5}, {"land": 5.000001})


def test_the_rule():
    names = [f"{task}_{lang}_{k}" for k in (1, 2) for lang in e.LANGUAGES for task in e.NAMES]

    def exam(wrong, **checks):
        rows = [program(n, i >= wrong, None) for i, n in enumerate(names)]
        reviews = {who: [{"name": n, "verdict": "wrong" if i < fixed else "right", "end": "finish", "steps": 5, "tokens": 800, "started": 60.0 * i, "seconds": 60,
                          "after": {"solved": i < fixed or (i >= wrong and i < 32 - broken), "checks": {"runs": True}}} for i, n in enumerate(names)] for who, (fixed, broken) in checks.items()}
        return e.report("Muse-30B", rows, reviews)
    text = exam(12, **{"Muse-30B": (5, 1), "Qwen4": (6, 0)})
    assert "| **Right programs** | **20 of 32** | **24 of 32** | **26 of 32** |" in text and "| **Wrong programs repaired** | 5 of 12 | 6 of 12 |" in text
    assert "**Muse repaired 5 of 12 and broke 1: worth its time.**" in text and "Model files: Muse-30B, Qwen4. " in text and "**Muse checks.**" in text and "| **Right programs broken** | 1 of 20 | 0 of 20 |" in text
    assert "was right, **Muse broke it**" in text and "**Muse: repaired, Qwen4: repaired**" in text
    assert "**Qwen checks.**" in exam(12, **{"Muse-30B": (5, 1), "Qwen4": (7, 0)})
    assert "**Qwen checks.**" in exam(12, **{"Muse-30B": (3, 1), "Qwen4": (3, 0)})        # 2 is less than a quarter of 12
    assert "**The pipeline goes without a check.**" in exam(12, **{"Muse-30B": (2, 0), "Qwen4": (4, 2)})
    assert "too easy to say anything" in exam(4, **{"Muse-30B": (4, 0), "Qwen4": (4, 0)}) and "checks.**" not in exam(4, **{"Muse-30B": (4, 0), "Qwen4": (4, 0)})
    assert "checks.**" not in exam(12, **{"Muse-30B": (9, 0)}) and "| **Right programs** | **20 of 32** |\n" in exam(12)


@linux
@pytest.mark.skipif(not shutil.which("g++"), reason="no C++ here")
def test_a_whole_exam(monkeypatch, fake_server, config_file, tmp_path, capsys, mode):
    if mode != "bwrap":
        pytest.skip("the exam needs the sandbox")
    monkeypatch.setattr(e, "RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(e, "RUNS", str(tmp_path / "runs"))
    limit, late = (next(m[2] for m in MISTAKES if m[3].startswith(what)) for what in ("the last value instead", "the mean of two groups"))
    written = {"doubling": [key("doubling", "cpp"), plant(key("doubling", "cpp"), limit)], "hexsom": [plant(key("hexsom", "cpp"), late), None]}      # one right, two wrong, one is missing

    def reply(body, srv):
        q = body["messages"][1]["content"]
        task, turn = "doubling" if "road into chaos" in q else "hexsom", sum(m["role"] == "assistant" for m in body["messages"])
        assert "view_image" not in {t["function"]["name"] for t in body["tools"]}                              # this server has no eyes
        if "He" not in q and "that he got" not in q:                                                           # it writes
            if turn == 0:
                srv.state.setdefault(task, list(written[task]))
                text = srv.state[task].pop(0)
                if text:
                    return tool_call("write_file", {"name": f"{task}.cpp", "text": text}, turn)
            return tool_call("finish", {"summary": "done"}, turn)
        right, kind = key(task, "cpp"), srv.state["kind"]
        is_wrong = right.rstrip() not in q
        assert ("is missing" in q) == ("````" not in q)
        if turn == 0 and (kind == "harmful" or (kind == "good" and is_wrong)):
            return tool_call("write_file", {"name": f"{task}.cpp", "text": "int main() { return 0; }\n" if kind == "harmful" else right}, turn)
        return tool_call("finish", {"verdict": "wrong" if kind == "harmful" or (kind == "good" and is_wrong) else "Right", "mistakes": "none"}, turn)

    def start(model, kind, *more):
        monkeypatch.setattr(llm.Model, "server_info", lambda self: {"model_path": f"/m/{model}-IQ3_XXS.gguf", "modalities": {"vision": False}, "total_slots": 3})
        monkeypatch.setattr(sys, "argv", ["x", "--tasks", "doubling", "hexsom", "--languages", "cpp", *more])
        with fake_server(reply) as srv:
            srv.state["kind"] = kind
            config_file(srv.url)
            e.main()
            return len(srv.requests)
    with pytest.raises(SystemExit, match="There are no programs of muse yet"):
        start("Qwen-35B", "good")
    assert start("Muse-30B", "good", "--jobs", "1") == (2 + 2 + 2 + 1) + (1 + 2 + 2 + 2)
    text = capsys.readouterr().out
    assert "| **Right programs** | **1 of 4** | **4 of 4** |" in text and "| **Wrong programs repaired** | 3 of 3 |" in text and "there is no hexsom.cpp" in text
    assert start("Muse-30B", "good") == 0                                                                      # everything is known
    capsys.readouterr()
    assert start("Qwen-35B", "blind") == 4 and start("Wild-1B", "harmful") == 8
    text = capsys.readouterr().out
    assert "| **Right programs** | **1 of 4** | **4 of 4** | **1 of 4** | **0 of 4** |" in text and "doubling_cpp_1 was right, **Wild broke it**" in text
    assert "in 0 of 2 tasks, a wrong one in 0, and none in 2" in text
    out = tmp_path / "results" / "hard_v1_Muse-30B-IQ3_XXS"
    rows = [json.loads(x) for x in (out / "tries.jsonl").read_text().splitlines()]
    assert [r["name"] for r in rows] == ["doubling_cpp_1", "hexsom_cpp_1", "doubling_cpp_2", "hexsom_cpp_2"] and "source" not in rows[0] and str(tmp_path) not in json.dumps(rows)
    assert (out / "summary.md").read_text() in text and "\u2014" not in text
    assert not (out / "programs" / "doubling_cpp_1" / "transcript.md").exists() and (out / "programs" / "doubling_cpp_2" / "transcript.md").exists()
    assert sorted(p.name for p in (out / "checked_by_Muse-30B-IQ3_XXS").iterdir()) == ["doubling_cpp_2", "hexsom_cpp_1", "hexsom_cpp_2", "reviews.jsonl"]
    pytest.importorskip("matplotlib")
    assert (out / "gallery.jpg").stat().st_size > 20_000
