"""evals/help_exam.py: the texts, the library tool of the builder, the exact test for luck, the table, and a whole exam with a fake model."""
import itertools
import json
import os
import re
import shutil
import sys

import pytest

pytest.importorskip("numpy")
pytest.importorskip("matplotlib")
import builder  # noqa: E402

sys.path.append(builder.LLM_TOOLS)
import llm  # noqa: E402
import sandbox  # noqa: E402
from builder import Workshop  # noqa: E402
from conftest import tool_call  # noqa: E402
from evals import help_exam as h  # noqa: E402
from rag.zim_search import reader  # noqa: E402

PAGES = {"questions/1": ("Order of a matrix in a binary file", "NumPy writes a matrix row after row, but Julia and R store it column by column. " + "More text. " * 60),
         "wiki/Bread": ("Bread", "Bread is baked from flour and water.")}


@pytest.fixture
def mode():
    before = set(sandbox.HIDE)
    yield sandbox.resolve_mode("auto", hide=(h.AGENTS, h.HERE))[0]
    sandbox.HIDE.clear()
    sandbox.HIDE.update(before)


@pytest.fixture
def zim(tmp_path):
    pytest.importorskip("libzim")
    from test_zim_search import make_zim
    return make_zim(tmp_path / "stackoverflow.zim", PAGES)


# the texts ------------------------------------------------------------------------------------
def test_the_four_texts():
    text = {w: h.instructions(w) for w in h.WAYS}
    with open(os.path.join(h.AGENTS, "prompts", "builder_v1.md"), encoding="utf-8") as f:
        assert text["short"] == f.read()                                                   # exactly what the exams have used so far
    assert text["short_library"].startswith(text["short"]) and text["long_library"].startswith(text["long"]) and len(text["long"].split()) > 2.5 * len(text["short"].split())
    assert text["short_library"][len(text["short"]):] == text["long_library"][len(text["long"]):] and "search_library" not in text["short"] + text["long"]
    names = {t["function"]["name"] for t in builder.TOOLS} | {"search_library"}
    import llm_tools
    for t in text.values():
        assert set(re.findall(r"\{\w+\}", t)) == {"{max_steps}", "{timeout}", "{ram_gb}"} and not re.search("[\u2013\u2014]", t)
        assert {w for w in re.findall(r"\b[a-z]+_[a-z]+\b", t)} <= names | set(llm_tools.__all__) | {"llm_tools", "mpfr_printf", "default_rng", "max_steps", "ram_gb"} | set(re.findall(r"\bmpfr_\w+", t))       # no tool that is not there


def test_the_phone_text_has_the_old_lessons():
    with open(os.path.join(h.AGENTS, "phone", "server.py"), encoding="utf-8") as f:
        name = re.search(r'"(builder_free_v\d+\.md)"', f.read()).group(1)
    with open(os.path.join(h.AGENTS, "prompts", name), encoding="utf-8") as f:
        text = f.read()
    assert all(x in text for x in ("logarithmic scale", "set once", "column by column", "run.sh"))


# the library ----------------------------------------------------------------------------------
def test_the_builder_searches_only_with_a_library(tmp_path, zim):
    from rag.zim_search import ZimLibrary
    without = Workshop(str(tmp_path), "none")
    assert "search_library" not in [t["function"]["name"] for t in without.tools()] and "searches" not in without.count
    assert "no tool 'search_library'" in without.call("search_library", '{"query": "matrix"}')
    shop = Workshop(str(tmp_path), "none", library=reader(ZimLibrary([zim])))
    assert [t["function"]["name"] for t in shop.tools()][-2:] == ["search_library", "finish"]
    assert "column by column" in shop.call("search_library", '{"query": "matrix binary file"}') and "Nothing found" in shop.call("search_library", '{"query": "xylophone"}')
    assert "needs query" in shop.call("search_library", "{}")
    a, b = shop.count["searches"]
    assert a["query"] == "matrix binary file" and a["found"] == ["Order of a matrix in a binary file (stackoverflow.zim)"] and a["ranking"] == "bm25" and b["found"] == [] and b["ranking"] == "nothing"


def test_a_search_never_ends_the_work():
    class Broken:
        last = {}

        def search(self, query, k):
            raise OSError("the disk is gone")
    text, about = reader(Broken())("matrix")
    assert "did not work" in text and "disk is gone" in text and about["ranking"] == "error"


def test_a_reranker_that_is_gone_is_not_asked_again(zim):
    from rag.zim_search import Reranker, ZimLibrary
    lib = ZimLibrary([zim], reranker=Reranker("http://127.0.0.1:9", "k", timeout=2))
    text, about = reader(lib)("matrix binary file")
    assert "column by column" in text and about["ranking"] == "bm25" and lib.reranker is None


def test_open_library(zim, tmp_path, capsys):
    pytest.importorskip("libzim")
    lib = h.open_library({"_key": "k", "library": {"papers": ["/not/there"], "zims": [zim, "/not/there.zim"], "reranker": {"url": "http://127.0.0.1:9"}}})
    out = capsys.readouterr().out
    assert "not used: /not/there.zim" in out and "/not/there:" not in out and "does not answer" in out and "1 sources: stackoverflow.zim. Sorted by words" in out and lib.extra == []
    with pytest.raises(SystemExit, match="None of the files"):
        h.open_library({"_key": "k", "library": {"zims": ["/not/there.zim"]}})
    with pytest.raises(SystemExit, match="library"):
        h.open_library({"_key": "k"})


def test_the_manuals_come_along(tmp_path):
    for name in ("stackoverflow.com_en_all_2026-07", "devdocs_en_cpp_2026-10", "devdocs_en_julia_2026-08", "devdocs_en_julia_2026-10", "devdocs_en_bash_2026-10"):
        (tmp_path / f"{name}.zim").touch()
    given = [str(tmp_path / "stackoverflow.com_en_all_2026-07.zim"), str(tmp_path / "devdocs_en_cpp_2026-10.zim")]
    assert h.with_manuals(given) == given + [str(tmp_path / "devdocs_en_julia_2026-10.zim")] and h.with_manuals([]) == []


# luck and the table ---------------------------------------------------------------------------
def test_luck_is_exact():
    assert h.luck([(2, 2, 2, 0)]) == pytest.approx(1 / 6) and h.luck([(1, 1, 1, 1)]) == pytest.approx(1) and h.luck([(2, 0, 2, 0)] * 3) == pytest.approx(1)
    groups = [(2, 2, 2, 1), (2, 1, 1, 0), (1, 1, 2, 0)]
    seen, ways = sum(g[1] for g in groups), []
    for n, a, m, b in groups:                                                              # by hand: every way to deal out the right ones
        ways.append([sum(i < n for i in c) for c in itertools.combinations(range(n + m), a + b)])
    dealt = [sum(x) for x in itertools.product(*ways)]
    assert h.luck(groups) == pytest.approx(sum(x >= seen for x in dealt) / len(dealt))


def rows(right, tries=2, ways=tuple(h.WAYS), tasks=8):
    """right(way, task, lang, k) -> bool"""
    out = []
    for i, (k, lang, task, way) in enumerate(itertools.product(range(1, tries + 1), ("cpp", "julia"), range(tasks), ways)):
        good = right(way, task, lang, k)
        out.append({"way": way, "name": f"t{task}_{lang}_{k}", "task": f"t{task}", "lang": lang, "try": k, "started": 60.0 * i, "seconds": 120, "tokens": 9000 if "long" in way else 6000, "steps": 14, "failed_runs": 1, "end": "finish",
                    **({"searches": [{"query": f"query {task}", "found": ["A page (wikipedia.zim)", "A question (stackoverflow.zim)"], "ranking": "rerank", "seconds": 0.8}] if task % 2 else []} if "library" in way else {}),
                    "test": {"solved": good, "checks": {"runs": True, "numbers": True if good else "area is 1, right is 2"}}})
    return out


LANGUAGES, NAMES = {"cpp": ("C++",), "julia": ("Julia",)}, {f"t{i}": f"Task {i}" for i in range(8)}


def test_the_table_and_the_rule():
    def table(R, tries=2):
        return h.report("Muse", "hard", LANGUAGES, NAMES, R, tries)
    text = table(rows(lambda way, task, lang, k: task < (6 if "long" in way else 3)))
    assert "| | short text | long text | short text + library | long text + library |" in text and "| **Right programs** | **12 of 32** | **24 of 32** | **12 of 32** | **24 of 32** |" in text
    assert "| The longer text | 48 of 64 | 24 of 64 | +24 | below 1 in 100 |" in text and "| The library | 36 of 64 | 36 of 64 | +0 | 100 in 100 |" in text
    assert "**The longer text goes into the pipeline: +24 right programs of 64.**" in text and "**The library has no gain that can be shown, so it stays out: +0 right programs of 64.**" in text
    assert "| Task 4 | 0 of 4 | 4 of 4 | 0 of 4 | 4 of 4 |" in text and "| Searches, for each program | - | - | 0.5 | 0.5 |" in text and "- short, t3_cpp_1: numbers: area is 1, right is 2" in text
    assert "- 32 of 64 programs with a library used it, 32 searches in all, 0.8 seconds" in text and "wikipedia.zim (32), stackoverflow.zim (32)" in text and '"query 1"; "query 3"' in text
    worse = table(rows(lambda way, task, lang, k: task < (3 if "long" in way else 6)))
    assert "The longer text has no gain that can be shown, so it stays out: -24 right" in worse and "goes into" not in worse.split("Rule fixed")[1].split("stays.", 1)[1]
    easy = table(rows(lambda way, task, lang, k: "long" in way or task > 0))
    assert "Only 4 programs of the short way were wrong: too easy" in easy and "so it stays out" not in easy
    part = table(rows(lambda way, task, lang, k: "long" in way, ways=("short", "long")))
    assert "| The longer text | 32 of 32 | 0 of 32 | +32 |" in part and "| The library |" not in part and "right programs of" not in part and "What it looked up" not in part      # no verdict before everything is there
    assert "| Help |" not in table(rows(lambda *_: False, ways=("short",)))


def test_only_the_same_task_is_compared():
    """Muse solves task 1 always and task 2 never. A help that was only tried on task 1 must not look good."""
    R = [r for r in rows(lambda way, task, lang, k: task == 1, tasks=3) if r["way"] == "short" or (r["way"] == "long" and r["task"] == "t1")]
    assert h.compare(R, 0) == (4, 4, 4, 4, pytest.approx(1))


# everything together --------------------------------------------------------------------------
def test_a_whole_exam(monkeypatch, fake_server, config_file, tmp_path, capsys, mode, zim):
    if mode != "bwrap":
        pytest.skip("the exam needs the sandbox")
    import code_exam as e                                                                  # the module that help_exam itself uses
    for module in (h, e):
        monkeypatch.setattr(module, "RESULTS", str(tmp_path / "results"))
        monkeypatch.setattr(module, "RUNS", str(tmp_path / "runs" / module.__name__.split(".")[-1]))

    def key(task, file):
        with open(os.path.join(e.TASKS, "key", "plot_mandelbrot.py" if file == "plot.py" else file), encoding="utf-8") as f:
            return f.read()

    def reply(body, srv):
        """Counts one step too few, unless it has read the long text. With a library it searches first."""
        system, seen = body["messages"][0]["content"], [m for m in body["messages"] if m["role"] == "assistant"]
        library, turn = "search_library" in [t["function"]["name"] for t in body["tools"]], len(seen)
        assert library == ("Library:" in system) and "{" not in system.replace("{ram_gb}", "x{")
        if library:
            if turn == 0:
                return tool_call("search_library", {"query": "matrix binary file"}, turn)
            if turn == 1:
                assert "column by column" in body["messages"][-1]["content"]
            turn -= 1
        if turn < 2:
            file = ["mandelbrot.py", "plot.py"][turn]
            text = key("mandelbrot", file)
            if "Many digits:" not in system and file == "mandelbrot.py":
                text += "\nimport numpy as np\nc = np.fromfile('counts.bin', '<u2'); c[c > 0] -= 1; c.tofile('counts.bin')\n"
            return tool_call("write_file", {"name": file, "text": text}, turn)
        return tool_call("finish", {"summary": "done"}, turn)

    def start(*more, build="b1"):
        monkeypatch.setattr(llm.Model, "server_info", lambda self: {"model_path": "/m/Muse-30B.gguf", "modalities": {"vision": True}, "total_slots": 3, "n_ctx": 9000, "build_info": build})
        monkeypatch.setattr(sys, "argv", ["x", "--exam", "code", "--jobs", "2", "--languages", "python", "--tasks", "mandelbrot", "--tries", "1", *more])
        with fake_server(reply) as srv:
            path = config_file(srv.url)
            path = path if path and os.path.exists(str(path)) else os.environ["AGENT_CONFIG"]
            with open(path, encoding="utf-8") as f:
                cfg = json.load(f)
            cfg["library"] = {"zims": [zim]}
            with open(path, "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            h.main()
            return len(srv.requests)
    assert start("--ways", "short") == 3 and "[library]" not in capsys.readouterr().out      # no library is opened if nobody needs it
    folder = tmp_path / "runs" / "help_exam" / "code" / "Muse-30B"
    shutil.move(folder / "short" / "mandelbrot_python_1", tmp_path / "runs" / "code_exam" / "Muse-30B" / "mandelbrot_python_1")        # as if the code exam itself had written it
    path = tmp_path / "runs" / "code_exam" / "Muse-30B" / "mandelbrot_python_1" / "record.json"
    shutil.rmtree(tmp_path / "results")
    record = json.loads(path.read_text())
    record["sources"] = record.pop("files")
    path.write_text(json.dumps(record))
    assert start() == 3 + 4 + 4
    out = capsys.readouterr().out
    assert "4 programs, 1 are there already, 1 of them from the code exam itself" in out and "1 sources: stackoverflow.zim" in out and "short_library, mandelbrot_python_1: done" in out and "1 searches" in out
    assert "| **Right programs** | **0 of 1** | **1 of 1** | **0 of 1** | **1 of 1** |" in out and "| The longer text | 2 of 2 | 0 of 2 | +2 | 25 in 100 |" in out and "| The library | 1 of 2 | 1 of 2 | +0 |" in out
    assert start() == 0                                                                    # it goes on where it stopped
    result = tmp_path / "results" / "help_v1_code_Muse-30B"
    lines = [json.loads(x) for x in (result / "tries.jsonl").read_text().splitlines()]
    assert [r["way"] for r in lines] == list(h.WAYS) and lines[0]["from_the_exam"] and not {"files", "sources"} & set().union(*lines) and lines[2]["searches"][0]["found"] and str(tmp_path) not in json.dumps(lines)
    assert sorted(os.listdir(result / "programs")) == ["long", "long_library", "short_library"] and sorted(os.listdir(result / "programs" / "short_library" / "mandelbrot_python_1")) == ["mandelbrot.py", "plot.py", "transcript.md"]
    assert sorted(os.listdir(result / "programs" / "long" / "mandelbrot_python_1")) == ["mandelbrot.py", "plot.py"] and "matrix binary file" in (result / "programs" / "short_library" / "mandelbrot_python_1" / "transcript.md").read_text()
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["x", "--exam", "code", "--report"])
    h.main()
    assert (result / "summary.md").read_text() in capsys.readouterr().out
    assert start("--ways", "short", build="b2") == 3                                       # another engine: the program of the exam does not count


def test_the_check_needs_no_model(monkeypatch, config_file, zim, capsys):
    path = config_file("http://127.0.0.1:9/v1") or os.environ["AGENT_CONFIG"]
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({**cfg, "library": {"zims": [zim]}}, f)
    monkeypatch.setattr(sys, "argv", ["x", "--exam", "code", "--check"])
    h.main()
    out = capsys.readouterr().out
    assert "sorted by" in out and "short: 369 words" in out and "96 programs" in out


def test_a_task_that_is_not_there(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["x", "--exam", "code", "--tasks", "sudoku"])
    with pytest.raises(SystemExit):
        h.main()
    assert "there is no task sudoku" in capsys.readouterr().err
