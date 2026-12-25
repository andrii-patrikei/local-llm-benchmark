"""evals/code_exam.py and builder.py: the answer key, planted mistakes, the tools, and a whole exam with a fake model."""
import json
import os
import shutil
import sys

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("matplotlib")
import llm  # noqa: E402
import sandbox  # noqa: E402
from builder import Workshop, build  # noqa: E402
from conftest import tool_call  # noqa: E402
from evals import code_exam as e  # noqa: E402
from step6_ideas import make_model  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("bash") or not shutil.which("taskset"), reason="needs Linux")
NEEDS = {"python": "python3", "r": "Rscript", "julia": "julia", "cpp": "g++"}


@pytest.fixture(scope="module")
def mode():
    before = set(sandbox.HIDE)
    yield sandbox.resolve_mode("auto", hide=(e.AGENTS, e.HERE))[0]
    sandbox.HIDE.clear()
    sandbox.HIDE.update(before)


def key(task, lang):
    out = {}
    for name, source in ((f"{task}.{e.LANGUAGES[lang][1]}",) * 2, ("plot.py", f"plot_{task}.py")):
        with open(os.path.join(e.TASKS, "key", source), encoding="utf-8") as f:
            out[name] = f.read()
    return out


@pytest.mark.parametrize("task", list(e.NAMES))
@pytest.mark.parametrize("lang", list(e.LANGUAGES))
def test_the_answer_key_is_right_in_every_language(task, lang, mode, tmp_path):
    if not shutil.which(NEEDS[lang]):
        pytest.skip(f"no {lang} here")
    r = e.test(key(task, lang), str(tmp_path / "t"), task, lang, 2, mode)
    assert r["solved"], r["checks"]
    assert r["warnings"] == 0 and set(r["checks"]) == {"runs", "picture", "numbers"} | ({"map", "nodes", "drawing"} if task == "som" else {"counts", "memory"})


# (task, what is replaced, by what, the checks that must notice it)
MISTAKES = [
    ("som", "som.py", "/ X.std(0) ", "/ X.std(0, ddof=1) ", {"map", "numbers", "drawing"}),
    ("som", "som.py", "3 * (0.5 / 3) ** u", "3 + (0.5 - 3) * u", {"map", "nodes", "numbers", "drawing"}),                      # the trap of the first tests: sigma falls in a straight line
    ("som", "som.py", "(abs(row[b] - row[c]) > 1) | (abs(col[b] - col[c]) > 1)", "abs(row[b] - row[c]) + abs(col[b] - col[c]) > 1", {"numbers"}),          # the diagonal does not count
    ("som", "som.py", "{i},{k}\\n", "{i},{k + 1}\\n", {"nodes", "drawing"}),
    ("som", "som.py", "{row[k]},{col[k]},", "{k // 8},{k % 8},", {"map"}),
    ("som", "som.py", '"max_diff": max_diff', '"max_diff": 0.2', {"numbers"}),
    ("som", "plot.py", 'fig.savefig("map.png")', 'plt.figure(figsize=(9, 5)).savefig("map.png")', {"picture", "drawing"}),
    ("som", "plot.py", 'fig.savefig("map.png")', 'fig.savefig("plot.png")', {"picture"}),
    ("som", "plot.py", 'a.imshow(values, origin="lower", cmap="viridis")', 'a.pcolormesh(range(6), range(9), values)', {"drawing"}),        # shifted by half a cell, as Muse did once
    ("som", "plot.py", 'a.imshow(values, origin="lower", cmap="viridis")', 'a.imshow(values[::-1], origin="lower", cmap="viridis")', {"drawing"}),
    ("som", "plot.py", "np.linalg.norm(W[r, c] - W[q])", "abs(W[r, c, 2] - W[q][2])", {"drawing"}),
    ("som", "plot.py", "label=name", "label=marker", {"drawing"}),
    ("som", "plot.py", "P.append((k % 5 -", "P.append((4 - k % 5 -", {"drawing"}),
    ("mandelbrot", "mandelbrot.py", "f.write(part.astype", "f.write((part - (part > 1)).astype", {"counts"}),                       # one step too few
    ("mandelbrot", "mandelbrot.py", "np.meshgrid(-2 + 2.5 * np.arange(n) / (n - 1)", "np.meshgrid(-2 + 2.5 * np.arange(n) / (n - (n < 99))", {"counts"}),
    ("mandelbrot", "mandelbrot.py", "inside / N**2 * 6.25", "inside / N**2", {"numbers"}),
    ("mandelbrot", "mandelbrot.py", "start, inside = time.time(), 0", "start, inside, big = time.time(), 0, np.ones(170_000_000)", {"memory"}),
    ("mandelbrot", "mandelbrot.py", "start, inside = time.time(), 0", "raise SystemExit(3)", {"runs", "counts", "numbers", "picture"}),
    ("mandelbrot", "plot.py", "np.log1p(np.arange(1001)) / np.log(1001)", "np.arange(1001) / 1000", {"picture"}),
    ("mandelbrot", "plot.py", "color[counts]", "color[counts.T]", {"picture"}),
    ("mandelbrot", "plot.py", "color[0] = 0", "color[0] = 255", {"picture"}),
]


@pytest.mark.parametrize("task, file, old, new, noticed", MISTAKES, ids=[f"{m[1]}:{m[3][:30]}" for m in MISTAKES])
def test_planted_mistakes_are_found(task, file, old, new, noticed, mode, tmp_path):
    if new.startswith("start, inside, big") and not os.path.exists("/proc/self/status"):
        pytest.skip("memory is measured on Linux only")
    sources = key(task, "python")
    assert sources[file].count(old) == 1, old
    sources[file] = sources[file].replace(old, new)
    r = e.test(sources, str(tmp_path / "t"), task, "python", 1, mode)
    assert {k for k, v in r["checks"].items() if v is not True} == noticed and not r["solved"], r["checks"]
    assert str(tmp_path) not in json.dumps(r)


def test_every_try_has_its_own_data_and_the_task_says_all(tmp_path):
    a, b = e.som_answer(1), e.som_answer(2)
    assert not np.array_equal(a["order"], b["order"]) and len({tuple(w) for w in e.flowers()[0][a["start"]]}) == 40
    e.fill(str(tmp_path / "x"), "som", 1)
    assert (tmp_path / "x" / "order.csv").read_text().split()[:3] == ["flower", *map(str, a["order"][:2])] and sorted(os.listdir(tmp_path / "x")) == ["iris.csv", "order.csv", "start.csv"]
    for task in e.NAMES:
        for lang in e.LANGUAGES:
            text = e.task_text(task, lang)
            assert "{language}" not in text and "{note}" not in text and text.rstrip().endswith("python3 plot.py") and f"{task}.{e.LANGUAGES[lang][1]}" in text


# the tools ---------------------------------------------------------------------------------
def test_the_tools_of_the_builder(tmp_path, mode):
    folder = tmp_path / "work"
    folder.mkdir()
    (tmp_path / "secret.txt").write_text("secret")
    shop = Workshop(str(folder), mode, timeout=5, ram_gb=1)

    def call(tool, /, **a):
        return shop.call(tool, json.dumps(a))
    assert "2 lines" in call("write_file", name="a.py", text="x = 1\nprint(x)\n") and "exit code: 0" in call("run", command="python3 a.py")
    assert "changed." in call("edit_file", name="a.py", old="x = 1", new="x = 7") and "\n7\n" in call("run", cmd="python3 a.py")                  # another name for the argument
    assert "0 times" in call("edit_file", name="a.py", old="y = 1", new="") and "2 times" in call("edit_file", name="a.py", old="x", new="z")
    assert "no file b.py" in call("edit_file", name="b.py", old="a", new="b") and "a.py" in call("edit_file", name="b.py", old="a", new="b")
    assert "Missing: text" in call("write_file", name="c.py") and "no tool 'finish'" in call("finish") and "no tool 'rm'" in call("rm") and "valid JSON" in shop.call("run", "{")
    assert "Not allowed" in call("write_file", name="../secret.txt", text="x") and "Not allowed" in call("write_file", name="/tmp/x", text="x")
    os.symlink(tmp_path / "secret.txt", folder / "link.png")                                                  # a program may make links, the tools do not follow them
    assert "Not allowed" in call("write_file", name="link.png", text="x") and "no such PNG" in call("view_image", name="link.png")
    assert (tmp_path / "secret.txt").read_text() == "secret"
    assert "exit code: None" in call("run", command="sleep 9") and "TIMEOUT" in shop.call("run", '{"command": "sleep 9"}')
    draw = "import matplotlib.pyplot as p; p.figure(figsize=({0}, 2)).savefig('{1}.png')"
    call("run", command=f"python3 -c \"{draw.format(3, 'small')}\" && python3 -c \"{draw.format(20, 'wide')}\"")
    assert "next message" in call("view_image", name="small.png") and "too large" in call("view_image", name="wide.png") and "no such PNG" in call("view_image", name="none.png")
    assert [n for n, _ in shop.images] == ["small.png"] and shop.images[0][1].startswith("data:image/png;base64,iVBOR")
    assert shop.count["looks"] == 1 and shop.count["failed_runs"] == 2 and shop.count["runs"] == 5
    assert "view_image" not in [t["function"]["name"] for t in Workshop(str(folder), mode, eyes=False).tools()]


def test_too_much_memory_is_stopped_and_measured(tmp_path, mode):
    shop = Workshop(str(tmp_path), mode, timeout=20, ram_gb=0.4)
    rc, _, _, info = shop.command("python3 -c \"import time; a = bytearray(150 * 2**20); time.sleep(0.5)\"")
    assert rc == 0 and 150 <= info["peak_mb"] < 250
    rc, _, err, info = shop.command("python3 -c \"import time; a = bytearray(900 * 2**20); time.sleep(9)\"")
    assert rc is None and "more than 0.4 GB" in err and info["seconds"] < 8


def test_one_wrong_measurement_does_not_stop_a_program(tmp_path, monkeypatch):
    seen = iter([100.0, 100.0, 100.0, 2400.0, 130.0, 131.0])                     # a program with 130 MB starts four others right in the middle of the third look
    monkeypatch.setattr(sandbox, "ram_used", lambda pid: next(seen, 90.0))
    rc, _, _, info = Workshop(str(tmp_path), "none", ram_gb=2).command("sleep 1")
    assert rc == 0 and info["peak_mb"] == 131.0


def test_the_programs_cannot_see_the_answers(tmp_path, mode):
    if mode != "bwrap":
        pytest.skip("no sandbox here")
    out = Workshop(str(tmp_path), mode).command(f"ls {e.TASKS} {e.RESULTS} {e.AGENTS}; python3 -c 'import llm_tools; print(llm_tools.__name__, \"works\")'; echo $JULIA_NUM_THREADS")[1]
    assert "som" not in out and out.split("\n")[-3:] == ["llm_tools works", "4", ""]


# the work of the model ------------------------------------------------------------------------
class Script:
    """A model that gives the prepared answers one after the other."""

    def __init__(self, *answers, context=100):
        self.answers, self.context, self.seen = list(answers), context, []

    def chat_tools(self, messages, tools, max_tokens):
        self.seen.append(json.loads(json.dumps(messages)))
        a = self.answers.pop(0) if self.answers else ("run", {"command": "true"})
        if isinstance(a, Exception):
            raise a
        calls = [] if isinstance(a, str) else [{"id": "c1", "name": a[0], "arguments_text": json.dumps(a[1])}]
        return {"message": {"role": "assistant", "content": a if isinstance(a, str) else ""}, "tool_calls": calls, "answer": a if isinstance(a, str) else "", "thinking": "",
                "finish_reason": "length" if a == "long" else "stop", "prompt_tokens": self.context, "completion_tokens": 10, "seconds": 0.5, "tokens_per_s": 20}


def test_the_loop_of_the_builder(tmp_path, mode):
    def go(model, **k):
        return build(model, "At most {max_steps} calls, {timeout} s, {ram_gb} GB", "the task", Workshop(str(tmp_path / "w"), mode, timeout=9), str(tmp_path / "t.md"), **k)
    (tmp_path / "w").mkdir()
    m = Script("I think", "long", ("write_file", {"name": "a.txt", "text": "one\ntwo"}), ("run", {"command": "cat a.txt; exit 3"}), ("finish", {"summary": "all good"}))
    r = go(m)
    assert r["said"] == {"summary": "all good"} and (r["finished"], r["summary"], r["turns"], r["steps"], r["tokens"], r["cut_off"], r["runs"], r["failed_runs"], r["end"]) == (True, "all good", 5, 3, 50, 1, 1, 1, "finish")
    assert m.seen[0][0]["content"] == "At most 30 calls, 9 s, 2 GB" and "use a tool" in m.seen[1][-1]["content"] and "cut off" in m.seen[2][-1]["content"]
    assert "exit code: 3" in m.seen[-1][-1]["content"] and "two" in m.seen[-1][-1]["content"]
    text = (tmp_path / "t.md").read_text()
    assert "the task" in text and "## write_file a.txt" in text and "one\ntwo" in text and "exit code: 3" in text
    m = Script()                                                                                             # it never ends by itself
    r = go(m, max_steps=4)
    assert (r["finished"], r["end"], r["steps"], r["runs"]) == (False, "step limit", 5, 4) and "Call finish now" in m.seen[-1][-1]["content"]
    assert go(Script(context=70000))["end"] == "context limit" and go(Script(*["no"] * 9))["end"] == "no tool call"
    assert go(Script(RuntimeError("the request exceeds the available context size")))["end"] == "context limit"
    with pytest.raises(RuntimeError, match="refused"):                                                         # the server is gone: this is no result
        go(Script(RuntimeError("connection refused")))


def test_a_call_that_was_cut_off_does_not_end_the_exam(monkeypatch, fake_server, config_file, tmp_path):
    """Dec 24: an answer of Qwen was cut off in the middle of a file. The half call stayed in the history, the server refused every later request of
    this chat, and the hard exam ended after 17 of 32 checks."""
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    (tmp_path / "w").mkdir()

    def go(reply, gone=False):
        with fake_server(reply) as srv:
            config_file(srv.url)
            model = make_model(llm.load_config(), "coder")
            if gone:
                monkeypatch.setattr(llm.Model, "server_info", lambda self: {"error": "connection refused"})
            return build(model, "", "the task", Workshop(str(tmp_path / "w"), "none"), str(tmp_path / "t.md")), srv.requests

    def cut_off(body, srv):
        turn = sum(m["role"] == "assistant" for m in body["messages"])
        if turn == 0:
            half = tool_call("write_file", {}, 0)
            half["tool_calls"][0]["function"]["arguments"] = '{"name": "a.txt", "text": "one\\ntw'
            return {**half, "_finish": "length"}
        return tool_call("write_file", {"name": "a.txt", "text": "one\ntwo"}, 1) if turn == 1 else tool_call("finish", {"summary": "done"}, turn)
    r, requests = go(cut_off)
    assert (r["end"], r["summary"], r["cut_off"], r["steps"]) == ("finish", "done", 1, 3) and len(requests) == 3 and (tmp_path / "w" / "a.txt").read_text() == "one\ntwo"
    assert requests[1]["messages"][-2]["tool_calls"][0]["function"]["arguments"] == "{}" and "cut off in the middle of this call" in requests[1]["messages"][-1]["content"]
    assert [llm.whole_arguments(x) for x in ('{"a": 1}', '{"a": "', "[1]", "")] == ['{"a": 1}', "{}", "{}", "{}"]

    def strange(body, srv):
        return {"role": "assistant", "content": "something else is wrong", "_code": 500}
    r, requests = go(strange)                                                              # the server answers, but not to this chat: only this chat ends
    assert (r["end"], r["finished"], len(requests)) == ("server error", False, 3) and "something else is wrong" in (tmp_path / "t.md").read_text()
    with pytest.raises(RuntimeError, match="something else"):
        go(strange, gone=True)


def test_a_whole_exam(monkeypatch, fake_server, config_file, tmp_path, capsys, mode):
    if mode != "bwrap":
        pytest.skip("the exam needs the sandbox")
    monkeypatch.setattr(e, "RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(e, "RUNS", str(tmp_path / "runs"))

    def reply(body, srv):
        """Writes the program of the answer key, looks at the picture, ends. Its map in try 2 is wrong."""
        task = body["messages"][1]["content"]
        name = "som" if "organizing" in task else "mandelbrot"
        order = e.som_answer(2)["order"]
        turn = sum(m["role"] == "assistant" for m in body["messages"])
        if turn < 2:
            file = [f"{name}.py", "plot.py"][turn]
            text = key(name, "python")[file]
            if srv.state.get("bad") and file == "som.py":
                text = text.replace("X = (X - X.mean(0))", f"if open('order.csv').read().split()[1:4] == {[str(i) for i in order[:3]]}:\n    X = X + X ** 2\nX = (X - X.mean(0))")
            return tool_call("write_file", {"name": file, "text": text}, turn)
        if turn == 2:
            return tool_call("run", {"command": f"python3 {name}.py && python3 plot.py"}, turn)
        if turn == 3:
            return tool_call("view_image", {"name": "map.png" if name == "som" else "preview.png"}, turn)
        assert body["messages"][-1]["content"][1]["image_url"]["url"].startswith("data:image/png")
        return tool_call("finish", {"summary": "saw it"}, turn)

    def start(model, tries, bad=False, vision=True):
        monkeypatch.setattr(llm.Model, "server_info", lambda self: {"model_path": f"/m/{model}-IQ3_XXS-00001-of-00002.gguf", "modalities": {"vision": vision}, "total_slots": 3})
        monkeypatch.setattr(sys, "argv", ["x", "--tries", str(tries), "--jobs", "2", "--languages", "python"])
        with fake_server(reply) as srv:
            srv.state["bad"] = bad
            config_file(srv.url)
            e.main()
            return len(srv.requests)
    assert start("Muse-30B", 1) == 10
    assert "2 programs, 0 are there already" in capsys.readouterr().out
    assert start("Muse-30B", 2) == 10 and start("Muse-30B", 2) == 0                                          # it goes on where it stopped
    start("Muse-30B", 1)
    assert len((tmp_path / "results" / "code_v1_Muse-30B-IQ3_XXS" / "tries.jsonl").read_text().splitlines()) == 4       # a shorter run later does not throw away results
    capsys.readouterr()
    assert start("Qwen-35B", 2, bad=True) == 20
    text = capsys.readouterr().out
    assert "| **Solved: everything right** | **4 of 4** | **3 of 4** |" in text and "- Qwen-35B-IQ3_XXS, som_python_2: map: the weights are off by" in text
    out = tmp_path / "results" / "code_v1_Qwen-35B-IQ3_XXS"
    assert (out / "summary.md").read_text() in text and (out / "pictures" / "mandelbrot_python_1.jpg").stat().st_size > 10_000
    assert (out / "programs" / "som_python_1" / "som.py").read_text().startswith("import json") and sorted(os.listdir(out / "programs" / "som_python_2")) == ["plot.py", "som.py", "transcript.md"]
    rows = [json.loads(x) for x in (out / "tries.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and rows[0]["looks"] == 1 and rows[0]["max_context"] == 60000 and rows[0]["server"]["total_slots"] == 3 and "sources" not in rows[0] and str(tmp_path) not in json.dumps(rows)
    with pytest.raises(SystemExit, match="cannot see"):
        start("Mole", 1, vision=False)


def test_the_rule(monkeypatch):
    def rows(solved):
        return [{"name": f"{t}_{lang}_{k}", "task": t, "lang": lang, "started": 100.0 * i, "seconds": 150, "tokens": 5000, "end": "finish" if i else "step limit", "model_seconds": 50, "failed_runs": 1, "looks": 1, "finished": True,
                 "test": {"solved": i < solved, "checks": {"runs": True, "numbers": True, "picture": i < solved or "too dark"}, "program_seconds": 1.5, "peak_mb": 80.0, "warnings": 0}}
                for i, (k, t, lang) in enumerate((k, t, lang) for k in (1, 2, 3) for t in e.NAMES for lang in e.LANGUAGES)]
    text = e.report([("Muse-Glimmer", rows(20)), ("Qwen4", rows(22))])
    assert "**Muse solved 20, Qwen 22 of 24: Muse builds.**" in text and "| All numbers right | 24 of 24 | 24 of 24 |" in text and "| Tokens per second in one chat | 100 | 100 |" in text
    assert "| Minutes for all of them, several at the same time | 41 | 41 |" in text and "| SOM, C++ | 1.50 (80) | 1.50 (80) |" in text and "| Stopped by the limit of tool calls or tokens | 1 | 1 |" in text and "too dark" in text
    assert "Qwen builds" in e.report([("Muse-Glimmer", rows(19)), ("Qwen4", rows(22))]) and "builds.**" not in e.report([("Muse-Glimmer", rows(19))]) + e.report([("Muse-Glimmer", rows(8)[:8]), ("Qwen4", rows(8)[:8])])
