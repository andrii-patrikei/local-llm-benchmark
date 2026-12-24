"""step10_improve.py without a model: the judge, the rules for keeping an idea, a full run."""
import json
import os
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

import movement_lab as lab
import sandbox
import som_core
import step10_improve as s10
from conftest import tool_call

pytestmark = pytest.mark.skipif(som_core.lib() is None, reason="needs the compiled loop")
KMEANS = "from movement_lab import kmeans_7 as cluster\n"
SPECTRAL = "from movement_lab import spectral_7\n\n\ndef cluster(Ztr, Zte, seed):\n    return spectral_7(Ztr, Zte, seed)\n"


CUTS = "import numpy as np\n\n\ndef cluster(Ztr, Zte, seed):\n    cut = np.quantile(Ztr[:, 3], [.15, .3, .45, .6, .75, .9])\n" \
       "    return np.digitize(Ztr[:, 3], cut), np.digitize(Zte[:, 3], cut)\n"


def test_judge_counts_like_the_lab(tmp_path, monkeypatch):
    """The same numbers inside the judge and for an agent that calls score() on its data file."""
    j, space = s10.Judge(str(tmp_path / "j"), threads=2, sets=("spectr", "rqa")), {}
    exec(CUTS, space)
    r, old = j.run(CUTS, (1,)), j.run(CUTS, (1,), scale="all")
    want = lab.score(space["cluster"], sets=("spectr", "rqa"), seeds=(1,))   # does not care about the row order
    assert old["ok"] and old["sets"] == pytest.approx({k: want[k] for k in ("spectr", "rqa")})
    s10.write_data(str(tmp_path))
    monkeypatch.chdir(tmp_path)                                            # the agent's folder: every child compared with itself
    want = lab.score(space["cluster"], sets=("spectr", "rqa"), seeds=(1,))
    assert r["ok"] and r["sets"] == pytest.approx({k: want[k] for k in ("spectr", "rqa")}) and r["sets"] != old["sets"]
    assert len(r["child"]) == 54 and np.mean(list(r["child"].values())) == pytest.approx(r["mean"])
    assert j.run(CUTS, (1,)) is r and j.count == 2                         # the second look is free


def test_every_child_is_compared_with_itself(tmp_path):
    X, y, child = s10.features("rqa")
    raw = lab.load("rqa", s10.FILES["dev"])[0]
    k = child == child[0]
    assert np.allclose(X[k].mean(0), 0) and np.allclose(X[k].std(0, ddof=1), 1) and abs(X).max() < 2.5
    assert np.allclose(X[k], (raw[k] - raw[k].mean(0)) / raw[k].std(0, ddof=1))
    small = lab.own_scale(np.array([[1.0, 5.0], [3.0, 5.0], [9.0, 9.0]]), np.array(["a", "a", "b"]))
    assert np.allclose(small, [[-0.5 ** 0.5, 0], [0.5 ** 0.5, 0], [0, 0]])  # a feature that never changes, a child with one recording
    with np.load(s10.write_data(str(tmp_path))) as f:
        assert np.allclose(f["X_rqa"], X) and np.array_equal(f["y"], y)


@pytest.mark.skipif(not sandbox.bwrap_available(), reason="bubblewrap not usable here")
def test_a_scored_program_cannot_read_the_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox, "HIDE", set())
    spy = f"import os\nfrom movement_lab import kmeans_7\nSEEN = os.path.exists({s10.FILES['dev']!r})\n\n\n" \
          "def cluster(Ztr, Zte, seed):\n    if SEEN:\n        raise OSError('the labels are here')\n    return kmeans_7(Ztr, Zte, seed)\n"
    mode, _ = sandbox.resolve_mode("bwrap", hide=[s10.HERE])
    r = s10.Judge(str(tmp_path / "j"), mode, threads=2, sets=("rqa",)).run(spy, (1,))
    assert r["ok"], r["error"]


def test_a_promising_idea_gets_more_seeds():
    """Five seeds turned down the first version of the best idea of Dec 21 (idea 429)."""
    class Fake:
        def __init__(self, gains):
            self.gains, self.calls = gains, []

        def run(self, code, seeds, sets=None):
            self.calls.append((code, list(seeds), sets))
            g = self.gains[(len(self.calls) - 1) // 2] if code == "new" else 0
            return {"ok": True, "mean": 0.9 + g, "child": {str(c): 0.9 + g + 0.01 * ((-1) ** c if code == "new" else 0) for c in range(54)}}
    # the children differ by 0.01 up and down: standard error 0.0014
    for gains, n, last in (((0.01,), 1, 5), ((0.0,), 1, 5), ((0.002, 0.002, 0.002, 0.002), 4, 20), ((0.003, 0.009), 2, 10)):
        j = Fake(gains)
        r = s10.fresh_test(j, "new", "old", 7)
        assert len(j.calls) == 2 * n and r["seeds"] == [1700, 1699 + last] and j.calls[0][2] == lab.SETS
        assert r["diff"] == pytest.approx(np.mean(gains), abs=1e-5)
    seeds = [s for c, ss, _ in j.calls if c == "new" for s in ss]
    assert len(set(seeds)) == 10


def test_judge_closes_the_easy_ways_to_win(tmp_path):
    """The data files hold every child's tasks in the same order: without the shuffling, the
    row number alone scores 100%. An agent that searches for hours finds such things."""
    order = "import numpy as np\n\n\ndef cluster(Ztr, Zte, seed):\n    g = np.array([1, 2, 3, 4, 5, 6, 0, 2])\n" \
            "    return g[np.arange(len(Ztr)) % 8], g[np.arange(len(Zte)) % 8]\n"
    space = {}
    exec(order, space)
    assert lab.score(space["cluster"], sets=("rqa",), seeds=(1,))["mean"] == 1.0
    j = s10.Judge(str(tmp_path), threads=2, sets=("rqa",))
    r = j.run(order, (1,))
    assert not r["ok"] or r["mean"] < 0.4
    peek = "import numpy as np\n\n\ndef cluster(Ztr, Zte, seed):\n    return (Ztr[:, 0] > 0) * 1, (Zte[:, 0] > np.median(Zte[:, 0])) * 1\n"
    assert "other test rows" in j.run(peek, (1,))["error"]
    dice = "import numpy as np\n\n\ndef cluster(Ztr, Zte, seed):\n    return np.random.randint(0, 7, len(Ztr)), np.zeros(len(Zte))\n"
    assert "different groups" in j.run(dice, (1,))["error"]
    table = "MEANS = " + repr([round(0.137 * i, 4) for i in range(1, 40)]) + "\n\n\ndef cluster(Ztr, Zte, seed):\n    return 0\n"
    assert "refused" in j.run(table, (1,))["error"] and "SyntaxError" in j.run("def cluster(:", (1,))["error"]
    import inspect
    assert s10.refuse(inspect.getsource(lab)) is None                      # the lab itself is fine


def test_judge_gives_no_labels_and_reports_crashes(tmp_path):
    j = s10.Judge(str(tmp_path), threads=2, sets=("rqa",))
    peek = "import numpy as np\n\n\ndef cluster(Ztr, Zte, seed):\n    raise ValueError(sorted(set(k[0] for k in np.load('jobs.npz').files)))\n"
    assert "['a', 'b', 's']" in j.run(peek, (1,))["error"]                 # features and seeds, no y
    cheat = "import movement_lab\n\n\ndef cluster(Ztr, Zte, seed):\n    return movement_lab.load('rqa')\n"
    r = j.run(cheat, (1,))
    assert not r["ok"]                                                     # the data file is not there
    many = "import numpy as np\n\n\ndef cluster(Ztr, Zte, seed):\n    return np.arange(len(Ztr)), np.arange(len(Zte))\n"
    assert "at most 7 groups" in j.run(many, (1,))["error"]


def test_compare_is_paired_over_children():
    a, b = {"child": {"x": 0.9, "y": 0.8, "z": 0.7}}, {"child": {"x": 0.8, "y": 0.7, "z": 0.7}}
    c = s10.compare(a, b)
    assert c["diff"] == pytest.approx(0.2 / 3) and (c["better"], c["worse"]) == (2, 0)


def reply(body, srv):
    if "tools" not in body:                                                # the idea writer
        n = srv.state["i"] = srv.state.get("i", 0) + 1
        ideas = [{"title": "spectral grouping", "change": "Cut the neighbour graph of the segments with eigenvectors.", "why": "a"},
                 {"title": "broken", "change": "Return the row number as the group, one for every segment.", "why": "b"}]
        return {"role": "assistant", "content": json.dumps({"ideas": ideas if n == 1 else []})}
    task = body["messages"][1]["content"]
    turn = sum(m["role"] == "assistant" for m in body["messages"])
    if turn == 0:
        code = SPECTRAL if "Title: spectral" in task else "def cluster(Ztr, Zte, seed):\n    return list(range(len(Ztr))), list(range(len(Zte)))\n"
        return tool_call("score", {"code": code, "note": "first version"}, turn)
    return tool_call("finish", {"summary": "done"}, turn)


def test_full_run_keeps_the_good_idea_and_survives_the_broken_one(fake_server, config_file, tmp_path, monkeypatch):
    keep = tmp_path / "keep"
    keep.mkdir()
    (keep / "best.py").write_text(KMEANS)                                  # start from something weaker
    monkeypatch.setattr(s10, "KEEP", str(keep))
    monkeypatch.setattr(s10, "SEARCH_SEEDS", (1,))
    with fake_server(reply) as srv:
        config_file(srv.url)
        monkeypatch.setattr(sys, "argv", ["x", "--ideas", "2", "--agents", "1", "--ideas-from", "coder", "--fresh-seeds", "2", "--no-dice",
                                          "--sandbox", "none", "--judge-threads", "2", "--out", str(tmp_path / "runs")])
        s10.main()
        tools = [r for r in srv.requests if "tools" in r]
    h = [json.loads(x) for x in (keep / "history.jsonl").read_text().splitlines()]
    assert [x["title"] for x in h] == ["spectral grouping", "broken"]
    assert h[0]["accepted"] and h[0]["fresh"]["diff"] > 0.005 and h[0]["fresh"]["seeds"][0] == 1100
    assert h[1]["search"] is None and not h[1]["accepted"]
    assert (keep / "best.py").read_text() == SPECTRAL and (keep / "accepted" / "idea_001.py").exists()
    out = [m["content"] for m in tools[1]["messages"] if m["role"] == "tool"][0]
    assert out.startswith("mean 0.") and "children better / worse" in out and "Score calls left: 2" in out
    run = next((tmp_path / "runs").iterdir())
    text = (run / "summary.md").read_text()
    assert "**yes**" in text and "crashed" in text
    assert "spectral grouping" in (run / "idea_001" / "transcript.md").read_text()
    assert not (run / "idea_001" / "movement_locked.npz").exists()         # the agent never gets the locked children
    # the honest number: one look, written down
    monkeypatch.setattr(sys, "argv", ["x", "--final", "--sandbox", "none", "--judge-threads", "2", "--out", str(tmp_path / "runs")])
    s10.main()
    log = (tmp_path / "locked_log.md").read_text()
    assert "## Look 1" in log and "best.py against robust_map" in log and "(locked_looks/look_1.py)" in log
    assert (tmp_path / "locked_looks" / "look_1.py").read_text() == SPECTRAL


def test_the_dice_play_by_the_same_rules_and_need_no_server(tmp_path, monkeypatch):
    first, code = s10.dice(set())
    second, _ = s10.dice({first["change"]})
    assert second["change"] != first["change"] and s10.refuse(code) is None and "vote_links" in code
    monkeypatch.setattr(s10, "KEEP", str(tmp_path / "keep"))
    monkeypatch.setattr(s10, "SEARCH_SEEDS", (1,))
    rolls = iter([({"title": "dice", "change": "a", "why": "", "by": "dice"}, KMEANS), ({"title": "dice", "change": "b", "why": "", "by": "dice"}, SPECTRAL)])
    monkeypatch.setattr(s10, "dice", lambda done: next(rolls, (None, None)))
    monkeypatch.setattr(s10, "START", CUTS)
    monkeypatch.setattr(sys, "argv", ["x", "--hours", "1", "--agents", "0", "--fresh-seeds", "2", "--sandbox", "none", "--judge-threads", "2",
                                      "--out", str(tmp_path / "runs")])
    s10.main()
    h = [json.loads(x) for x in (tmp_path / "keep" / "history.jsonl").read_text().splitlines()]
    assert [(x["by"], x["accepted"]) for x in h] == [("dice", True), ("dice", True)]
    text = (next((tmp_path / "runs").iterdir()) / "summary.md").read_text()
    assert "| dice (random settings) | 2 | 2 | 2 | 2 |" in text and "| the models | 0 |" in text


def test_an_idea_in_other_words_is_not_built_again(fake_server, config_file, tmp_path, monkeypatch, capsys):
    """The first night built "drop the diagonal" five times."""
    keep = tmp_path / "keep"
    keep.mkdir()
    (keep / "best.py").write_text(KMEANS)
    old = {"id": 7, "by": "coder", "title": "Drop the diagonal", "change": "Set the diagonal of C to zero.", "why": "", "search": 0.88, "search_best": 0.89,
           "accepted": False, "looks": 1, "summary": "No."}
    (keep / "history.jsonl").write_text(json.dumps(old) + "\n")
    monkeypatch.setattr(s10, "KEEP", str(keep))
    monkeypatch.setattr(s10, "SEARCH_SEEDS", (1,))

    def answer(body, srv):
        if "tools" in body:
            return tool_call("finish", {"summary": "Worse in my own tests."})
        user = body["messages"][1]["content"]
        if "New proposal:" in user:
            assert "A: Drop the diagonal. Set the diagonal" in user
            return {"role": "assistant", "content": json.dumps({"same_as": "A" if "self-similarity" in user.split("New proposal:")[1] else ""})}
        srv.state.setdefault("asked", []).append(user)
        n = len(srv.state["asked"])
        ideas = [{"title": f"Remove self-similarity {n}", "change": "Ignore how often a segment meets itself.", "why": "w"}] if n < 3 else \
                [{"title": "Eight groups", "change": "Cut eight groups and join the two that are linked most.", "why": "w"}]
        return {"role": "assistant", "content": json.dumps({"ideas": ideas})}
    with fake_server(answer) as srv:
        config_file(srv.url)
        monkeypatch.setattr(sys, "argv", ["x", "--ideas", "1", "--agents", "1", "--ideas-from", "coder", "--no-dice", "--sandbox", "none", "--judge-threads", "2",
                                          "--out", str(tmp_path / "runs")])
        s10.main()
        asked = srv.state["asked"]
    h = [json.loads(x) for x in (keep / "history.jsonl").read_text().splitlines()]
    assert [x["title"] for x in h] == ["Drop the diagonal", "Eight groups"]
    assert "proposed again" not in asked[0] and 'Remove self-similarity 1: the same as "Drop the diagonal" [-0.0100]' in asked[1]
    rows = [json.loads(x) for x in (next((tmp_path / "runs").iterdir()) / "proposals.jsonl").read_text().splitlines()]
    assert [r["status"] for r in rows[:3]] == ["twin", "twin", "new"] and rows[0]["twin_of"] == "Drop the diagonal"


def test_old_ideas_stay_visible_as_titles():
    old = [{"title": f"idea {i}", "change": "c", "why": "", "by": "coder", "search": 0.88, "search_best": 0.89, "accepted": i == 3, "looks": 1, "summary": "s"} for i in range(60)]
    text = s10.tried_text(old)
    assert "- idea 3 [-0.0100, KEPT]" in text and text.count("The builder says") == 25 and all(f"idea {i}" in text for i in range(60))


def test_idea_writers_see_the_code_of_the_method():
    text = s10.method_text(s10.START)
    for name in ("vote_links", "train_map", "links", "top_vectors", "kmeans", "dist"):
        assert text.count(f"def {name}(") == 1
    assert "def score(" not in text and "def load(" not in text and len(text) < 8000
    assert s10.method_text("def cluster(Ztr, Zte, seed):\n    return 0") == "```python\ndef cluster(Ztr, Zte, seed):\n    return 0\n```"


def test_idea_writers_learn_why_an_idea_failed():
    """Idea 19 of Dec 21: the agent saw that its idea was worse and stopped before calling score."""
    old = {"title": "Rank transform", "change": "Replace values by ranks.", "by": "coder", "search": None, "search_best": 0.89, "accepted": False}
    dropped = {**old, "looks": 0, "summary": "Built it. Worse on three folds. Most likely reason: ranks destroy the size of the outliers."}
    text = s10.tried_text([dropped, {**old, "looks": 2, "summary": ""}, {**old, "looks": 0, "summary": "run failed: timeout"},
                           {**old, "running": True}, {"title": "Next", "change": "Wait."}, {**old, "looks": 1, "search": 0.88, "summary": "No."}])
    lines = text.splitlines()
    assert "dropped by the agent after its own tests" in lines[0] and lines[1] == "  The builder says: Most likely reason: ranks destroy the size of the outliers."
    assert "[crashed]" in lines[2] and "[run failed]" in lines[3] and "[being built]" in lines[4] and "[waiting]" in lines[5]
    assert "[-0.0100 on the search seeds]" in lines[6] and lines[7].endswith("No.")


# short blocks by day -------------------------------------------------------------------
DRIVER = "import sys, step10_improve as s10\ns10.KEEP = sys.argv.pop(1)\ns10.SEARCH_SEEDS = (1,)\ns10.main()\n"
SLOW = "import os, time\nopen('started.txt', 'w').write(str(os.getpid()))\ntime.sleep(3)\nprint('slept well')\n"


def slow_reply(body, srv):
    """Two new ideas each time. The builder first runs a script that takes three seconds."""
    if "tools" not in body:
        if "New proposal:" in body["messages"][1]["content"]:
            return {"role": "assistant", "content": '{"same_as": ""}'}
        srv.state["n"] = n = srv.state.get("n", 0) + 1
        return {"role": "assistant", "content": json.dumps({"ideas": [
            {"title": f"idea {n}{k}", "change": " ".join(f"{k}{n}x{i}" for i in range(9)), "why": "w"} for k in "ab"]})}
    turn = sum(m["role"] == "assistant" for m in body["messages"])
    return [tool_call("run_python", {"code": SLOW, "purpose": "wait"}, 1), tool_call("score", {"code": KMEANS, "note": "n"}, 2),
            tool_call("finish", {"summary": "done"}, 3)][min(turn, 2)]


def wait_until(what, seconds=60):
    end = time.time() + seconds
    while time.time() < end:
        found = what()
        if found:
            return found
        time.sleep(0.05)
    raise AssertionError("it did not happen in time")


@pytest.mark.skipif(os.name != "posix", reason="Ctrl+C for a group of programs")
def test_ctrl_c_ends_a_block_cleanly_and_the_next_one_goes_on(fake_server, config_file, tmp_path):
    keep = tmp_path / "keep"

    def start(name, *args):
        """Like a program in a terminal: Ctrl+C reaches the whole group."""
        return subprocess.Popen([sys.executable, "-c", DRIVER, str(keep), "--agents", "1", "--ideas-from", "coder", "--no-dice", "--batch", "2", "--sandbox", "none",
                                 "--judge-threads", "2", "--out", str(tmp_path / name), *args], cwd=s10.HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, start_new_session=True)

    def history():
        return [json.loads(x) for x in (keep / "history.jsonl").read_text().splitlines()]

    def running(name):
        return wait_until(lambda: [p.read_text() for p in (tmp_path / name).glob("*/idea_*/started.txt") if p.read_text()])[0]
    with fake_server(slow_reply) as srv:
        config_file(srv.url)
        p = start("one", "--hours", "1")
        running("one")
        os.killpg(p.pid, signal.SIGINT)                                    # once: the idea in work is finished
        out = p.communicate(timeout=60)[0]
        assert p.returncode == 0 and "[stop] The ideas in work are finished first" in out
        assert [h["title"] for h in history()] == ["idea 1a"] and history()[0]["looks"] == 1 and history()[0]["search"] is not None
        assert "slept well" in next((tmp_path / "one").glob("*/idea_001/transcript.md")).read_text()
        left = [i["title"] for i in json.loads((keep / "waiting.json").read_text())]
        assert left[0] == "idea 1b"

        p = start("two", "--ideas", "1")                                   # the next block builds what was waiting
        p.communicate(timeout=60)
        assert [h["title"] for h in history()] == ["idea 1a", "idea 1b"]

        p = start("three", "--hours", "1")
        pid = int(running("three"))
        os.killpg(p.pid, signal.SIGINT)
        time.sleep(0.5)
        os.killpg(p.pid, signal.SIGINT)                                    # twice: at once
        t = time.time()
        assert "everything else is saved" in p.communicate(timeout=60)[0] and p.returncode == 130 and time.time() - t < 2
        assert len(history()) == 2 and json.loads((keep / "waiting.json").read_text())

        def gone():
            try:
                return open(f"/proc/{pid}/stat").read().split(")")[1].split()[0] == "Z"
            except OSError:
                return True
        wait_until(gone, 2)                                                # nothing goes on in the background
