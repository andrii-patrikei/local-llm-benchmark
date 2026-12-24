"""experiments/idea_race.py with a fake model: ideas, builds, a call without ideas, stop and go on, the names, the comparison."""
import json
import os
import sys

import pytest

import sandbox
import som_core
import step10_improve as s10
from conftest import AGENTS, tool_call
from experiments import idea_race as r
from experiments.cloud_ideas import compare
from test_improve import KMEANS, SPECTRAL

pytestmark = pytest.mark.skipif(som_core.lib() is None, reason="needs the compiled loop")
CHANGES = {"good": "cut the graph of all recordings with eigenvectors", "bad": "return a single number", "same": "leave each line exactly where it stands today",
           "late": "something else that nobody has thought of before"}


def reply(body, srv):
    if "tools" not in body:                                                    # the idea writer: two ideas, nothing, two ideas
        srv.state["n"] = n = srv.state.get("n", 0) + 1
        pair = [("good", "bad"), (), ("same", "late")][min(n, 3) - 1]
        ideas = [{"title": t, "change": CHANGES[t], "why": "w", "part": "groups", "principle": "p"} for t in pair]
        return {"role": "assistant", "content": json.dumps({"view": "v", "ideas": ideas}) if pair else "no idea", "reasoning_content": "I looked at /home/somebody/x on 100.99.1.2"}
    turn, task = sum(m["role"] == "assistant" for m in body["messages"]), body["messages"][1]["content"]
    if turn:
        return tool_call("finish", {"summary": "done, a guess"}, turn)
    code = SPECTRAL if "Title: good" in task else KMEANS if "Title: same" in task else "def cluster(Ztr, Zte, seed):\n    return 1\n"
    return tool_call("score", {"code": code, "note": "a"}, turn)


@pytest.fixture
def race(tmp_path, monkeypatch, config_file):
    data = tmp_path / "cloud_ideas"
    (data / "programs").mkdir(parents=True)
    (data / "programs" / "start.py").write_text(KMEANS)
    (data / "models" / "opus").mkdir(parents=True)
    (data / "compare.py").write_text("import sys\nopen(__file__ + '.called', 'a').write(' '.join(sys.argv[1:]) + '\\n')\n")
    monkeypatch.setattr(r, "DATA", str(data))
    monkeypatch.setattr(r, "RUNS", str(tmp_path / "runs"))
    monkeypatch.setattr(r, "RULES", {**r.RULES, "fresh_seeds": 2, "max_fresh": 2})
    monkeypatch.setattr(r, "old_code", lambda: AGENTS)                         # the old commit is not there in a shallow clone
    monkeypatch.setattr(s10, "SEARCH_SEEDS", (1,))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sandbox, "_paths_to_show", sandbox._paths_to_show)

    def start(name, ideas, url):
        config_file(url)
        monkeypatch.setattr(sys, "argv", ["x", name, "--ideas", str(ideas), "--sandbox", "none", "--judge-threads", "2"])
        r.main()
        return r.read(str(data / "models" / name.lower() / "history.jsonl"))
    start.data = data
    return start


def test_a_race_goes_on_where_it_stopped(race, fake_server, tmp_path, capsys):
    before = max(h["id"] for h in s10.read_history())
    with fake_server(reply) as srv:
        for n in range(1, 9):                                                  # Ctrl+C leaves the folders of the judge behind
            (tmp_path / "runs" / "idea_race" / "tiny" / "judge" / f"judge_{n:03d}").mkdir(parents=True)
        assert len(race("Tiny", 1, srv.url)) == 1
        asked = len(srv.requests)
        assert len(race("Tiny", 1, srv.url)) == 1 and len(srv.requests) == asked                 # nothing is done twice
        h = race("Tiny", 4, srv.url)
        assert [(x["title"], x["id"] - before, x["accepted"]) for x in h] == [("good", 1, True), ("bad", 2, False), ("same", 3, False), ("late", 4, False)]
        writer = [q for q in srv.requests if "tools" not in q]
    assert len(writer) == 3 and writer[0]["max_tokens"] == r.IDEA_TOKENS and "chat_template_kwargs" not in writer[0]        # it may think
    assert "you are a neuroscientist" in writer[0]["messages"][1]["content"] and "- good: cut the graph" in writer[2]["messages"][1]["content"]
    assert h[0]["fresh"]["seeds"] == [1000 + 100 * h[0]["id"], 1001 + 100 * h[0]["id"]] and h[1]["search"] is None and h[2]["search"] < h[2]["search_best"]
    out = race.data / "models" / "tiny"
    assert (out / f"idea_{h[0]['id']}" / "kept.py").read_text() == SPECTRAL and "| good |" in (out / "summary.md").read_text()
    props = r.read(str(out / "proposals.jsonl"))
    assert [(p["call"], p["status"]) for p in props] == [(1, "new"), (1, "new"), (2, "new"), (2, "new")]
    text = (out / "writer" / "call_02.md").read_text()
    assert "no idea" in text and "~/x on 100.x.x.x" in text and "somebody" not in text            # nothing private goes into git
    assert (race.data / "compare.py.called").read_text() == "--quiet\n" * 3
    said = capsys.readouterr().out
    assert "Tiny: 1 real gains in 4 ideas, 1 kept" in said and "By the rule" not in said


def test_a_name_belongs_to_one_model(race, fake_server):
    with fake_server(reply) as srv:
        with pytest.raises(SystemExit, match="another run"):
            race("Opus", 1, srv.url)
        race("Tiny", 1, srv.url)
        card = race.data / "models" / "tiny" / "model.json"
        card.write_text(card.read_text().replace("fake.gguf", "other.gguf"))
        with pytest.raises(SystemExit, match="another name"):
            race("Tiny", 2, srv.url)


def test_the_rule_is_the_one_in_the_text():
    def done(k, n):
        return [{"fresh": {"diff": 0.01, "se": 0.004} if i < k else None, "accepted": False} for i in range(n)]
    assert "clearly better" in r.verdict("x", done(3, 20)) and "not clearly" not in r.verdict("x", done(3, 20))
    assert "not clearly better" in r.verdict("x", done(2, 20)) and "By the rule" not in r.verdict("x", done(3, 12))


def test_the_comparison_takes_calls_with_fewer_ideas():
    role = {"role": "general", "change": "c"}
    block = [{"title": t, "status": "new", **role} for t in "abcd"]
    race = [{"title": "e", "status": "repeat", "call": 1, **role}, {"title": "", "status": "nothing", "call": 2, **role}]
    assert [len(c) for c in compare.calls(block)] == [2, 2] and [len(c) for c in compare.calls(race)] == [1, 1]
    done = [{"title": "a", "change": "c", "search": 0.9, "search_best": 0.89, "fresh": {"diff": 0.01, "se": 0.001}}]
    L = compare.side_by_side([("Q, PC", done, block), ("M, small, PC", [], race), ("old", [], [])], prompts=3 - 1)
    assert L[0] == "| Role in the prompt | Q | M, small |"
    assert L[2] == "| general | a (**+1.00**)<br>b | e (not built, had it before) |" and L[3] == "| general | c<br>d | no usable answer |"


def test_the_order_of_the_roles_is_the_order_of_the_block():
    block = compare.calls(compare.read(compare.RESULTS, "improve_runs", compare.BLOCK3, "proposals.jsonl"))
    assert [c[0]["role"] for c in block[:len(r.ORDER)]] == r.ORDER
    assert all(os.path.exists(os.path.join(AGENTS, "prompts", "experts", role + ".md")) for role in r.ORDER)
