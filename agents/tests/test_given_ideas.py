"""experiments/given_ideas.py with a fake Qwen: two ideas, two tries, stop and go on, the table."""
import json
import sys

import pytest

import som_core
import step10_improve as s10
from conftest import tool_call
from experiments import given_ideas as g
from test_improve import KMEANS, SPECTRAL

pytestmark = pytest.mark.skipif(som_core.lib() is None, reason="needs the compiled loop")


def reply(body, srv):
    turn = sum(m["role"] == "assistant" for m in body["messages"])
    if turn:
        return tool_call("finish", {"summary": "done"}, turn)
    return tool_call("score", {"code": SPECTRAL if "Title: good" in body["messages"][1]["content"] else "def cluster(Ztr, Zte, seed):\n    return 1\n", "note": "a"}, turn)


def test_given_ideas_are_built_by_the_rules_and_go_on_after_a_stop(fake_server, config_file, tmp_path, monkeypatch, capsys):
    (tmp_path / "programs").mkdir()
    (tmp_path / "programs" / "start.py").write_text(KMEANS)
    ideas = [{"id": n, "title": t, "change": "c", "why": "w", "base": "programs/start.py"} for n, t in ((105, "good"), (106, "bad"))]
    (tmp_path / "four_ideas.json").write_text(json.dumps(ideas))
    (tmp_path / "builds.jsonl").write_text(json.dumps({"id": 105, "title": "good", "by": "opus", "search": 0.93, "search_best": 0.89, "fresh": {"diff": 0.0119, "se": 0.002}, "kept": True}) + "\n")
    monkeypatch.setattr(g, "DATA", str(tmp_path))
    monkeypatch.setattr(g, "RULES", {**g.RULES, "fresh_seeds": 2, "max_fresh": 2})
    monkeypatch.setattr(s10, "SEARCH_SEEDS", (1,))
    keep = s10.KEEP

    def start(*more):
        monkeypatch.setattr(sys, "argv", ["x", "--agents", "1", "--sandbox", "none", "--judge-threads", "2", "--out", str(tmp_path / "runs"), *more])
        g.main()
        return [json.loads(x) for x in (tmp_path / "qwen_builds.jsonl").read_text().splitlines()]
    with fake_server(reply) as srv:
        config_file(srv.url)
        rows = start("--repeats", "1")
        assert [(r["id"], r["try"], r["kept"]) for r in rows] == [(105, 1, True), (106, 1, False)]
        assert rows[0]["fresh"]["seeds"] == [11500, 11501] and rows[0]["code"] == SPECTRAL                    # the fresh seeds of the comparison
        assert rows[1]["search"] is None and rows[1]["fresh"] is None
        asked = len(srv.requests)
        assert len(start("--repeats", "1")) == 2 and len(srv.requests) == asked                              # nothing is done twice
        assert "mean 0." in str(srv.requests[1]["messages"][-1]["content"])
    text = capsys.readouterr().out
    assert "| good | +1.19 kept | - | - | " in text and " kept |" in text and "| bad | - | - | - | nothing that runs |" in text
    assert "1 of 2 tries kept" in text and s10.KEEP == keep
