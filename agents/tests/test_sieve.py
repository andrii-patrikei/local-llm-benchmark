"""The sieve without a model: what is skipped, the control, the check on the first night, a run of step 10."""
import json
import random
import re
import sys

import numpy as np
import pytest

import sieve
import som_core
import step10_improve as s10
import step11_roles as s11
from conftest import tool_call


def test_the_worst_third_is_skipped():
    G = np.array([[1, -5, 0, -9, 2, -1.0], [0, -4, 1, -8, 1, -2]])
    assert sieve.worst(G) == [3, 1]
    assert sieve.worst(np.vstack([G, np.full(6, np.nan)])) == [3, 1]          # a rater whose answer was lost
    assert sieve.worst(np.full((2, 6), np.nan)) == []                         # nobody could guess: everything is built
    assert sieve.by_luck(0, 8, 40, 120) == pytest.approx(0.0345, abs=1e-3) and sieve.by_luck(8, 8, 40, 120) == pytest.approx(1)
    assert [r["group"] for r in sieve.raters(random.Random(0))] == ["bio", "math", "phys", "arch", "lit"]


def points(user):
    """The guesses of a rater who knows: ideas with "bad" in the title are bad."""
    text = user[user.index("The ideas:"):]
    return {"role": "assistant", "content": json.dumps({"ratings": [
        {"id": int(i), "reason": "r", "points": -8 if "bad" in title else 0.5} for i, title in re.findall(r"^(\d+)\. ([^:]+):", text, re.M)]})}


def night(good, n=120):
    """n ideas of a first night. Every tenth is a gain. good=True: the title tells which ones are bad."""
    out = []
    for i in range(1, n + 1):
        gain = i % 10 == 0
        title = f"idea{i} {'bad' if (i % 2 if good else i % 10 in (0, 1, 2)) else 'fine'}"
        out.append({"id": i, "by": "coder", "title": title, "change": "c", "why": "w", "search": 0.895 if gain else 0.87, "search_best": 0.8944, "looks": 1, "minutes": 3.0,
                    "fresh": {"diff": 0.01, "se": 0.001} if gain else None, "accepted": False, "summary": ""})
    return out


@pytest.mark.parametrize("good", [True, False])
def test_the_check_decides_whether_step_10_uses_the_sieve(good, fake_server, config_file, tmp_path, monkeypatch):
    keep = tmp_path / "keep"
    keep.mkdir()
    (keep / "history.jsonl").write_text("".join(json.dumps(h) + "\n" for h in night(good)))
    monkeypatch.setattr(s10, "setup", lambda name="": setattr(s10, "KEEP", str(keep)))
    monkeypatch.setattr(s10, "KEEP", str(keep))
    monkeypatch.setattr(s11, "rated_before", lambda: {1, 2, 3})                # they led to the rule and must not be used again
    monkeypatch.setattr(sieve, "CHECK", str(tmp_path / "check" / "sieve_check.json"))
    assert not sieve.passed()
    with fake_server(lambda body, srv: points(body["messages"][1]["content"])) as srv:
        config_file(srv.url)
        monkeypatch.setattr(sys, "argv", ["x", "sieve", "--out", str(tmp_path / "roles")])
        s11.main()
        assert len(srv.requests) == 5 * 10 and "0.8950" not in str(srv.requests)
    text = next((tmp_path / "roles").glob("*_sieve/summary.md")).read_text()
    check = json.loads((tmp_path / "check" / "sieve_check.json").read_text())
    assert check["ideas"] == 117 and check["gains"] == 12 and sieve.passed() is good
    assert check["gains_lost"] == 0 if good else check["gains_lost"] > 3
    assert ("**Passed.**" in text) is good and ("**Not passed.**" in text) is not good


@pytest.mark.skipif(som_core.lib() is None, reason="needs the compiled loop")
def test_step10_builds_the_good_ideas_and_one_of_four_bad_ones(fake_server, config_file, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(s10, "KEEP", str(tmp_path / "keep"))
    monkeypatch.setattr(s10, "START", "from movement_lab import kmeans_7 as cluster\n")
    monkeypatch.setattr(s10, "SEARCH_SEEDS", (1,))

    def reply(body, srv):
        if "tools" in body:
            return tool_call("finish", {"summary": "Not better."})
        user = body["messages"][1]["content"]
        if "Guess the effect" in user:
            assert "\nYOUR FIELD" in user and "general" not in user
            return points(user)
        if "New proposal:" in user:
            return {"role": "assistant", "content": '{"same_as": ""}'}
        srv.state.setdefault("asked", []).append(user)
        n = len(srv.state["asked"])
        ideas = [{"part": "links", "principle": "p", "title": f"{'bad' if k == 'b' and n % 3 else 'fine'} {n}{k}", "change": " ".join(f"{k}{n}x{i}" for i in range(9)), "why": "w"} for k in "ab"]
        return {"role": "assistant", "content": json.dumps({"view": "v", "ideas": ideas})}

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["x", "--agents", "1", "--ideas-from", "coder", "--no-dice", "--roles", "all", "--sandbox", "none", "--judge-threads", "2",
                                          "--out", str(tmp_path / "runs"), *args])
        s10.main()
    with fake_server(reply) as srv:
        config_file(srv.url)
        run("--sieve", "on", "--ideas", "9")
        asked = srv.state["asked"]
        first = [json.loads(x) for x in (tmp_path / "keep" / "history.jsonl").read_text().splitlines()]
        n = len(asked)
        run("--sieve", "off", "--ideas", "1")
        later = srv.state["asked"][n:]
    # 12 ideas, 4 of them bad: 8 are built, and one of the 4 as a control
    assert [h["sieve"] for h in first].count("passed") == 8 and [h["sieve"] for h in first].count("control") == 1
    assert all(("bad" in h["title"]) == (h["sieve"] == "control") for h in first) and first[0]["guess"] in (0.5, -8.0) and "view" not in first[0]
    out = capsys.readouterr().out
    assert "[sieve] on" in out and "[sieve] 12 ideas judged, 3 not built: bad" in out and "[sieve] off" in out
    runs = sorted((tmp_path / "runs").iterdir())
    written = [json.loads(x) for x in (runs[0] / "proposals.jsonl").read_text().splitlines()]
    assert [w["status"] for w in written[:12]].count("skipped") == 3 and written[0]["view"] == "v"
    text = (runs[0] / "summary.md").read_text()
    assert "## Did the sieve throw away good ideas?" in text and "| good enough | 8 | 8 (100%) |" in text and "with the sieve" in text
    skipped = sum(json.loads(x)["status"] == "skipped" for r in runs for x in (r / "proposals.jsonl").read_text().splitlines())        # on a busy machine a second round fits in
    assert skipped >= 3 and f"{skipped} ideas were not built" in (tmp_path / "keep" / "experts.md").read_text().split("## Did the sieve")[1]
    if later:                                                              # the next run still knows what was skipped
        assert later[0].count("[judged to be worse, not built]") >= 3
    left = json.loads((tmp_path / "keep" / "waiting.json").read_text()) if (tmp_path / "keep" / "waiting.json").exists() else []
    assert all("title" in i for i in left)
