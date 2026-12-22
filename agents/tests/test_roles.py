"""Expert roles without a model: files, turns and comparison (roles.py), the two quick tests
(step11_roles.py) and a run of step 10 in which the experts have the ideas."""
import json
import random
import re
import sys

import numpy as np
import pytest

import roles
import som_core
import step10_improve as s10
import step11_roles as s11
from conftest import tool_call


# roles.py -----------------------------------------------------------------------------
def test_every_field_has_at_least_three_researchers_of_the_same_length():
    r = roles.load()
    size = {f: sum(x["group"] == f for x in r.values()) for f in (*roles.FIELDS, "general")}
    assert size["general"] == 1 and min(size[f] for f in roles.FIELDS) >= 3 and size["bio"] == 7
    for x in r.values():
        assert x["title"] and x["source"] and set(x) == {"name", "title", "group", "source", "text"}
        if x["group"] != "general":                                       # nobody wins by a longer text
            assert 80 <= len(x["text"].split()) <= 140 and x["text"].count("\n- ") in (5, 6), x["name"]
    text = " ".join(x["text"] for x in r.values()).lower()
    assert not [w for w in ("spectral", "k-means", "median filter", "vote_links", "movement_lab", "iris") if w in text]    # a way of seeing, no recipes


def test_the_control_always_plays_and_gets_more_turns():
    t = roles.teams("all")
    assert list(t) == ["general", "bio", "math", "phys", "arch", "lit"] and len(t["bio"]) == 7
    assert roles.shares(t) == {"general": 2, "bio": 1, "math": 1, "phys": 1, "arch": 1, "lit": 1}
    each = roles.teams("bio:each,math_graphs")
    assert len(each) == 9 and [r["name"] for r in each["math_graphs"]] == ["math_graphs"] and roles.shares(each)["general"] == 3
    short = roles.teams("phys,phys:name")
    assert [r["text"] for r in short["phys (name only)"]] == ["", "", ""] and all(r["text"] for r in short["phys"])
    assert roles.field_text(short["phys (name only)"][0]) == "YOUR FIELD: you are a physicist (springs, flow and diffusion)."
    for bad in ("chemistry", "bio:often"):
        with pytest.raises(SystemExit):
            roles.teams(bad)


def test_turns_are_fair_in_every_round():
    turns = roles.Turns(roles.teams("all"), seed=3)
    got = [turns.next() for _ in range(7 * 21)]
    for k in range(21):
        names = [team for team, _ in got[7 * k:7 * k + 7]]
        assert names.count("general") == 2 and len(set(names)) == 6
    bio = [r["name"] for team, r in got if team == "bio"]
    assert sorted(bio.count(n) for n in set(bio)) == [3] * 7              # every biologist three times
    assert [t for t, _ in got[:7]] != [t for t, _ in got[7:14]]           # not always the same order


def built(team, role, gain, fresh=None, accepted=False, part="links"):
    return {"team": team, "role": role, "part": part, "search": None if gain is None else 0.89 + gain / 100, "search_best": 0.89,
            "fresh": None if fresh is None else {"diff": fresh, "se": 0.002}, "accepted": accepted, "looks": 1}


def test_table_counts_hits_against_the_general_writer():
    rows = [built("general", "general", -1) for _ in range(18)] + [built("general", "general", 1, 0.001), built("general", "general", 1, 0.003)]
    rows += [built("bio", "bio_cells", 1, 0.004) for _ in range(10)] + [built("bio", "bio_cells", None)] * 10 + [built("lit", "lit_metaphor", 2, 0.01, True)]
    rows += [{"by": "dice", "search": 0.9, "search_best": 0.89, "fresh": None}]
    L = roles.table(rows, [{"team": "bio", "status": "repeat"}, {"team": "bio", "status": "new"}])
    line = {x.split(" | ")[0].strip("| "): [c.strip() for c in x.strip("| ").split(" | ")] for x in L if x.startswith("|")}
    assert line["general"][3:5] == ["20", "**1** (5%)"] and line["bio"][1:5] == ["2", "1", "20", "**10** (50%)"]
    assert line["all experts"][3:6] == ["21", "**11** (52%)", "1"]
    assert float(line["bio"][-1]) == pytest.approx(roles.fisher(10, 20, 1, 20), abs=1e-3) and float(line["bio"][-1]) < 0.01
    assert L[2].startswith("| lit") and "only 1 built ideas" in L[-1]
    assert roles.table([{"by": "coder", "search": 0.9, "search_best": 0.89}]) == []
    assert roles.fisher(3, 10, 3, 10) == 1 and roles.fisher(1, 9, 11, 14) == pytest.approx(0.002759, abs=2e-5)     # textbook example 1/9 against 11/14


def test_planning_table_shows_what_one_night_can_prove():
    small, big = roles.power(42, 90, 0.1, 0.3, 0.01), roles.power(128, 260, 0.1, 0.3, 0.01)
    assert 0.4 < small < 0.75 and big > 0.95 and roles.power(100, 100, 0.1, 0.1, 0.05) < 0.06
    assert roles.plan(300)[0].startswith("300 built ideas, 5 teams: 90 from the general writer, 42 from each team")


# step 11 ------------------------------------------------------------------------------
def test_pairs_and_right_order():
    ideas = [built("", "", g) for g in (-3, -1, -0.8, 1)] + [built("", "", None) | {"looks": 0, "summary": "worse"}]
    W = s11.pairs(ideas)
    assert W.sum() == 6 and W[3, 4] == 1 and W[4].sum() == 0 and W[0, 4] == 0    # -1 and -0.8 are too close; the dropped idea loses only against a gain
    truth = np.array([-3, -1, -0.8, 1, -5.0])
    assert s11.right_order(W, truth) == 1 and s11.right_order(W, -truth) == 0 and s11.right_order(W, np.zeros(5)) == 0.5
    ideas[3]["search_best"] = 0.90                                        # another method to beat: not comparable
    assert s11.pairs(ideas)[3].sum() == 0
    assert s11.effect(built("", "", None)) is None                        # crashed: says nothing about the idea


def fake_ideas(names):
    return json.dumps({"view": "v", "ideas": [{"part": "links", "principle": "p", "title": n, "change": " ".join(f"{n}{i}" for i in range(12)), "why": "w"} for n in names]})


def quick(monkeypatch, tmp_path, *argv):
    monkeypatch.setattr(sys, "argv", ["x", *argv, "--out", str(tmp_path / "roles")])
    s11.main()
    return next((tmp_path / "roles").iterdir())


def test_write_counts_really_different_ideas(fake_server, config_file, tmp_path, monkeypatch):
    """The general writer has one idea in ever new words, the experts have new ones."""
    monkeypatch.setattr(s10, "KEEP", str(tmp_path / "keep"))

    def reply(body, srv):
        system, user = (m["content"] for m in body["messages"])
        srv.state["n"] = n = srv.state.get("n", 0) + 1
        if "New proposal:" in user:
            assert "expert" not in user and "general" not in user
            return {"role": "assistant", "content": json.dumps({"same_as": "A" if "New proposal: same" in user else ""})}
        assert "part" in system and user.rstrip().endswith("Propose exactly 1 new ideas.")
        field = user[user.index("YOUR FIELD"):]
        return {"role": "assistant", "content": fake_ideas([("same" if "without a special field" in field else "fresh") + str(n)])}
    with fake_server(reply) as srv:
        config_file(srv.url)
        run = quick(monkeypatch, tmp_path, "write", "--rounds", "1", "--batch", "1")
    text = (run / "summary.md").read_text()
    assert "| general writer | 21 | 0 | 20 | **1** (5%) |" in text and "| experts, full role | 21 | 0 | 0 | **21** (100%) |" in text
    assert "| experts, only the name | 21 | 0 | 0 | **21** (100%) |" in text and "| links | 1 | 21 | 21 |" in text
    assert len((run / "ideas.jsonl").read_text().splitlines()) == 63 and "**bio_cells: fresh" in (run / "ideas.md").read_text()
    assert (run / "ideas.md").read_text().count("**bio_cells:") == 1        # the ideas of the full roles, for reading


def test_rate_finds_the_one_who_knows_and_shows_no_results(fake_server, config_file, tmp_path, monkeypatch):
    keep = tmp_path / "keep"
    keep.mkdir()
    rng = random.Random(1)
    gain = {i: rng.choice([-8, -4, -2, -1, 0, 1]) for i in range(1, 37)}
    rows = [{"id": 0, "by": "dice", "title": "dice", "change": "x", "why": "", "search": 0.8944, "search_best": 0.8831, "accepted": True, "looks": 1}]
    rows += [{"id": i, "by": "coder", "title": f"idea{i}", "change": "c", "why": "w", "search": round(0.8944 + g / 100, 5), "search_best": 0.8944,
              "fresh": {"diff": 0.01, "se": 0.001} if g > 0 else None, "accepted": False, "looks": 1, "summary": ""} for i, g in gain.items()]
    (keep / "history.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (keep / "accepted").mkdir()
    (keep / "accepted" / "idea_000.py").write_text("# the kept setting\n")
    monkeypatch.setattr(s10, "KEEP", str(keep))

    def reply(body, srv):
        user = body["messages"][1]["content"]
        assert "# the kept setting" in user and "on the search seeds" not in user and "0.9044" not in user
        shown = re.findall(r"^(\d+)\. idea(\d+):", user, re.M)
        knows = "graphs and networks" in user
        return {"role": "assistant", "content": json.dumps({"ratings": [{"id": int(k), "reason": "r", "points": gain[int(i)] if knows else random.random()} for k, i in shown]})}
    with fake_server(reply) as srv:
        config_file(srv.url)
        run = quick(monkeypatch, tmp_path, "rate")
        assert len(srv.requests) == 42 * 3                                # 36 ideas in 3 batches, 21 experts and 21 times the general writer
    text = (run / "summary.md").read_text()
    first = text[text.index("| Expert | Pairs in the right order |"):].splitlines()[2]
    assert first == "| math_graphs | 100% |" and "100% of the guesses usable" in text
    assert "The best of the 21 experts: 100%" in text and len((run / "ratings.jsonl").read_text().splitlines()) == 42


def test_rate_needs_a_night_of_ideas(tmp_path, monkeypatch):
    monkeypatch.setattr(s10, "KEEP", str(tmp_path))
    with pytest.raises(SystemExit, match="Only 0 built ideas"):
        quick(monkeypatch, tmp_path, "rate")


# step 10 with roles -------------------------------------------------------------------
@pytest.mark.skipif(som_core.lib() is None, reason="needs the compiled loop")
def test_step10_with_roles_notes_who_had_the_idea_and_does_not_tell_the_builder(fake_server, config_file, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(s10, "KEEP", str(tmp_path / "keep"))
    monkeypatch.setattr(s10, "START", "from movement_lab import kmeans_7 as cluster\n")
    monkeypatch.setattr(s10, "SEARCH_SEEDS", (1,))

    def reply(body, srv):
        if "tools" in body:
            return tool_call("finish", {"summary": "Not better. Most likely reason: none."})
        if "New proposal:" in body["messages"][1]["content"]:              # is it an earlier idea in other words?
            return {"role": "assistant", "content": '{"same_as": ""}'}
        srv.state["n"] = n = srv.state.get("n", 0) + 1
        return {"role": "assistant", "content": fake_ideas([f"first{n}", f"second{n}"] if n != 2 else ["first1"])}    # the second writer repeats
    with fake_server(reply) as srv:
        config_file(srv.url)
        monkeypatch.setattr(sys, "argv", ["x", "--ideas", "4", "--agents", "1", "--ideas-from", "coder", "--no-dice", "--roles", "all", "--sandbox", "none",
                                          "--judge-threads", "2", "--out", str(tmp_path / "runs")])
        s10.main()
        asked = [r["messages"][1]["content"] for r in srv.requests if "tools" not in r and "New proposal:" not in r["messages"][1]["content"]]
        told = " ".join(str(m["content"]) for r in srv.requests if "tools" in r for m in r["messages"])
    h = [json.loads(x) for x in (tmp_path / "keep" / "history.jsonl").read_text().splitlines()]
    known = roles.load()
    assert len(h) == 4 and all(known[x["role"]]["group"] == x["team"] and x["part"] == "links" and x["by"] == "coder" for x in h)
    assert all("YOUR FIELD: you are a" in a and "Propose exactly 2 new ideas." in a for a in asked)
    assert "YOUR FIELD" not in told and not [r["title"] for r in known.values() if r["title"] in told]
    run = next((tmp_path / "runs").iterdir())
    text = (run / "summary.md").read_text()
    assert "## Who had the good ideas?" in text and "| Role | Proposed |" in text and "Do not rank yet" in text
    status = [json.loads(x)["status"] for x in (run / "proposals.jsonl").read_text().splitlines()]
    assert status[:3] == ["new", "new", "repeat"] and "0 new, 1 tried before" in capsys.readouterr().out
