"""step6_ideas.py without any model: parsing, duplicates, checker scoring, full run."""
import csv
import glob
import json
import os
import sys

import step6_ideas as s6


def test_mark_duplicates_by_word_overlap():
    ideas = [{"hypothesis": "A 6x6 grid lowers QE over seeds 0-9."},
             {"hypothesis": "A 6x6 grid lowers the QE over seeds 0-9."},
             {"hypothesis": "Sigma ending at 1.0 lowers topographic error."}]
    tested = [("Sigma ending at 1.0 lowers topographic error over 20 seeds.", "SUPPORTED")]
    how = s6.mark_duplicates(ideas, tested)
    assert how == "word overlap"
    assert [i["dup_of"] for i in ideas] == [None, 0, None]
    assert ideas[2]["near_tested"].startswith("Sigma ending")
    assert ideas[0]["near_tested"] == ""


def test_worth_testing_needs_all_checks():
    base = {"dup_of": None, "near_tested": "",
            "check": {"ok": True, "testable": True, "new": True, "specific": 1}}
    assert s6.worth_testing(base)
    for k, v in (("testable", False), ("new", False), ("specific", 0)):
        bad = json.loads(json.dumps(base))
        bad["check"][k] = v
        assert not s6.worth_testing(bad)
    assert not s6.worth_testing({**base, "dup_of": 0})


def reply(body, srv):
    system = body["messages"][0]["content"]
    if "You review hypotheses" in system:              # checker
        h = body["messages"][1]["content"]
        conf = 0.4 if "6x6" in h else 0.9
        return {"role": "assistant", "content": json.dumps(
            {"testable": "season" not in h, "how": "train_som rows=6", "new": True,
             "repeats": "", "specific": 2, "interest": 1,
             "predicted_verdict": "supported", "confidence": conf})}
    user = body["messages"][1]["content"]
    role = user.split("Your role: ")[1].split(". Propose")[0]       # role comes last
    if "minimalist" in role:
        return {"role": "assistant", "content": "I cannot decide."}     # broken answer
    ideas = [{"hypothesis": "A 6x6 grid lowers QE over seeds 0-9.", "prediction": "lower", "why": "x"},
             {"hypothesis": f"Data from another season separates species better ({role[:10]}).",
              "prediction": "better", "why": "y"}]
    return {"role": "assistant", "content": "```json\n" + json.dumps({"ideas": ideas}) + "\n```"}


def test_full_run_on_fake_server(fake_server, config_file, tmp_path, monkeypatch):
    with fake_server(reply) as srv:
        config_file(srv.url)
        monkeypatch.setattr(sys, "argv", [
            "step6_ideas.py", "--roles", "skeptic,curious one,minimalist",
            "--per-role", "2", "--no-embed", "--out", str(tmp_path), "--tag", "t"])
        s6.main()
    out = glob.glob(os.path.join(str(tmp_path), "t_*"))[0]
    rows = list(csv.DictReader(open(os.path.join(out, "ideas.csv"), encoding="utf-8")))
    assert len(rows) == 4                                  # 2 roles x 2, minimalist broken
    assert sum(r["dup_of"] == "" for r in rows) == 2       # both ideas are said twice
    queue = json.load(open(os.path.join(out, "queue.json"), encoding="utf-8"))
    assert [q["hypothesis"] for q in queue] == ["A 6x6 grid lowers QE over seeds 0-9."]
    assert queue[0]["checker_predicts"] == "SUPPORTED"
    summary = open(os.path.join(out, "summary.md"), encoding="utf-8").read()
    assert "minimalist (no usable answer)" in summary
    checker_calls = [r for r in srv.requests if "You review" in r["messages"][0]["content"]]
    assert len(checker_calls) == 2                         # duplicates are not checked
    assert all(r["chat_template_kwargs"] == {"enable_thinking": False} for r in checker_calls)
    researcher_user = [r for r in srv.requests if "You review" not in r["messages"][0]["content"]][0]
    assert "Already tested by the team" in researcher_user["messages"][1]["content"]


def test_no_check_needs_no_checker(fake_server, config_file, tmp_path, monkeypatch):
    with fake_server(reply) as srv:
        path = config_file(srv.url)
        cfg = json.load(open(path))
        cfg["coder"]["url"] = "http://127.0.0.1:9/v1"       # checker down: fine with --no-check
        json.dump(cfg, open(path, "w"))
        monkeypatch.setattr(sys, "argv", ["step6_ideas.py", "--roles", "skeptic", "--no-check",
                                          "--no-embed", "--out", str(tmp_path)])
        s6.main()
    assert glob.glob(os.path.join(str(tmp_path), "*", "summary.md"))


def test_shared_prompt_part_is_identical_for_every_role():
    """The role is at the end, so a one-slot server can reuse the long shared start."""
    import step6_ideas as s6

    class Rec:
        def __init__(self):
            self.calls = []

        def chat(self, system, user, max_tokens=0):
            self.calls.append(system + user)
            return {"answer": "{}"}

    class T:
        full_context, api = "CONTEXT " * 50, "API"
    m = Rec()
    for role in ("skeptic", "minimalist"):
        s6.propose(m, role, 3, T, [("h", "REJECTED")])
    a, b = m.calls
    shared = len(a) - len(a.split("Your role:")[1])
    assert a[:shared] == b[:shared] and "skeptic" not in a[:shared]


def make_library(tmp_path, name, papers):
    d = tmp_path / name
    (d / "text").mkdir(parents=True)
    with open(d / "works.jsonl", "w") as f:
        for wid, title, text in papers:
            f.write(json.dumps({"id": wid, "title": title, "year": 1990, "cited_by": 5,
                                "abstract": text}) + "\n")


def test_expert_files_are_complete():
    from rag.openalex import load_sets
    known = {s["name"] for s in load_sets()} | {"som", "books"}
    names = [os.path.basename(f)[:-3] for f in glob.glob(os.path.join(s6.HERE, "prompts", "roles", "*.md"))]
    assert {"biologist", "mathematician", "physicist", "literature_reframer", "architect"} <= set(names)
    for name in names:
        e = s6.load_expert(name)
        assert e["text"] and e["title"] != name and "test" in e["text"].lower()
        assert set(e["libraries"]) <= known and bool(e["libraries"]) == bool(e["queries"])
    assert s6.load_expert("skeptic") is None


def test_expert_passages_take_turns_and_skip_missing(tmp_path):
    make_library(tmp_path, "big", [(f"W{n}", f"Map {n}", f"cortical map growth {n}") for n in range(9)])
    make_library(tmp_path, "small", [("W99", "Iris", "iris hybrid cortical flowers")])
    e = {"name": "x", "libraries": ["big", "small", "gone"], "queries": ["cortical map", "iris hybrid"]}
    log = []
    got = s6.expert_passages(e, str(tmp_path), k=3, log=log.append)
    ids = [c["path"] for c in got]
    assert len(set(ids)) == len(ids) and "W99" in ids and len(ids) == 3
    assert any("gone" in t for t in log)


def test_expert_full_run_checks_citations(fake_server, config_file, tmp_path, monkeypatch):
    make_library(tmp_path, "iris_botany", [("W7", "Iris species", "iris versicolor hybrid origin setosa")])

    def expert_reply(body, srv):
        if "You review hypotheses" in body["messages"][0]["content"]:
            return reply(body, srv)
        assert "[W7] Iris species" in body["messages"][1]["content"]
        return {"role": "assistant", "content": json.dumps({"ideas": [
            {"hypothesis": "Versicolor lies between.", "prediction": "18 of 20 seeds.", "why": "w",
             "wrong_if": "under 12 seeds", "sources": ["[W7]", "W666"]}]})}
    with fake_server(expert_reply) as srv:
        config_file(srv.url)
        monkeypatch.setattr(sys, "argv", ["step6_ideas.py", "--roles", "biologist", "--no-embed",
                                          "--papers-dir", str(tmp_path), "--out", str(tmp_path / "o"),
                                          "--tag", "t"])
        s6.main()
    out = glob.glob(str(tmp_path / "o" / "t_*"))[0]
    q = json.load(open(os.path.join(out, "queue.json")))[0]
    assert q["sources"] == ["W7"] and q["role"] == "biologist"
    assert q["prediction"] == "18 of 20 seeds. Wrong if: under 12 seeds"
    assert "1/1 ideas cite" in open(os.path.join(out, "summary.md")).read()
    assert "1 invented ids" in open(os.path.join(out, "summary.md")).read()
    from step6_compare import load_run
    assert len(load_run(out)[1]) == 1


def test_a_book_may_give_two_different_passages(tmp_path):
    d = tmp_path / "books"
    (d / "text").mkdir(parents=True)
    (d / "works.jsonl").write_text(json.dumps({"id": "PDF-b", "title": "Book", "year": 2001,
                                               "cited_by": None, "abstract": ""}) + "\n")
    (d / "text" / "PDF-b.json").write_text(json.dumps({"id": "PDF-b", "sections": [
        ["p. 1", "radius shrinks slowly"], ["p. 2", "convergence proof martingale"],
        ["p. 3", "energy function missing"]]}))
    e = {"name": "x", "libraries": ["books"],
         "queries": ["radius shrinks", "convergence proof", "energy function"]}
    got = s6.expert_passages(e, str(tmp_path), k=6, log=lambda *a: None)
    assert [c["path"] for c in got] == ["PDF-b", "PDF-b"] and got[0]["text"] != got[1]["text"]
