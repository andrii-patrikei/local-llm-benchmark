"""step8_scout.py without any model: quote check, finding picker, full run."""
import glob
import json
import os
import sys

import pytest

import step8_scout as s8
from step7_lead_rag import extract_json


def test_stray_quote_between_fields_is_repaired():
    bad = '```json\n{"ideas": [{"hypothesis": "h","prediction": "p.","\n"why":"w","\n"wrong_if":"x"}]}\n```'
    assert extract_json(bad)["ideas"][0] == {"hypothesis": "h", "prediction": "p.", "why": "w", "wrong_if": "x"}
    assert extract_json('{"a": "x", "b": "y"}') == {"a": "x", "b": "y"}


def test_quote_must_be_in_the_passage():
    text = "The cortical map  changed,\nafter the digit was amputated."
    assert s8.quote_ok("map changed after the digit", text)
    assert not s8.quote_ok("map never changed after the digit", text)
    assert not s8.quote_ok("the digit", text)               # too short to prove anything
    assert not s8.quote_ok("ap changed after the digit", text)


def test_pick_finding_needs_exactly_one():
    f = "Established:\n- Critical period: the map\n  locks late.\n- Seeds differ a lot."
    assert s8.pick_finding(f, "critical") == "Critical period: the map locks late."
    for bad in ("nothing like this", "e"):
        with pytest.raises(SystemExit):
            s8.pick_finding(f, bad)


def test_check_drops_what_cannot_be_verified():
    ps = [{"id": f"P{n}", "text": "adult maps do not reorganise after deprivation"} for n in (1, 2, 3, 4)]
    rows, problems = s8.check({"passages": [
        {"id": "[P1]", "relation": "Supports", "quote": "adult maps do not reorganise", "says": "x"},
        {"id": "P2", "relation": "contradicts", "quote": "adult maps always reorganise", "says": "x"},
        {"id": "P3", "relation": "off topic", "quote": "", "says": ""},
        {"id": "P4", "relation": "proves", "quote": "adult maps do not reorganise", "says": ""},
        {"id": "P9", "relation": "supports", "quote": "adult maps do not reorganise", "says": ""}]}, ps)
    assert [(r["id"], r["relation"]) for r in rows] == [("P1", "supports")]
    assert len(problems) == 3


def test_full_run(fake_server, config_file, tmp_path, monkeypatch, capsys):
    pytest.importorskip("libzim")
    lib = tmp_path / "brain"
    (lib / "text").mkdir(parents=True)
    (lib / "works.jsonl").write_text(json.dumps(
        {"id": "W5", "title": "Critical period plasticity", "year": 1970, "cited_by": 9,
         "abstract": "Closing one eye of a kitten changes the cortex only during a critical period."}) + "\n")

    def reply(body, srv):
        if "literature search" in body["messages"][0]["content"]:
            return {"role": "assistant", "content": '{"queries": ["critical period plasticity cortex"]}'}
        assert "[P1] Critical period plasticity" in body["messages"][1]["content"]
        return {"role": "assistant", "content": json.dumps({"passages": [
            {"id": "P1", "relation": "supports", "quote": "only during a critical period", "says": "Early only."}],
            "known": "partly known", "summary": "S", "maybe_new": "N", "next_test": "T"})}
    with fake_server(reply) as srv:
        path = config_file(srv.url)
        cfg = json.load(open(path))
        cfg["library"] = {"papers": [str(lib)], "zims": ["/not/used.zim"]}
        json.dump(cfg, open(path, "w"))
        monkeypatch.setattr(sys, "argv", ["step8_scout.py", "--match", "critical period", "--out",
                                          str(tmp_path / "o")])
        s8.main()
    out = glob.glob(str(tmp_path / "o" / "*"))[0]
    text = open(os.path.join(out, "report.md"), encoding="utf-8").read()
    assert "partly_known" in text and "`W5` (brain)" in text and "1 labels kept, 0 dropped" in text
    assert "not/used.zim" not in capsys.readouterr().out
