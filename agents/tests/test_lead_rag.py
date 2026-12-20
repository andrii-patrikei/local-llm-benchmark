"""step7_lead_rag.py without any model: parsing, scoring, and one full run on a fake server."""
import csv
import glob
import json
import os
import sys

import step7_lead_rag as lr


def test_extract_json_with_fences_and_text():
    text = 'Sure.\n```json\n{"verdict": "REJECTED", "confidence": 0.8}\n```\nDone.'
    assert lr.extract_json(text) == {"verdict": "REJECTED", "confidence": 0.8}
    assert lr.extract_json("no json here") is None
    latex = '{"verdict": "REJECTED", "follow_up": "Test $\\alpha_0$ decay"}'
    assert lr.extract_json(latex)["verdict"] == "REJECTED"


def test_normalize_verdict():
    assert lr.normalize_verdict("Partly supported") == "PARTLY_SUPPORTED"
    assert lr.normalize_verdict("partly-supported") == "PARTLY_SUPPORTED"
    assert lr.normalize_verdict("REJECTED.") == "REJECTED"
    assert lr.normalize_verdict("maybe") == ""
    assert lr.normalize_verdict(None) == ""


def test_score():
    item = {"best": "PARTLY_SUPPORTED", "accept": ["PARTLY_SUPPORTED", "SUPPORTED"]}
    assert lr.score({"verdict": "supported"}, item) == {
        "verdict": "SUPPORTED", "correct": True, "best": False}
    assert lr.score({"verdict": "rejected"}, item)["correct"] is False
    assert lr.score(None, item)["correct"] is False


def test_thinking_override_does_not_touch_config():
    cfg = {"_key": "k", "lead": {"url": "http://127.0.0.1:1/v1", "model": "lead",
                                 "extra_body": {"top_k": 20}}}
    m = lr.lead_model(cfg, "lead", "on")
    assert m.extra_body == {"top_k": 20, "chat_template_kwargs": {"enable_thinking": True}}
    assert cfg["lead"]["extra_body"] == {"top_k": 20}          # original left alone
    assert lr.lead_model(cfg, "lead", "config").extra_body == {"top_k": 20}


def test_full_run_on_fake_server(fake_server, config_file, tmp_path, monkeypatch):
    def reply(body, srv):
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        return {"role": "assistant", "content": json.dumps(
            {"verdict": "REJECTED", "confidence": 0.9, "why": "x",
             "passages_used": [], "worth_testing": False, "follow_up": ""})}

    with fake_server(reply) as srv:
        path = config_file(srv.url)
        cfg = json.load(open(path))
        cfg["lead"] = {"url": srv.url, "model": "lead"}
        json.dump(cfg, open(path, "w"))
        monkeypatch.setattr(sys, "argv", ["step7_lead_rag.py", "--only", "init_uniform",
                                          "--repeats", "2", "--tag", "t",
                                          "--out", str(tmp_path)])
        lr.main()

    out = glob.glob(os.path.join(str(tmp_path), "t_*"))[0]
    rows = list(csv.DictReader(open(os.path.join(out, "results.csv"))))
    assert len(rows) == 2 and all(r["correct"] == "True" for r in rows)
    summary = open(os.path.join(out, "summary.md")).read()
    assert "Correct verdict (any accepted) | 2/2" in summary
    assert "| Baseline: always" in summary
    assert len(srv.requests) == 2


def test_stops_early_when_server_is_down(config_file, tmp_path, monkeypatch, capsys):
    import pytest
    path = config_file("http://127.0.0.1:9/v1")              # nothing listens on port 9
    cfg = json.load(open(path))
    cfg["lead"] = {"url": "http://127.0.0.1:9/v1", "model": "lead"}
    json.dump(cfg, open(path, "w"))
    monkeypatch.setattr(sys, "argv", ["step7_lead_rag.py", "--only", "init_uniform",
                                      "--out", str(tmp_path)])
    with pytest.raises(SystemExit) as e:
        lr.main()
    assert "Cannot reach" in str(e.value)
