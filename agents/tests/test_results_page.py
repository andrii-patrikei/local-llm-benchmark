"""The results page is complete and self-contained, and the experiment matches som_lab."""
import json
import re

from experiments import critical_period as cp
from tools import build_results_page as b


def test_page_builds_and_needs_no_other_files(tmp_path):
    out = tmp_path / "index.html"
    data = b.build(str(out))
    page = out.read_text(encoding="utf-8")
    assert "/*DATA*/null" not in page and not re.search(r'(src|href)="(?!https://(github\.com|psyc\.bbk\.ac\.uk|doi\.org)/)', page)
    assert not re.search(r"\b100\.\d+\.\d+\.\d+", page)            # no private addresses
    assert "\u2014" not in page and "\u2013" not in page
    assert {e["task"] for e in data["evals"]} == {"SOM", "Movement", "Fractals"}
    assert [s["name"] for s in data["sets"]] == ["Iris", "Wine", "Breast cancer", "Digits"]
    assert data["rule"][0][1] - data["rule"][-1][1] > 0.5          # the first formula fails
    assert sum(r[2] for r in data["panel"]["rows"]) == 13 and sum(r[3] for r in data["panel"]["rows"]) == 5
    acc = {r["name"]: (float(r["all"]["mean"]), float(r["own"]["mean"])) for r in data["move"]["rows"]}
    assert acc["The published map (2026)"][0] == 0.734 and acc["My robust map"][0] == 0.816      # the published numbers
    assert acc["The published map (2026)"][1] > 0.9 and all(b > a for a, b in acc.values())      # every child compared with itself
    assert len(data["forecast"]["points"]) == 359 and float(data["forecast"]["table"][0][2]) > 0.99
    json.dumps(data)


def test_critical_period_one_seed():
    rows = cp.one_seed(0)                      # also asserts run() == som_lab.train_som
    late = [r for r in rows if r["part"] == "schedules" and r["schedule"] == "normal"]
    kept = lambda step: sum(r["kept_lesion"] for r in late if r["step"] == step) / 3
    assert kept(10000) > 0.8 > 0.4 > kept(5000)
