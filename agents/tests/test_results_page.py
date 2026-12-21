"""The results page is complete and self-contained, and the experiment matches som_lab."""
import json
import re

from experiments import critical_period as cp
from tools import build_results_page as b


def test_page_builds_and_needs_no_other_files(tmp_path):
    out = tmp_path / "index.html"
    data = b.build(str(out))
    page = out.read_text(encoding="utf-8")
    assert "/*DATA*/null" not in page and not re.search(r'(src|href)="(?!https://github\.com/)', page)
    assert not re.search(r"\b100\.\d+\.\d+\.\d+", page)            # no private addresses
    assert "\u2014" not in page and "\u2013" not in page
    assert {e["task"] for e in data["evals"]} == {"SOM", "Fractals"}
    json.dumps(data)


def test_critical_period_one_seed():
    rows = cp.one_seed(0)                      # also asserts run() == som_lab.train_som
    late = [r for r in rows if r["part"] == "schedules" and r["schedule"] == "normal"]
    kept = lambda step: sum(r["kept_lesion"] for r in late if r["step"] == step) / 3
    assert kept(10000) > 0.8 > 0.4 > kept(5000)
