"""Build docs/results/index.html: one self-contained page (no external files).

Reads results/evals/*/summary.md, experiments/critical_period/results.csv and
results/page_data.json, and fills tools/results_page.html.

  python tools/build_results_page.py        # from the agents folder
"""
import csv
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
sys.path.insert(0, AGENTS)


def eval_rows(folder, extra=()):
    """One row per full eval run of the coder (reviewer evals and partial runs are skipped)."""
    rows = {e["name"]: dict(e) for e in extra}
    for path in sorted(glob.glob(os.path.join(folder, "*", "summary.md"))):
        t = open(path, encoding="utf-8").read()
        name = os.path.basename(os.path.dirname(path))
        sets = re.search(r"Set: `(\w+)`, (\d+) of (\d+) items", t)
        if not sets or sets[2] != sets[3]:
            continue

        def cell(label):
            m = re.search(rf"\| {re.escape(label)}[^|]*\| ([^|]+) \|", t)
            return m[1].strip() if m else ""
        jobs = re.search(r"Wall-clock minutes[^|]*\| [\d.]+ \((\d+)\)", t)
        rows[name] = {"name": name, "prompt": re.search(r"coder_agent_(v[\d.]+)\.md", t)[1],
                      "correct": cell("Correct verdict after review").split()[0],
                      "best": cell("Most precise verdict").split()[0],
                      "tokens": round(float(cell("Mean coder / reviewer tokens").split("/")[0])),
                      "seconds": float(cell("Mean seconds per run")),
                      "jobs": int(jobs[1]) if jobs else 1}
    out = []
    for r in rows.values():
        d = re.search(r"_(\d{4})(\d\d)(\d\d)-(\d{6})", r["name"])
        out.append({**r, "task": "SOM" if r["name"].startswith("som") else "Fractals",
                    "date": f"{d[1]}-{d[2]}-{d[3]}", "order": d[0]})
    return sorted(out, key=lambda r: r["order"])


def critical_period(path):
    from experiments.critical_period import ALPHAS, SIGMAS, table
    rows = [{**r, "seed": int(r["seed"]), "step": int(r["step"]), "alpha": float(r["alpha"]),
             "sigma": float(r["sigma"]), "kept_lesion": float(r["kept_lesion"]),
             "kept_control": float(r["kept_control"])}
            for r in csv.DictReader(open(path, encoding="utf-8"))]
    out = {"seeds": len({r["seed"] for r in rows}), "alphas": ALPHAS, "sigmas": SIGMAS}
    for kind in ("normal", "fast", "slow"):
        sel = [r for r in rows if r["part"] == "schedules" and r["schedule"] == kind]
        les, con = table(sel, ["step", "sigma"]), table(sel, ["step", "sigma"], "kept_control")
        out[kind] = [{"step": k[0], "sigma": k[1], "lesion": round(les[k][0], 3),
                      "ci": round(les[k][1], 3), "control": round(con[k][0], 3)} for k in sorted(les)]
    g = table([r for r in rows if r["part"] == "knobs"], ["alpha", "sigma"])
    out["grid"] = [[round(g[a, s][0], 3) for s in SIGMAS] for a in ALPHAS]
    return out


def build(out=os.path.join(AGENTS, "..", "docs", "results", "index.html")):
    data = json.load(open(os.path.join(AGENTS, "results", "page_data.json"), encoding="utf-8"))
    data["evals"] = eval_rows(os.path.join(AGENTS, "results", "evals"), data.pop("evals_extra"))
    data["cp"] = critical_period(os.path.join(AGENTS, "experiments", "critical_period", "results.csv"))
    data["maps"] = json.load(open(os.path.join(AGENTS, "experiments", "critical_period",
                                               "example_maps.json"), encoding="utf-8"))
    page = open(os.path.join(HERE, "results_page.html"), encoding="utf-8").read()
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    assert page.count("/*DATA*/null") == 1
    page = page.replace("/*DATA*/null", blob)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(page)
    print(f"{os.path.normpath(out)}: {len(page) // 1024} KB, {len(data['evals'])} eval runs")
    return data


if __name__ == "__main__":
    build()
