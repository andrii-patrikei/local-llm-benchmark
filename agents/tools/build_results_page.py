"""Build docs/results/index.html: one self-contained page (no external files).

Reads results/evals/*/summary.md, the result files of experiments/ (critical_period,
pull_rule, meanfield, child_zscore) and results/page_data.json, and fills
tools/results_page.html.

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
        out.append({**r, "task": {"som": "SOM", "movement": "Movement"}.get(r["name"].split("_")[0], "Fractals"),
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


def datasets():
    """Share of nodes kept on every data set, normal schedule."""
    out = []
    for name, folder in (("Iris", "critical_period"), ("Wine", "critical_period_wine"),
                         ("Breast cancer", "critical_period_breast_cancer"), ("Digits", "critical_period_digits")):
        cp = critical_period(os.path.join(AGENTS, "experiments", folder, "results.csv"))
        out.append({"name": name, "pts": [{"step": p["step"], "v": p["lesion"]} for p in cp["normal"]]})
    return out


def rule_test(path, pull=0.008):
    """First formula: same pull, different sigma, share of nodes kept on iris."""
    from experiments.pull_rule import seed_means
    rows = [{**r, "seed": int(r["seed"]), "kept": float(r["kept"]), "pull": float(r["pull"]),
             "sigma": float(r["sigma"])} for r in csv.DictReader(open(path, encoding="utf-8"))
            if r["test"] == "A" and r["data"] == "iris"]
    m = seed_means([r for r in rows if abs(r["pull"] - pull) < 1e-4], ["sigma"])
    return [[k[0], round(m[k][0], 3)] for k in sorted(m)]


MOVE = [("The published map (2026)", "classical_map", 1), ("My robust map", "robust_map", 1),
        ("Robust map, better reading", "robust_links", 1), ("Ten small maps vote", "vote_links", 1),
        ("No map: k-means", "kmeans_7", 0), ("No map: spectral clustering", "spectral_7", 0)]


def movement(path):
    """Accuracy per method with both scales (all children, the child itself): the article's
    protocol, and the mean on the 27 locked children."""
    with open(path, encoding="utf-8") as f:
        rows = {(r["part"], r["scale"], r["method"]): r for r in csv.DictReader(f)}
    return {"sets": ["rqa", "autocorr", "spectr", "mix", "tsfresh"],
            "rows": [{"name": t, "map": is_map, **{s: rows["paper", s, m] for s in ("all", "own")},
                      "locked": [rows["locked", s, m]["mean"] for s in ("all", "own")]} for t, m, is_map in MOVE]}


def data_name(key):
    """breast_cancer -> breast cancer; blobs3 and blobs_sep3 -> artificial groups, distance 3."""
    d = re.fullmatch(r"blobs(?:_sep)?(\d+)", key)
    return f"artificial groups, distance {d[1]}" if d else key.replace("_", " ")


def forecast(path):
    """Forecast against experiment for every setting with a learning rate up to 0.05."""
    from experiments.meanfield import SMALL, fit
    with open(path, encoding="utf-8") as f:
        c = [{**r, "alpha": float(r["alpha"]), "measured": float(r["measured"]), "forecast": float(r["forecast"])} for r in csv.DictReader(f)]
    low = [r for r in c if r["alpha"] <= SMALL]
    table = []
    for name, sel in (("All", low), ("New settings, forecast saved first", [r for r in low if r["part"] == "new"]),
                      ("Earlier experiments", [r for r in low if r["part"] != "new"]),
                      ("Learning rate above 0.05 (not in the chart)", [r for r in c if r["alpha"] > SMALL])):
        r2, err = fit(sel)
        table.append([name, len(sel), f"{r2:.3f}", f"{100 * err:.1f} points"])
    pts = [[round(r["forecast"], 3), round(r["measured"], 3), int(r["part"] == "new"),
            f"{data_name(r['data'])}, {r['grid'].split(' ')[0]} grid, alpha {r['alpha']:.3g}, sigma {float(r['sigma']):.2g}, {int(r['steps']):,} steps"]
           for r in sorted(low, key=lambda r: r["part"] == "new")]
    return {"points": pts, "table": table}


def build(out=os.path.join(AGENTS, "..", "docs", "results", "index.html")):
    data = json.load(open(os.path.join(AGENTS, "results", "page_data.json"), encoding="utf-8"))
    data["evals"] = eval_rows(os.path.join(AGENTS, "results", "evals"), data.pop("evals_extra"))
    data["cp"] = critical_period(os.path.join(AGENTS, "experiments", "critical_period", "results.csv"))
    data["maps"] = json.load(open(os.path.join(AGENTS, "experiments", "critical_period",
                                               "example_maps.json"), encoding="utf-8"))
    data["sets"] = datasets()
    data["rule"] = rule_test(os.path.join(AGENTS, "experiments", "pull_rule", "results.csv"))
    data["move"] = movement(os.path.join(AGENTS, "experiments", "child_zscore", "accuracy.csv"))
    data["forecast"] = forecast(os.path.join(AGENTS, "experiments", "meanfield", "conditions.csv"))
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
