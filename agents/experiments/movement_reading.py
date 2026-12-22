"""The map was fine, the reading was not: groups from a SOM on the paper's movement data.

Patrikei et al. (2026) cut a 5x5 map into 7 groups with k-medoids on the 25 prototypes, and
so does the robust map of movement_classification_v2026. That reading ignores how many
segments a node holds and which nodes the segments connect. Here the map stays exactly the
same and only the reading changes: nodes belong together if many segments have them as best
and second-best node (Tasdemir & Merenyi 2009). vote_links lets ten short maps vote.

Three tables:
  dev      54 children, 9 folds: the methods were chosen here
  locked   27 children that were set aside before anything was tried (the first 27 names in
           the order of sha256("locked-v1:" + name)). Train on the 54, test on the 27.
           Main comparison, fixed in advance: robust_map against robust_links.
  paper    all 81 children, 9 folds, 10 seeds: the protocol of movement_classification_v2026
           (it reports 0.734 for the classical and 0.816 for the robust map)

  python experiments/movement_reading.py                 # about 10 minutes on 2 cores
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
sys.path.insert(0, AGENTS)
import movement_lab as lab  # noqa: E402

FILES = {p: os.path.join(AGENTS, "data", f"movement_{p}.npz") for p in ("dev", "locked")}
NAMES = {"classical_map": "Classical map, article's reading", "robust_map": "Robust map, article's reading",
         "robust_links": "**Robust map, read through its links**", "vote_links": "**Ten short maps vote**",
         "kmeans_7": "No map: k-means", "spectral_7": "No map: spectral clustering"}


def whole(name):
    """All 81 children in the article's order."""
    parts = [np.load(FILES[p]) for p in ("dev", "locked")]
    o = np.argsort(np.concatenate([f["row"] for f in parts]))
    return tuple(np.concatenate([f[k] for f in parts])[o] for k in ("X_" + name, "y", "child"))


def job(a):
    """Hits per segment of the test children for one method, feature set and seed."""
    part, method, name, seed = a
    f = lab.METHODS[method]
    if part == "locked":
        X, y, _ = lab.load(name, FILES["dev"])
        T, yt, _ = lab.load(name, FILES["locked"])
        return a, lab.hits(*f(*lab.standardize(X, T), seed), y, yt)
    X, y, child = whole(name) if part == "paper" else lab.load(name, FILES["dev"])
    ok = np.zeros(len(y), bool)
    for te in lab.folds(child, seed):
        tr = np.setdiff1d(np.arange(len(y)), te)
        ok[te] = lab.hits(*f(*lab.standardize(X[tr], X[te]), seed), y[tr], y[te])
    return a, ok


def sign_flip_p(d, rng, n=100_000):
    """Two-sided p of a paired difference: how often random signs give a mean this large."""
    return float((1 + (np.abs((rng.choice([-1, 1], (n, len(d))) * d).mean(1)) >= abs(d.mean()) - 1e-12).sum()) / (n + 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--seeds", type=int, default=10, help="for dev and paper; locked uses twice as many")
    ap.add_argument("--parts", default="dev,locked,paper")
    ap.add_argument("--out", default=os.path.join(HERE, "movement_reading"))
    a = ap.parse_args()
    parts = a.parts.split(",")
    seeds = {"dev": range(1, a.seeds + 1), "paper": range(1, a.seeds + 1), "locked": range(201, 201 + 2 * a.seeds)}
    todo = [(p, m, s, sd) for p in parts for m in lab.METHODS for s in lab.SETS for sd in seeds[p]]
    with ProcessPoolExecutor(a.jobs) as pool:
        res = dict(pool.map(job, todo, chunksize=2))
    os.makedirs(a.out, exist_ok=True)
    text = {"dev": "Dev: 54 children, 9 folds (methods were chosen here)",
            "locked": "Locked: trained on 54 children, tested on 27 that were set aside first",
            "paper": "The protocol of movement_classification_v2026: all 81 children, 9 folds (includes the dev children)"}
    L = ["# Reading groups from a map: movement data of Patrikei et al. (2026)", "",
         "Share of segments of unseen children that get the right one of 7 tasks. No method sees a label.", ""]
    acc = [["part", "method", *lab.SETS, "mean", "sd_over_seeds"]]
    for p in parts:
        L += [f"## {text[p]}", "", "| Method | " + " | ".join(lab.SETS) + " | **Mean** | sd over seeds |", "|---|" + "---|" * (len(lab.SETS) + 2)]
        for m in lab.METHODS:
            v = np.array([[res[p, m, s, sd].mean() for sd in seeds[p]] for s in lab.SETS])
            L.append(f"| {NAMES[m]} | " + " | ".join(f"{x:.3f}" for x in v.mean(1)) + f" | **{v.mean():.3f}** | {v.mean(0).std(ddof=1):.3f} |")
            acc.append([p, m, *(f"{x:.3f}" for x in v.mean(1)), f"{v.mean():.3f}", f"{v.mean(0).std(ddof=1):.3f}"])
        L.append("")
    with open(os.path.join(a.out, "accuracy.csv"), "w", newline="") as f:
        csv.writer(f).writerows(acc)
    if "locked" in parts:
        child = lab.load("rqa", FILES["locked"])[2]
        kids = sorted(set(child))
        per = {m: np.array([np.mean([res["locked", m, s, sd][child == k].mean() for s in lab.SETS for sd in seeds["locked"]])
                            for k in kids]) for m in lab.METHODS}
        rng = np.random.default_rng(0)
        L += ["### Child by child on the locked children", "",
              "| Comparison | Difference | 95% interval over children | Better / worse / equal | p |", "|---|---|---|---|---|"]
        for lo, hi, note in (("robust_map", "robust_links", " (main comparison)"), ("robust_map", "vote_links", ""), ("kmeans_7", "vote_links", ""),
                             ("spectral_7", "vote_links", ""), ("kmeans_7", "robust_map", ""), ("classical_map", "robust_map", "")):
            d = per[hi] - per[lo]
            b = [rng.choice(d, len(d)).mean() for _ in range(10_000)]
            L.append(f"| {hi} against {lo}{note} | {100 * d.mean():+.1f} points | {100 * np.quantile(b, .025):+.1f} to {100 * np.quantile(b, .975):+.1f} "
                     f"| {(d > 0).sum()} / {(d < 0).sum()} / {(d == 0).sum()} | {sign_flip_p(d, rng):.2g} |")
        L += ["", "p: sign-flip test over the 27 children. Caveat for every number: the article chose the 27 features of each set with",
              "XGBoost on all 81 children, so all accuracies are somewhat optimistic; the comparison between methods stays fair.", ""]
        with open(os.path.join(a.out, "locked_children.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["child", *lab.METHODS])
            w.writerows([[k, *(round(float(per[m][i]), 4) for m in lab.METHODS)] for i, k in enumerate(kids)])
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
