"""Try to break the "one number" rule for when a SOM stops reorganising.

Rule (from experiments/critical_period.py, Dec 21): after a class is removed, a finished
map keeps its layout when the pull on an adjacent node per step,
    pull = alpha * exp(-1 / (2 sigma^2)),
is below about 0.008, and reorganises when it is clearly above. If the rule is right,
alpha and sigma matter only through this one number. Each test below is built so that
it can fail:

  A  same pull, very different alpha and sigma: the share kept must be about equal
  B  lesion length 500 to 8,000 steps: does the threshold stay at 0.008, or is it the
     TOTAL pull over the lesion that matters?
  C  bigger grids (iris 12x8, 16x10; digits 16x10): is 0.008 a property of 8x5?
  D  made-up data, 3 Gaussian clusters from touching to far apart: does the
     threshold depend on how well the classes are separated?

Measure as before: of the nodes that belonged to the removed class alone, the share
it still has alone after the lesion (all samples are used to decide ownership).

  python experiments/pull_rule.py                 # all tests, 20 seeds, ~10 min on 2 cores
  python experiments/pull_rule.py --tests A --seeds 5
"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from som_lab import distances, load_iris, train_som  # noqa: E402

PULLS = [0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064]
SIGMAS_A = [0.5, 0.7, 1.0, 1.5, 2.5]


def load(name, sep=None, seed=0):
    """(z-scored X, labels). blobs_<sep>: 3 clusters of 50 in 4-D, sd 1, centres sep apart."""
    if name == "iris":
        _, X, y = load_iris()
        return X, y
    if name.startswith("blobs"):
        rng = np.random.default_rng(1000 + seed)
        c = np.eye(3, 4) * sep
        X = np.vstack([rng.normal(ci, 1.0, (50, 4)) for ci in c])
        y = np.repeat(["a", "b", "c"], 50)
    else:
        from sklearn import datasets
        d = getattr(datasets, "load_" + name)()
        X, y = d.data.astype(float), np.array([str(t) for t in d.target])
    sd = X.std(0)
    return (X - X.mean(0)) / np.where(sd > 0, sd, 1.0), y


def grid2(rows, cols):
    r, c = np.repeat(np.arange(rows), cols), np.tile(np.arange(cols), rows)
    return (r[:, None] - r) ** 2 + (c[:, None] - c) ** 2


def run(W, X, idx, alpha, sigma, G2):
    """som_lab's update rule, constant alpha and sigma."""
    W = W.copy()
    for i in idx:
        d = W - X[i]
        W -= (alpha * np.exp(-G2[int((d * d).sum(1).argmin())] / (2 * sigma * sigma)))[:, None] * d
    return W


def owned(W, X, y, cls):
    b = distances(X, W).argmin(1)
    return set(b[y == cls]) - set(b[y != cls])


def lesion_test(W, X, y, alpha, sigma, steps, G2, rng_seed):
    """Share of each class's own nodes it keeps after `steps` steps without it."""
    out = {}
    for k, cls in enumerate(sorted(set(y))):
        before = owned(W, X, y, cls)
        if not before:
            continue
        rest = np.where(y != cls)[0]
        idx = rest[np.random.default_rng([rng_seed, k]).integers(0, len(rest), steps)]
        out[cls] = (len(before & owned(run(W, X, idx, alpha, sigma, G2), X, y, cls)) / len(before),
                    len(before))
    return out


def job(args):
    test, data, rows, cols, seed, extra = args
    sep = extra.get("sep")
    X, y = load(data, sep, seed)
    W, _ = train_som(X, rows=rows, cols=cols, seed=seed)        # normal schedule, 10,000 steps
    G2 = grid2(rows, cols)
    combos = []
    if test == "A":
        combos = [(p / np.exp(-1 / (2 * s * s)), s, 2000) for p in PULLS for s in SIGMAS_A]
        combos = [c for c in combos if c[0] <= 0.9]
    elif test == "B":
        combos = [(p / np.exp(-0.5), 1.0, n) for p in PULLS for n in (500, 1000, 2000, 4000, 8000)]
    else:
        combos = [(p / np.exp(-0.5), 1.0, 2000) for p in PULLS]
    rows_out = []
    for a, s, n in combos:
        for cls, (kept, nb) in lesion_test(W, X, y, a, s, n, G2, seed).items():
            rows_out.append({"test": test, "data": data if sep is None else f"blobs_sep{sep}",
                             "grid": f"{rows}x{cols}", "seed": seed, "class": cls,
                             "alpha": round(a, 5), "sigma": s, "steps": n,
                             "pull": round(a * np.exp(-1 / (2 * s * s)), 5),
                             "nodes_before": nb, "kept": round(kept, 4)})
    return rows_out


def jobs(tests, seeds):
    out = []
    for s in range(seeds):
        if "A" in tests:
            out += [("A", d, 8, 5, s, {}) for d in ("iris", "wine", "breast_cancer")]
        if "B" in tests:
            out += [("B", d, 8, 5, s, {}) for d in ("iris", "wine")]
        if "C" in tests:
            out += [("C", "iris", r, c, s, {}) for r, c in ((8, 5), (12, 8), (16, 10))]
            out += [("C", "digits", r, c, s, {}) for r, c in ((8, 5), (16, 10))]
        if "D" in tests:
            out += [("D", "blobs", 8, 5, s, {"sep": d}) for d in (1, 2, 4, 8)]
    return out


def seed_means(rows, keys):
    """Mean over classes within a seed, then over seeds: {key: (mean, 95% half-width, n)}."""
    by = {}
    for r in rows:
        by.setdefault(tuple(r[k] for k in keys), {}).setdefault(r["seed"], []).append(r["kept"])
    res = {}
    for k, s in by.items():
        v = np.array([np.mean(x) for x in s.values()])
        res[k] = (v.mean(), 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0, len(v))
    return res


def half_pull(points):
    """Pull at which the share kept is halfway between its lowest and highest value
    (log-linear interpolation; points = [(pull, kept)])."""
    p = sorted(points)
    lo, hi = min(k for _, k in p), max(k for _, k in p)
    mid = (lo + hi) / 2
    for (p1, k1), (p2, k2) in zip(p, p[1:]):
        if (k1 - mid) * (k2 - mid) <= 0 and k1 != k2:
            t = (k1 - mid) / (k1 - k2)
            return float(np.exp(np.log(p1) + t * (np.log(p2) - np.log(p1))))
    return float("nan")


def report(rows):
    L = []
    A = [r for r in rows if r["test"] == "A"]
    if A:
        L += ["## A: same pull, different alpha and sigma (2,000 steps, 8x5)", "",
              "Share kept. Rows: pull. Columns: sigma (alpha is set to give that pull).", ""]
        spreads = []
        for d in sorted({r["data"] for r in A}):
            m = seed_means([r for r in A if r["data"] == d], ["pull", "sigma"])
            L += [f"**{d}**", "", "| pull | " + " | ".join(f"sigma {s}" for s in SIGMAS_A) + " | spread |",
                  "|---|" + "---|" * (len(SIGMAS_A) + 1)]
            for p in PULLS:
                v = [m[(p, s)][0] for s in SIGMAS_A if (p, s) in m]
                spreads.append(max(v) - min(v))
                L.append(f"| {p} | " + " | ".join(f"{m[(p, s)][0]:.2f}" if (p, s) in m else "-"
                                                    for s in SIGMAS_A) + f" | {max(v) - min(v):.2f} |")
            L.append("")
        L += [f"Largest spread at one pull: {max(spreads):.2f} (rule predicts small; "
              "a spread above ~0.2 would mean alpha and sigma matter separately).", ""]
    B = [r for r in rows if r["test"] == "B"]
    if B:
        L += ["## B: lesion length", "", "| data | steps | half-locked pull | x steps |", "|---|---|---|---|"]
        for d in sorted({r["data"] for r in B}):
            m = seed_means([r for r in B if r["data"] == d], ["steps", "pull"])
            for n in sorted({r["steps"] for r in B}):
                h = half_pull([(p, m[(n, p)][0]) for p in PULLS])
                L.append(f"| {d} | {n:,} | {h:.4f} | {h * n:.1f} |")
        L += ["", "If the threshold is a rate, column 3 stays put. If it is a total, column 4 does.", ""]
    for t, title, key in (("C", "C: grid size (2,000 steps, sigma 1.0)", "grid"),
                          ("D", "D: how far apart the classes are (8x5, 2,000 steps, sigma 1.0)", "data")):
        S = [r for r in rows if r["test"] == t]
        if not S:
            continue
        L += [f"## {title}", "", "| data | grid | half-locked pull | kept at 0.002 / 0.008 / 0.032 |",
              "|---|---|---|---|"]
        for d in sorted({r["data"] for r in S}):
            for g in sorted({r["grid"] for r in S if r["data"] == d}, key=lambda x: int(x.split("x")[0])):
                m = seed_means([r for r in S if r["data"] == d and r["grid"] == g], ["pull"])
                h = half_pull([(p, m[(p,)][0]) for p in PULLS])
                L.append(f"| {d} | {g} | {h:.4f} | " + " / ".join(f"{m[(p,)][0]:.2f}"
                                                                  for p in (0.002, 0.008, 0.032)) + " |")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tests", default="ABCD")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=os.path.join(HERE, "pull_rule"))
    a = ap.parse_args()
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = [r for part in pool.map(job, jobs(a.tests, a.seeds), chunksize=1) for r in part]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    text = report(rows)
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
        f.write(f"# Pull rule tests ({a.seeds} seeds)\n\n" + text + "\n")
    print(text)


if __name__ == "__main__":
    main()
