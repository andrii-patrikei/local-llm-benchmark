"""Whitening: the one idea of the local models that gained more than a point, checked by hand.

Idea 374 of the third block (Dec 22, 2026; role "math and information"): the 27 features of a set
repeat each other. Whitening turns and stretches the data until no feature says what another one
already said. Here it is tried outside the loop: with every method, with both scales (every
feature over all children, or over the child's own recordings), with seeds that the loop has never
used. The rotation is learned from the training children only. No label is used.

  dev      54 children, 9 folds
  locked   27 children set aside: one look, five methods, fixed before it.
           Main comparison: vote_links on the child's own scale, with and without whitening.

  python experiments/whitening.py                        # about 10 minutes on 2 cores
"""
import argparse
import csv
import importlib.util
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import movement_lab as lab  # noqa: E402
from child_zscore import NAMES, SCALES, lda  # noqa: E402
from movement_reading import FILES, sign_flip_p  # noqa: E402

BEST = os.path.join(os.path.dirname(HERE), "results", "improve_own", "accepted", "idea_380.py")       # the last one that the loop kept
LOOK = [("own", False, "classical_map"), ("own", False, "vote_links"), ("own", True, "vote_links"), ("own", False, "loop"), ("own", False, "labels")]
NAMES = {**NAMES, "loop": "Best program of the loop"}


def whiten(a, b, floor=0.01):
    """Training rows a and test rows b without correlations between the features (learned from a)."""
    a, b = np.clip(a, -2, 2), np.clip(b, -2, 2)                        # single wild values would turn the axes
    size, axes = np.linalg.eigh(np.cov(a.T))
    M = axes @ np.diag(1 / np.sqrt(size + floor * size.max())) @ axes.T
    return np.ascontiguousarray(a @ M), np.ascontiguousarray(b @ M)


def loop_method():
    spec = importlib.util.spec_from_file_location("idea_380", BEST)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.cluster


def correct(method, white, a, b, seed, ytr, yte):
    a, b = lab.standardize(a, b)
    if method == "labels":
        return lda(np.clip(a, -3, 3), np.clip(b, -3, 3), ytr) == yte
    if white:
        a, b = whiten(a, b)
    return lab.hits(*(loop_method() if method == "loop" else lab.METHODS[method])(a, b, seed), ytr, yte)


def job(a):
    part, scale, white, method, name, seed = a
    f = SCALES[scale]
    if part == "locked":
        (X, y, c), (T, yt, ct) = lab.load(name, FILES["dev"]), lab.load(name, FILES["locked"])
        return a, correct(method, white, f(X, c), f(T, ct), seed, y, yt)
    X, y, child = lab.load(name, FILES["dev"])
    Z, ok = f(X, child), np.zeros(len(y), bool)
    for te in lab.folds(child, seed):
        tr = np.setdiff1d(np.arange(len(y)), te)
        ok[te] = correct(method, white, Z[tr], Z[te], seed, y[tr], y[te])
    return a, ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--seeds", type=int, default=5, help="for dev; locked uses 20")
    ap.add_argument("--parts", default="dev,locked")
    ap.add_argument("--out", default=os.path.join(HERE, "whitening"))
    a = ap.parse_args()
    parts, seeds = a.parts.split(","), {"dev": range(9100, 9100 + a.seeds), "locked": range(401, 421)}
    todo = {"dev": [(sc, w, m) for m in lab.METHODS for sc in SCALES for w in (False, True)] + LOOK[3:], "locked": LOOK}
    jobs = [(p, *k, s, sd) for p in parts for k in todo[p] for s in lab.SETS for sd in seeds[p]]
    with ProcessPoolExecutor(a.jobs) as pool:
        res = dict(pool.map(job, jobs, chunksize=2))
    mean = {(p, *k): np.array([np.mean([res[(p, *k, s, sd)].mean() for sd in seeds[p]]) for s in lab.SETS]) for p in parts for k in todo[p]}
    os.makedirs(a.out, exist_ok=True)
    L = ["# Whitening: features that do not repeat each other", "",
         "Share of segments of unseen children that get the right one of 7 tasks, mean of the five feature sets.", ""]
    if "dev" in parts:
        L += ["## Dev: 54 children, 9 folds, seeds that the loop has never used", "", "| Method | Scale | Plain | Whitened | Difference |", "|---|---|---|---|---|"]
        for m in lab.METHODS:
            for sc, says in (("all", "all children"), ("own", "**the child itself**")):
                x, z = mean["dev", sc, False, m].mean(), mean["dev", sc, True, m].mean()
                L.append(f"| {NAMES[m]} | {says} | {x:.3f} | {z:.3f} | {100 * (z - x):+.1f} |")
        L += [f"| {NAMES[m]} | **the child itself** | {mean['dev', sc, w, m].mean():.3f} | | |" for sc, w, m in LOOK[3:]] + [""]
    if "locked" in parts:
        L += ["## Locked: trained on 54 children, tested on 27 that were set aside first (look 5)", "", "| Method, every child on its own scale | " + " | ".join(lab.SETS) + " | Mean |", "|---|" + "---|" * (len(lab.SETS) + 1)]
        L += [f"| {NAMES[m]}{', whitened' if w else ''} | " + " | ".join(f"{x:.3f}" for x in mean["locked", sc, w, m]) + f" | **{mean['locked', sc, w, m].mean():.3f}** |" for sc, w, m in LOOK]
        child, rng = lab.load("rqa", FILES["locked"])[2], np.random.default_rng(0)
        kids = sorted(set(child))
        per = {k: np.array([np.mean([res[("locked", *k, s, sd)][child == c].mean() for s in lab.SETS for sd in seeds["locked"]]) for c in kids]) for k in LOOK}
        L += ["", "| Child by child | Difference | 95% interval over children | Better / worse / equal | p |", "|---|---|---|---|---|"]
        for says, x, z in (("Whitened against plain, ten short maps vote (main comparison)", LOOK[1], LOOK[2]), ("Best program of the loop against ten short maps, plain", LOOK[1], LOOK[3]),
                           ("Best program of the loop against ten short maps, whitened", LOOK[2], LOOK[3])):
            d = per[z] - per[x]
            b = [rng.choice(d, len(d)).mean() for _ in range(10_000)]
            L.append(f"| {says} | {100 * d.mean():+.1f} points | {100 * np.quantile(b, .025):+.1f} to {100 * np.quantile(b, .975):+.1f} | {(d > 0).sum()} / {(d < 0).sum()} / {(d == 0).sum()} | {sign_flip_p(d, rng):.2g} |")
        L += ["", "p: sign-flip test over the 27 children.", ""]
    with open(os.path.join(a.out, "accuracy.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["part", "scale", "whitened", "method", *lab.SETS, "mean"])
        w.writerows([[p, sc, int(wh), m, *(f"{x:.3f}" for x in v), f"{v.mean():.3f}"] for (p, sc, wh, m), v in mean.items()])
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
