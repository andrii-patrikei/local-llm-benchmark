"""Compare every child with itself: one step before any map, worth more than all maps together.

The article scales every feature over all children. A small or careful child then looks "weak"
in every task, and the groups partly sort children instead of tasks. Here the mean and the sd
of a feature come from the child's own recordings (movement_lab.own_scale). Nothing else
changes: same maps, same readings, same seeds as in movement_reading.py. No label is used, but
one has to know which recordings belong to the same child, which is always the case in a study.

The idea came from the night of Dec 21, 2026: many of the 389 ideas of the local models asked
which recordings belong to one child. The loop did not tell them, so they could not be built.

  dev      54 children, 9 folds: found here
  locked   27 children set aside: one look, with all methods below, fixed in advance.
           Main comparison: vote_links with both scales.
  paper    all 81 children, 9 folds: the protocol of movement_classification_v2026
  missing  is it a trick of the test? Every child did all tasks. Here the test children lose
           recordings at random, and only what is left is used
  labels   how much room is left: a linear method that sees the labels (LDA)

  python experiments/child_zscore.py                     # about 20 minutes on 2 cores
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import movement_lab as lab  # noqa: E402
from movement_reading import FILES, NAMES, sign_flip_p, whole  # noqa: E402

SCALES = {"all": lambda X, child: X, "own": lab.own_scale}
NAMES = {**{k: v.strip("*") for k, v in NAMES.items()}, "labels": "With labels: LDA"}


def lda(A, B, y):
    """Linear discriminant analysis with a little shrinkage; sees the labels of the training rows."""
    k = np.unique(y)
    mu = np.stack([A[y == i].mean(0) for i in k])
    R = A - mu[np.searchsorted(k, y)]
    S = R.T @ R / (len(A) - len(k))
    W = np.linalg.solve(0.9 * S + 0.1 * np.trace(S) / len(S) * np.eye(len(S)), mu.T)
    return k[(B @ W - 0.5 * (mu.T * W).sum(0)).argmax(1)]


def correct(method, a, b, seed, ytr, yte):
    a, b = lab.standardize(a, b)
    if method == "labels":
        a, b = np.clip(a, -3, 3), np.clip(b, -3, 3)
        return lda(a, b, ytr) == yte
    return lab.hits(*lab.METHODS[method](a, b, seed), ytr, yte)


def job(a):
    part, scale, method, name, seed = a
    f = SCALES[scale]
    if part == "locked":
        (X, y, c), (T, yt, ct) = lab.load(name, FILES["dev"]), lab.load(name, FILES["locked"])
        return a, correct(method, f(X, c), f(T, ct), seed, y, yt)
    X, y, child = whole(name) if part == "paper" else lab.load(name, FILES["dev"])
    Z, ok = f(X, child), np.zeros(len(y), bool)
    for te in lab.folds(child, seed):
        tr = np.setdiff1d(np.arange(len(y)), te)
        ok[te] = correct(method, Z[tr], Z[te], seed, y[tr], y[te])
    return a, ok


def missing(a):
    """Accuracy when every test child keeps only `left` recordings, chosen at random."""
    left, method, name, seed = a
    X, y, child = lab.load(name, FILES["dev"])
    Z, ok = lab.own_scale(X, child), []
    for k, te in enumerate(lab.folds(child, seed)):
        rng = np.random.default_rng([seed, k])
        tr = np.setdiff1d(np.arange(len(y)), te)
        te = np.concatenate([rng.permutation(te[child[te] == c])[:left] for c in np.unique(child[te])])
        ok.append(correct(method, Z[tr], lab.own_scale(X[te], child[te]), seed, y[tr], y[te]))
    return a, np.concatenate(ok)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--seeds", type=int, default=10, help="for dev and paper; locked uses twice as many, missing a third")
    ap.add_argument("--parts", default="dev,paper,missing,locked")
    ap.add_argument("--out", default=os.path.join(HERE, "child_zscore"))
    a = ap.parse_args()
    parts, methods = a.parts.split(","), [*lab.METHODS, "labels"]
    seeds = {"dev": range(1, a.seeds + 1), "paper": range(1, a.seeds + 1), "locked": range(401, 401 + 2 * a.seeds)}
    runs = [p for p in ("dev", "locked", "paper") if p in parts]
    todo = [(p, sc, m, s, sd) for p in runs for sc in SCALES for m in methods for s in lab.SETS for sd in (seeds[p] if m != "labels" else seeds[p][:3])]
    with ProcessPoolExecutor(a.jobs) as pool:
        res = dict(pool.map(job, todo, chunksize=2))
        lost = dict(pool.map(missing, [(k, m, s, sd) for k in (8, 7, 6, 5, 4, 3) for m in ("classical_map", "vote_links") for s in lab.SETS
                                       for sd in range(1, 1 + max(1, a.seeds // 3))])) if "missing" in parts else {}
    os.makedirs(a.out, exist_ok=True)
    head = {"dev": "Dev: 54 children, 9 folds (found here)", "locked": "Locked: trained on 54 children, tested on 27 that were set aside first",
            "paper": "The protocol of movement_classification_v2026: all 81 children, 9 folds (includes the dev children)"}
    L = ["# Compare every child with itself", "",
         "Share of segments of unseen children that get the right one of 7 tasks. \"All children\": every feature scaled over all",
         "children, as in the article. \"Itself\": scaled over the child's own recordings. Nothing else is different.", ""]
    acc = [["part", "scale", "method", *lab.SETS, "mean"]]
    for p in runs:
        L += [f"## {head[p]}", "", "| Method | All children | **Itself** | Difference | rqa | autocorr | spectr | mix | tsfresh |", "|---|---|---|---|---|---|---|---|---|"]
        for m in methods:
            v = {sc: np.array([np.mean([res[p, sc, m, s, sd].mean() for sd in (seeds[p] if m != "labels" else seeds[p][:3])]) for s in lab.SETS]) for sc in SCALES}
            L.append(f"| {NAMES[m]} | {v['all'].mean():.3f} | **{v['own'].mean():.3f}** | {100 * (v['own'] - v['all']).mean():+.1f} | "
                     + " | ".join(f"{x:.2f} to {z:.2f}" for x, z in zip(v["all"], v["own"])) + " |")
            acc += [[p, sc, m, *(f"{x:.3f}" for x in v[sc]), f"{v[sc].mean():.3f}"] for sc in SCALES]
        L.append("")
    if "locked" in runs:
        child, rng = lab.load("rqa", FILES["locked"])[2], np.random.default_rng(0)
        kids = sorted(set(child))
        per = {(sc, m): np.array([np.mean([res["locked", sc, m, s, sd][child == k].mean() for s in lab.SETS for sd in seeds["locked"]]) for k in kids])
               for sc in SCALES for m in lab.METHODS}
        L += ["### Child by child on the locked children", "", "| Itself against all children | Difference | 95% interval over children | Better / worse / equal | p |", "|---|---|---|---|---|"]
        for m in ("vote_links", "classical_map", "robust_map", "kmeans_7"):
            d = per["own", m] - per["all", m]
            b = [rng.choice(d, len(d)).mean() for _ in range(10_000)]
            L.append(f"| {NAMES[m]}{' (main comparison)' if m == 'vote_links' else ''} | {100 * d.mean():+.1f} points | {100 * np.quantile(b, .025):+.1f} to {100 * np.quantile(b, .975):+.1f} "
                     f"| {(d > 0).sum()} / {(d < 0).sum()} / {(d == 0).sum()} | {sign_flip_p(d, rng):.2g} |")
        L += ["", "p: sign-flip test over the 27 children.", ""]
        with open(os.path.join(a.out, "locked_children.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["child", *(f"{m}_{sc}" for m in lab.METHODS for sc in SCALES)])
            w.writerows([[k, *(round(float(per[sc, m][i]), 4) for m in lab.METHODS for sc in SCALES)] for i, k in enumerate(kids)])
    if lost:
        L += ["## Is it a trick of the test?", "", "Every child did the whole set of 8 recordings, so its own mean always holds all tasks. Here the test children lose",
              "recordings at random (54 children, 9 folds). The training children keep all.", "", "| Recordings left | Classical map | Ten short maps vote |", "|---|---|---|"]
        for k in (8, 7, 6, 5, 4, 3):
            L.append(f"| {k} of 8 | " + " | ".join(f"{np.mean([v.mean() for q, v in lost.items() if q[:2] == (k, m)]):.3f}" for m in ("classical_map", "vote_links")) + " |")
        if "dev" in runs:
            L.append("| 8 of 8, scaled over all children | " + " | ".join(f"{np.mean([res['dev', 'all', m, s, sd].mean() for s in lab.SETS for sd in seeds['dev']]):.3f}"
                                                                          for m in ("classical_map", "vote_links")) + " |")
        L.append("")
    L += ["The R code of the article gives the same result: 0.734 and 0.925 for the classical map ([check.R](check.R), [output](check_R.txt)).", "",
          "Caveats: the 27 features of each set were chosen with labels (XGBoost, all 81 children), so all accuracies are somewhat",
          "optimistic; the comparison stays fair. Scaling every person separately is a known step in activity recognition. New is only",
          "how much it changes here.", ""]
    with open(os.path.join(a.out, "accuracy.csv"), "w", newline="") as f:
        csv.writer(f).writerows(acc)
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
