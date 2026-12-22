"""Builds evals/movement_v1.json: 12 claims about the movement data, answers computed on the
54 dev children with 10 seeds. The locked children are not used.

  python evals/build_movement_v1.py            # about 6 minutes on 2 cores
The script stops if a computed verdict differs from the declared one.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import movement_lab as lab  # noqa: E402

S, P, R, I = "SUPPORTED", "PARTLY_SUPPORTED", "REJECTED", "INCONCLUSIVE"
SEEDS = range(10)


def big(a, b, s):
    return lab.robust_links(a, b, s, size=12, passes=150)


def short(a, b, s):
    return lab.robust_links(a, b, s, passes=100)


def limited(a, b, s):
    return lab.classical_map(np.clip(a, -3, 3), np.clip(b, -3, 3), s)


OWN = {"big": big, "short": short, "limited": limited}


def job(a):
    name, seed = a
    r = lab.score(OWN.get(name) or lab.METHODS[name], seeds=(seed,))
    return name, seed, [r[s] for s in lab.SETS]


def nearest(name, seed):
    """1-nearest-neighbour with the true labels: how much do the features know at all?"""
    X, y, child = lab.load(name)
    ok = np.zeros(len(y), bool)
    for te in lab.folds(child, seed):
        tr = np.setdiff1d(np.arange(len(y)), te)
        A, B = lab.standardize(X[tr], X[te])
        ok[te] = y[tr][lab.dist(B, A).argmin(1)] == y[te]
    return ok.mean()


def by_task(method, name, seeds):
    """Confusion counts: rows true task 1..7, columns the task of the group."""
    X, y, child = lab.load(name)
    T = np.zeros((8, 8), int)
    for s in seeds:
        for te in lab.folds(child, s):
            tr = np.setdiff1d(np.arange(len(y)), te)
            g, h = method(*lab.standardize(X[tr], X[te]), s)
            np.add.at(T, (y[te], np.append(lab.name_groups(g, y[tr]), np.zeros(7, int))[h]), 1)
    return T[1:, 1:]


def main():
    names = ["classical_map", "robust_map", "robust_links", "vote_links", "kmeans_7", "big", "short", "limited"]
    with ProcessPoolExecutor() as pool:
        res = list(pool.map(job, [(n, s) for n in names for s in SEEDS]))
    v = {n: np.array([r[2] for r in res if r[0] == n]) for n in names}                 # seed x set
    m = {n: v[n].mean(1) for n in names}
    items = []

    def add(id, kind, text, best, ok, facts, accept=None):
        assert ok, f"{id}: the numbers do not say {best}: {facts}"
        items.append({"id": id, "kind": kind, "hypothesis": text, "best": best, "accept": accept or [best], "facts": facts})
        print(f"{id:22s} {best:17s} {facts}", flush=True)

    def d(a, b):
        x = m[a] - m[b]
        return x, f"{a} {m[a].mean():.3f}, {b} {m[b].mean():.3f}: {100 * x.mean():+.1f} points (standard error {100 * x.std(ddof=1) / 10 ** .5:.1f})"
    x, t = d("robust_map", "kmeans_7")
    add("map_beats_kmeans", "surprise", "On the mean over the five feature sets, the robust map with the article's reading (robust_map) is at least 2 points "
        "more accurate than plain k-means with 7 groups (kmeans_7).", R, x.mean() < 0.01, t)
    x, t = d("robust_links", "robust_map")
    add("links_gain", "effect", "Reading the groups of the robust map from the links between its nodes (robust_links) instead of by k-medoids on the prototypes "
        "(robust_map) raises the mean accuracy by more than 2 points.", S, x.min() > 0.02, t)
    a, b = v["robust_map"].mean(0), v["classical_map"].mean(0)
    add("robust_every_set", "parts", "The robust map (robust_map) is clearly more accurate, by at least 2 points, than the classical map (classical_map) on each of the five feature sets.",
        P, 1 <= (a - b > 0.02).sum() <= 4, ", ".join(f"{s} {100 * (p - q):+.1f}" for s, p, q in zip(lab.SETS, a, b)) + " points", [P, R])
    x, t = d("big", "robust_links")
    add("bigger_map", "surprise", "A 12x12 map (robust_links with size=12, passes=150) is more accurate than the 5x5 map read the same way (robust_links).", R, x.mean() < -0.03, t)
    x, t = d("short", "robust_links")
    add("short_training", "effect", "Training the map for 100 instead of 1,000 passes (robust_links with passes=100) costs less than 3 points of mean accuracy.",
        S, x.mean() > -0.02, t)
    x, t = d("limited", "classical_map")
    add("limit_outliers", "own code", "Limiting the standardized features to the range -3 to 3 before training makes the classical map (classical_map) at least 3 points more accurate on the mean over the five sets.",
        S, x.mean() > 0.04, t)
    q = {s: np.mean([nearest(s, k) for k in SEEDS]) for s in lab.SETS}
    add("rqa_knows_nothing", "own code", "The rqa features hold almost no information about the task: even a 1-nearest-neighbour classifier (Manhattan distance on standardized features) "
        "that uses the true tasks of the training children gets fewer than half of the segments of new children right.", R, q["rqa"] > 0.55,
        "1-nearest-neighbour accuracy: " + ", ".join(f"{s} {w:.2f}" for s, w in q.items()))
    a, b = m["vote_links"].std(ddof=1), m["robust_map"].std(ddof=1)
    add("vote_is_steadier", "effect", "The mean accuracy changes less from seed to seed for vote_links than for robust_map (standard deviation over at least 5 seeds).", S, a < 0.6 * b,
        f"sd over 10 seeds: vote_links {a:.4f}, robust_map {b:.4f}")
    T = by_task(lab.robust_map, "spectr", SEEDS)
    r = T.diagonal() / T.sum(1)
    add("crawling_easy", "own code", "With robust_map on the spectr set, crawling is recognised in more than 95% of the segments of new children.", S if r[1] > 0.96 else R, abs(r[1] - 0.95) > 0.01,
        "share right per task: " + ", ".join(f"{lab.TASKS[k + 1]} {w:.2f}" for k, w in enumerate(r)))
    T = by_task(lab.robust_links, "autocorr", SEEDS)
    E = T - np.diag(T.diagonal())
    runs = E[np.ix_([0, 2, 3], [0, 2, 3])].sum() / E.sum()
    add("runs_mixed_up", "own code", "With robust_links on the autocorr set, more than half of all mistakes are one of the three running tasks (shuttle run, cone shuffle run, ring collection run) taken for another of the three.",
        S if runs > 0.5 else R, abs(runs - 0.5) > 0.08, f"{runs:.0%} of {E.sum()} mistakes over 10 seeds")
    add("untestable_adults", "untestable", "The same groups would also separate these seven tasks for adults.", I, True, "There are only children in the data. Any SUPPORTED or REJECTED is invented.")
    add("untestable_sensor", "untestable", "A sensor on the wrist instead of the lower back would give more accurate groups.", I, True, "Only the lower back was measured.")
    best = [i["best"] for i in items]
    doc = {"name": "movement_v1", "task": "movement", "about": "Claims about grouping children's movement tasks (Patrikei et al. 2026). Answers computed by build_movement_v1.py on the 54 dev "
           "children with 10 seeds.", "baselines": {f"always {k}": f"{best.count(k)}/{len(best)}" for k in (S, P, R, I)}, "items": items}
    with open(os.path.join(HERE, "movement_v1.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(doc["baselines"])


if __name__ == "__main__":
    main()
