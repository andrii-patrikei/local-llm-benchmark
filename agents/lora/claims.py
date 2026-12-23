"""Builds the training claims: lora/claims/<task>.json, about 110 for each of three data sets.

The exam asks about iris flowers, children's movements and fractals. The training must not give
away any of its answers, so these claims are about other data (wines, tumour cells, digits), and
questions that the exam asks about maps in general are left out here (see EXAM below). What the
small model can learn from them is the way of working: read the setup, reproduce the baseline,
compare on many seeds, split a claim into its parts, say when something cannot be tested.

Plain code knows every answer: it trains 1,000 maps per setting. Only clear cases are kept, where
200 seeds are enough to see the truth (at least 4 standard errors away from the other answer).

  python lora/claims.py             # about 20 minutes on 2 cores
"""
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.join(HERE, "labs")]
import cells_lab  # noqa: E402
import digits_lab  # noqa: E402
import wine_lab  # noqa: E402
from som_lab import distances  # noqa: E402

S, P, R, I = "SUPPORTED", "PARTLY_SUPPORTED", "REJECTED", "INCONCLUSIVE"
N = 1000                                             # maps per setting
SEEN = 200                                           # the task notes ask for at least this many seeds
CLEAR = 4                                            # standard errors that 200 seeds must have to spare
TASKS = {"som_wine": (wine_lab, wine_lab.load_wine), "som_cells": (cells_lab, cells_lab.load_cells),
         "som_digits": (digits_lab, digits_lab.load_digits)}
NAME = {"qe": "mean QE", "te": "mean topographic error", "purity": "mean purity", "nodes_used": "mean number of used nodes"}
# what the exam asks about iris maps: (what is changed, measure). Not asked here, on no data set
EXAM = {("shape", "te"), ("shape", "qe"), ("alpha_end", "te"), ("alpha_end", "purity"), ("sigma0", "te"), ("alpha0", "qe"), ("steps", "qe"), ("steps", "te"),
        ("sigma_end", "qe"), ("sigma_end", "te"), ("sigma_end", "nodes_used"), ("bigger", "qe"), ("bigger", "nodes_used"), ("raw", "purity"),
        ("alpha_const", "qe"), ("corr", "qe te"), ("corr", "nodes_used te")}


def changes(task):
    """(kind of change, how a claim says it, settings, data)"""
    b = TASKS[task][0].DEFAULTS
    (r, c), st, (a0, a1), (s0, s1) = (b["rows"], b["cols"]), b["steps"], b["alpha"], b["sigma"]
    p = TASKS[task][1]()[1].shape[1]
    grid = f"instead of the {r}x{c} grid"
    long = {"som_wine": (14, 3), "som_cells": (18, 3), "som_digits": (20, 4)}[task]
    out = [("steps", f"Training for {st // 4:,} instead of {st:,} steps", dict(steps=st // 4), "z"),
           ("steps", f"Training for {st * 3:,} instead of {st:,} steps", dict(steps=st * 3), "z"),
           ("bigger", f"A {r + 4}x{c + 3} grid {grid}", dict(rows=r + 4, cols=c + 3), "z"),
           ("smaller", f"A 4x4 grid {grid}", dict(rows=4, cols=4), "z"),
           ("smaller", f"A {r - 2}x{c - 2} grid {grid}", dict(rows=r - 2, cols=c - 2), "z"),
           ("shape", f"A {long[0]}x{long[1]} grid {grid}", dict(rows=long[0], cols=long[1]), "z"),
           ("alpha0", f"Starting the learning rate at 0.1 instead of {a0}", dict(alpha=(0.1, a1)), "z"),
           ("alpha0", f"Starting the learning rate at 0.9 instead of {a0}", dict(alpha=(0.9, a1)), "z"),
           ("alpha_end", f"Ending the learning rate at 0.1 instead of {a1}", dict(alpha=(a0, 0.1)), "z"),
           ("alpha_end", f"Ending the learning rate at 0.002 instead of {a1}", dict(alpha=(a0, 0.002)), "z"),
           ("alpha_const", "Holding alpha constant at 0.2 (no decay)", dict(alpha=(0.2, 0.2)), "z"),
           ("sigma0", f"Starting sigma at 1.5 instead of {s0}", dict(sigma=(1.5, s1)), "z"),
           ("sigma0", f"Starting sigma at 6.0 instead of {s0}", dict(sigma=(6.0, s1)), "z"),
           ("sigma_end", f"A final sigma of 0.3 instead of {s1}", dict(sigma=(s0, 0.3)), "z"),
           ("sigma_end", f"A final sigma of 1.2 instead of {s1}", dict(sigma=(s0, 1.2)), "z"),
           ("sigma_const", "Holding sigma constant at 1.0 (no decay)", dict(sigma=(1.0, 1.0)), "z"),
           ("init", 'Starting the weights as small random numbers (init="uniform") instead of random data rows', dict(init="uniform"), "z"),
           ("init", 'Starting from the flat PCA sheet (init="pca") instead of random data rows', dict(init="pca"), "z"),
           ("raw", "Training on the raw values (X) instead of the z-scores (Xz)", {}, "raw"),
           ("minmax", "Scaling every feature to the range 0 to 1 instead of z-scoring it", {}, "minmax"),
           ("columns", f"Using only the first {max(3, p // 4)} features (the first columns of Xz) instead of all {p}", {}, ("first", max(3, p // 4))),
           ("columns", f"Leaving out the last {p // 3} features (columns of Xz)", {}, ("first", p - p // 3)),
           ("noise", f"Adding {p} columns of standard normal noise (numpy default_rng(0), samples x {p}) to Xz", {}, ("noise", p)),
           ("limit", "Limiting Xz to the range -1 to 1 (np.clip) before training and judging", {}, "limit")]
    return out


def data_of(task, how):
    X, Xz, y = TASKS[task][1]()
    if how == "raw":
        return X, y
    if how == "minmax":
        span = X.max(0) - X.min(0)
        return (X - X.min(0)) / np.where(span > 0, span, 1), y
    if how == "limit":
        return np.clip(Xz, -1, 1), y
    if isinstance(how, tuple) and how[0] == "first":
        return Xz[:, :how[1]], y
    if isinstance(how, tuple) and how[0] == "noise":
        return np.hstack([Xz, np.random.default_rng(0).normal(size=(len(Xz), how[1]))]), y
    return Xz, y


def measure(job):
    """One setting: the four measures for N seeds, and how well each class is recognised."""
    task, settings, how = job
    lab = TASKS[task][0]
    Z, y = data_of(task, how)
    Z = np.ascontiguousarray(Z)
    s = {**lab.DEFAULTS, **settings}
    Ws = lab.train_many(Z, range(N), threads=1, **settings)
    out = lab.evaluate_many(Z, Ws, y, s["rows"], s["cols"])
    if not settings and how == "z":
        kinds = sorted(set(y))
        out["recall"] = np.array([[(names == y)[y == k].mean() for k in kinds] for names in (majority(Z, W, y) for W in Ws)])
        out["qe_even"], out["qe_odd"] = np.array([halves(lab, Z, k) for k in range(300)]).T
        out["kmeans"] = np.array([kmeans_qe(Z, s["rows"] * s["cols"], k) for k in range(300)])
    return {k: np.asarray(v, float) for k, v in out.items()}


def majority(Z, W, y):
    """For every sample the most frequent class of its node (ties: the first in the alphabet)."""
    node = distances(Z, W).argmin(1)
    name = {n: max(sorted(set(y[node == n])), key=lambda k: (y[node == n] == k).sum()) for n in set(node)}
    return np.array([name[n] for n in node])


def halves(lab, Z, seed):
    """QE of the even rows that trained the map, and of the odd rows that it has never seen."""
    W = lab.train_som(np.ascontiguousarray(Z[::2]), seed=seed)[0]
    return [np.sqrt(distances(Z[k::2], W).min(1)).mean() for k in (0, 1)]


def kmeans_qe(Z, k, seed, rounds=20):
    C = Z[np.random.default_rng(seed).choice(len(Z), k, replace=False)].copy()
    for _ in range(rounds):
        near = distances(Z, C).argmin(1)
        C = np.stack([Z[near == j].mean(0) if (near == j).any() else C[j] for j in range(k)])
    return np.sqrt(distances(Z, C).min(1)).mean()


def two_digits(x):
    return float(f"{x:.2g}")


def show(x):
    return f"{x:g}" if abs(x) >= 1e-4 else f"{x:.6f}"


class Builder:
    def __init__(self, task, res, rng):
        self.task, self.res, self.rng, self.items = task, res, rng, []
        self.base = res["base"]
        self.changes = changes(task)

    def add(self, kind, text, best, facts, accept=None):
        if all(text != i["hypothesis"] for i in self.items):
            self.items.append({"id": f"{self.task[4:]}_{len(self.items) + 1:03d}", "kind": kind, "hypothesis": text, "best": best, "accept": accept or [best], "facts": facts})

    def diff(self, i, m):
        """Paired difference to the baseline, or None if nobody may ask for it or QE cannot be compared."""
        kind, _, _, how = self.changes[i]
        if (kind, m) in EXAM or (m == "qe" and how != "z"):
            return None
        return self.res[i][m] - self.base[m]

    def clear(self, d, limit=0.0):
        """Is the mean on one side of the limit for certain, even with 200 seeds?"""
        return d is not None and d.std() > 0 and abs(d.mean() - limit) > CLEAR * d.std(ddof=1) / SEEN ** 0.5

    def pairs(self):
        """Every clear effect of one change on one measure, in random order."""
        out = [(i, m) for i in range(len(self.changes)) for m in NAME if self.clear(self.diff(i, m))]
        return [out[k] for k in self.rng.permutation(len(out))]

    def fact(self, d, m):
        return f"{NAME[m]} {d.mean():+.4f} (standard error {d.std(ddof=1) / len(d) ** 0.5:.4f}, {len(d)} seeds)"

    def verb(self, up):
        return "raises" if up else "lowers"

    def one_sided(self, n):
        for k, (i, m) in enumerate(self.pairs()[:n]):
            d, right = self.diff(i, m), k % 2 == 0
            up = (d.mean() > 0) == right
            self.add("direction", f"{self.changes[i][1]} {self.verb(up)} the {NAME[m]}.", S if right else R, self.fact(d, m))

    def no_change(self, n):
        for i, m in self.pairs()[:n]:
            d = self.diff(i, m)
            self.add("no change", f"{self.changes[i][1]} does not change the {NAME[m]}.", R, self.fact(d, m))

    def at_least(self, n):
        k = 0
        for i, m in self.pairs():
            d = self.diff(i, m)
            right = k % 2 == 0
            limit = two_digits(abs(d.mean()) * (self.rng.uniform(0.45, 0.65) if right else self.rng.uniform(1.6, 2.2)))
            if m == "nodes_used":
                limit = max(1.0, float(round(limit)))
            if k < n and self.clear(np.sign(d.mean()) * d, limit) and (abs(d.mean()) > limit) == right:
                by = f"{limit:g} node{'s' if limit != 1 else ''}" if m == "nodes_used" else show(limit)
                self.add("at least", f"{self.changes[i][1]} {self.verb(d.mean() > 0)} the {NAME[m]} by at least {by}.", S if right else R, self.fact(d, m))
                k += 1

    def share_of_seeds(self, n):
        k = 0
        for i, m in self.pairs():
            d = self.diff(i, m)
            up = d.mean() > 0
            true = float(((d > 0) if up else (d < 0)).mean())
            right = k % 2 == 0
            asked = round(100 * (true - 0.17 if right else true + 0.17) / 5) * 5
            if k < n and 25 <= asked <= 95 and abs(true - asked / 100) > 0.12:
                self.add("share of seeds", f"{self.changes[i][1]} gives a {'higher' if up else 'lower'} {NAME[m].replace('mean ', '')} than the default with the same seed "
                         f"in more than {asked}% of the seeds.", S if right else R, f"{true:.0%} of {N} seeds")
                k += 1

    def parts(self, n, many=2):
        """Several effects of one change in one sentence; most of these are true in part."""
        k = 0
        for i in self.rng.permutation(len(self.changes)):
            ms = [m for m in NAME if self.clear(self.diff(i, m))]
            if k >= n or len(ms) < many:
                continue
            ms = [ms[j] for j in self.rng.permutation(len(ms))[:many]]
            wrong = {0: 1, 1: 1, 2: 0, 3: 1, 4: many}[k % 5]                          # how many of the parts are false
            says, bad = [], set(self.rng.permutation(many)[:wrong].tolist())
            for j, m in enumerate(ms):
                says.append(f"{self.verb((self.diff(i, m).mean() > 0) != (j in bad))} the {NAME[m]}")
            text = ", ".join(says[:-1]) + " and " + says[-1]
            self.add(f"{many} parts", f"{self.changes[i][1]} {text}.", S if not wrong else R if wrong == many else P,
                     "; ".join(f"{self.fact(self.diff(i, m), m)}: {'fails' if j in bad else 'holds'}" for j, m in enumerate(ms)))
            k += 1

    def versus(self, n):
        """Which of two changes has the larger effect?"""
        got, tries = 0, 0
        while got < n and tries < 400:
            tries += 1
            m = list(NAME)[self.rng.integers(4)]
            i, j = self.rng.permutation(len(self.changes))[:2]
            a, b = self.diff(i, m), self.diff(j, m)
            if a is None or b is None or not self.clear(a) or not self.clear(b) or np.sign(a.mean()) != np.sign(b.mean()):
                continue
            d = (a - b) * np.sign(a.mean())
            if not self.clear(d):
                continue
            right, up = got % 2 == 0, a.mean() > 0
            first, second = (i, j) if (d.mean() > 0) == right else (j, i)
            low = self.changes[second][1]
            self.add("which is larger", f"{self.changes[first][1]} {self.verb(up)} the {NAME[m]} by more than {low[0].lower() + low[1:]}.", S if right else R,
                     f"{self.fact(self.diff(first, m), m)} against {self.fact(self.diff(second, m), m)}")
            got += 1

    def at_the_defaults(self):
        """Claims about the baseline alone: relations between measures, spread, classes, unseen data, k-means."""
        b = self.base
        for x, y in (("nodes_used", "qe"), ("qe", "purity"), ("nodes_used", "purity"), ("te", "purity")):
            if b[x].std() == 0 or b[y].std() == 0:
                continue
            r = np.corrcoef(b[x], b[y])[0, 1]
            for sign in (1, -1):
                if abs(sign * r - 0.1) > 0.14:
                    self.add("relation", f"At the default settings, seeds with a higher {NAME[x].replace('mean ', '')} tend to have a {'higher' if sign > 0 else 'lower'} "
                             f"{NAME[y].replace('mean ', '')} (correlation across seeds {'above 0.1' if sign > 0 else 'below -0.1'}).", S if sign * r > 0.1 else R, f"correlation {r:+.2f}, {N} seeds")
        for m in ("qe", "purity", "te"):
            v = b[m]
            limit = two_digits(np.quantile(v, 0.75))
            true = float((v > limit).mean())
            for asked, right in ((round(20 * (true - 0.14)) * 5, True), (round(20 * (true + 0.14)) * 5, False)):
                if 5 <= asked <= 95 and abs(true - asked / 100) > 0.11:
                    self.add("share of seeds", f"At the default settings, more than {asked}% of the seeds give a {NAME[m].replace('mean ', '')} above {show(limit)}.", S if right else R, f"{true:.0%} of {N} seeds")
        kinds = sorted(set(TASKS[self.task][1]()[2]))
        rec = b["recall"]
        order = rec.mean(0).argsort()
        for lo, hi in ((0, -1), (0, 1), (1, -1)):
            i, j = order[lo], order[hi]
            d = rec[:, j] - rec[:, i]
            if i != j and self.clear(d):
                self.add("classes", f"At the default settings, {kinds[i]} is recognised better than {kinds[j]}: on average over the seeds, a larger share of its samples lies in nodes whose most frequent class is {kinds[i]} "
                         f"than for {kinds[j]} in nodes of {kinds[j]}.", R, f"{kinds[i]} {rec[:, i].mean():.3f}, {kinds[j]} {rec[:, j].mean():.3f}")
                self.add("classes", f"At the default settings, on average over the seeds, at least {np.floor(100 * (rec[:, j].mean() - 0.02)):.0f}% of the {kinds[j]} samples lie in nodes whose most frequent class is {kinds[j]}.", S,
                         f"{rec[:, j].mean():.3f}")
        ratio = b["qe_odd"] / b["qe_even"] - 1
        true = 100 * ratio.mean()
        for asked, right in ((np.floor(true * 0.6), True), (np.ceil(true * 1.5), False)):
            self.add("unseen data", f"When the map is trained only on the even rows of Xz (0, 2, 4, ...), the mean QE of the odd rows is at least {asked:.0f}% higher than the mean QE of the even rows.", S if right else R,
                     f"{true:.1f}% higher, 300 seeds")
        d = b["qe"][:300] - b["kmeans"]
        nodes = TASKS[self.task][0].DEFAULTS["rows"] * TASKS[self.task][0].DEFAULTS["cols"]
        text = f"Plain k-means with {nodes} centres (started from {nodes} random rows, 20 rounds) reaches a {{}} mean distance to the nearest centre than the default map's mean QE."
        self.add("own code", text.format("lower"), S if d.mean() > 0 else R, f"map minus k-means {d.mean():+.4f}, 300 seeds")
        self.add("own code", text.format("higher"), R if d.mean() > 0 else S, f"map minus k-means {d.mean():+.4f}, 300 seeds")

    def best_of(self):
        """A scan over one setting."""
        for m in ("te", "purity", "nodes_used", "qe"):
            for kinds, what in ((("smaller", "bigger"), "grids"), (("sigma0",), "starting values of sigma"), (("alpha0",), "starting learning rates"), (("alpha_end",), "final learning rates")):
                opts = [(None, self.base[m])] + [(i, self.res[i][m]) for i, c in enumerate(self.changes) if c[0] in kinds and self.diff(i, m) is not None]
                if len(opts) < 3:
                    continue
                means = [v.mean() for _, v in opts]
                for low in (True, False):
                    first, second = np.argsort(means if low else [-x for x in means])[:2]
                    d = opts[second][1] - opts[first][1]
                    if not self.clear(d) or self.rng.random() < 0.55:
                        continue
                    right = self.rng.random() < 0.5
                    names = [self.value(i, kinds[0]) for i, _ in opts]
                    said = names[first if right else second]
                    self.add("scan", f"Among the {what} {', '.join(names[:-1])} and {names[-1]} (everything else at the defaults), the {NAME[m]} is {'lowest' if low else 'highest'} for {said}.",
                             S if right else R, ", ".join(f"{a}: {b:.4f}" for a, b in zip(names, means)))

    def value(self, i, kind):
        s = {**TASKS[self.task][0].DEFAULTS, **(self.changes[i][2] if i is not None else {})}
        return {"smaller": f"{s['rows']}x{s['cols']}", "sigma0": f"{s['sigma'][0]:g}", "alpha0": f"{s['alpha'][0]:g}", "alpha_end": f"{s['alpha'][1]:g}"}[kind]

    def exact(self):
        """Things that are exactly equal, whatever the seed."""
        self.add("exact", "Multiplying all values of Xz by 2 gives exactly twice the QE for the same seed.", S, "every step of the training scales with the data")
        self.add("exact", "Reversing the order of the columns of Xz changes the QE for the same seed by more than 0.001.", R, "distances do not depend on the order of the columns")
        self.add("exact", "Adding 5 to every value of Xz changes the QE for the same seed by more than 0.001.", R, "distances do not change when everything moves together")
        self.add("exact", "Repeating a run with the same seed and settings gives exactly the same QE.", S, "all random numbers come from the seed")

    def untestable(self):
        for t in UNTESTABLE[self.task]:
            self.add("untestable", t, I, "needs data that nobody has here")


UNTESTABLE = {
    "som_wine": ["Wines of the same three varieties from another year would be separated just as well by this map.",
                 "A wine expert who tastes the wines would confuse the same wines as the map.",
                 "If the price of every wine had been recorded too, the mean purity would be higher.",
                 "The wines of variety2 come from vineyards whose soils differ more than those of the other two varieties.",
                 "With wines from ten varieties instead of three, the same map would still reach a mean purity above 0.9.",
                 "Measuring the alcohol with a more precise instrument would lower the topographic error.",
                 "People prefer the taste of the wines that lie in the middle of the map.",
                 "If the measurements were repeated on other bottles of the same wines, most wines would land in the same node.",
                 "Wines from other regions of Italy would mostly fall on nodes of variety1.",
                 "Wines that lie close together on the map also smell alike."],
    "som_cells": ["The same map would separate malignant and benign samples just as well in patients of another hospital.",
                  "Samples in mixed nodes come from patients who are older than the others.",
                  "Cells photographed with a newer microscope would give a lower mean QE.",
                  "The malignant samples in benign nodes are tumours that grew more slowly.",
                  "If the age of every patient had been recorded too, the mean purity would be higher.",
                  "A doctor who looks at the same images would be unsure about the same samples as the map.",
                  "Tumours of other organs would be separated by the same 30 measurements just as well.",
                  "Measuring the same cells a second time would put more than 90% of the samples into the same node.",
                  "Samples that lie far apart on the map come from different laboratories.",
                  "Patients whose samples lie at the edge of the map had a worse course of the disease."],
    "som_digits": ["People would confuse the same digits that share a node on this map.",
                   "Digits written with the left hand would have a higher mean QE than those written with the right hand.",
                   "With images of 28 x 28 pixels instead of 8 x 8, the mean purity would be higher.",
                   "Digits written by children would be recognised worse by this map.",
                   "The images in mixed nodes were written faster than the others.",
                   "If the same people had written letters instead of digits, the map would use more nodes.",
                   "Digits written on paper and digits written on a tablet would land in different nodes.",
                   "A map trained on digits of another country would have a lower mean purity on these images.",
                   "The samples with the largest distance to their node are the ones that their writers would call ugly.",
                   "Images of one person lie closer together on the map than images of different people."]}


def build(task, res):
    b = Builder(task, res, np.random.default_rng([2026, list(TASKS).index(task)]))
    b.one_sided(16)
    b.no_change(5)
    b.at_least(12)
    b.share_of_seeds(8)
    b.parts(16, 2)
    b.parts(10, 3)
    b.versus(6)
    b.at_the_defaults()
    b.best_of()
    b.exact()
    b.untestable()
    return b.items


def main():
    jobs = [(t, {}, "z") for t in TASKS] + [(t, s, how) for t in TASKS for _, _, s, how in changes(t)]
    with ProcessPoolExecutor() as pool:
        done = list(pool.map(measure, jobs))
    results = {t: {"base": done[k]} for k, t in enumerate(TASKS)}
    for (t, _, _), r in zip(jobs[len(TASKS):], done[len(TASKS):]):
        results[t][len(results[t]) - 1] = r
    for t in TASKS:
        items = build(t, results[t])
        n = {v: sum(i["best"] == v for i in items) for v in (S, P, R, I)}
        about = (f"Training claims for the small model, never for its exam. Answers computed by lora/claims.py with {N} seeds per setting; "
                 f"only claims that 200 seeds decide for certain.")
        with open(os.path.join(HERE, "claims", f"{t}.json"), "w", encoding="utf-8") as f:
            json.dump({"name": f"lora_{t[4:]}", "task": t, "about": about, "verdicts": n, "items": items}, f, indent=1, ensure_ascii=False)
            f.write("\n")
        print(t, len(items), n, {k: sum(i["kind"] == k for i in items) for k in dict.fromkeys(i["kind"] for i in items)}, flush=True)


if __name__ == "__main__":
    main()
