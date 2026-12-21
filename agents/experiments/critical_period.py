"""When does the map lock? A critical period in the SOM (iris, som_lab).

Origin: two biologist hypotheses (Qwen and NemoChonk, Dec 21) with seemingly opposite
results. Here the question is tested directly, with a strict measure and a control.

A species is taken away (a "lesion") and training goes on for 2,000 steps with alpha
and sigma held at chosen values. Measure: of the nodes that belonged to this species
ALONE before the lesion, which share still does afterwards? The same 2,000 steps
without a lesion are the control: nodes also change hands when nothing is removed.

  A  lesion at different times of the normal training
  B  the same, for three training schedules in which sigma falls fast, normally or
     slowly: does the window follow the step number or sigma?
  C  a finished map, alpha and sigma set separately: which one unlocks it?

  python experiments/critical_period.py            # 30 seeds, writes experiments/critical_period/
  python experiments/critical_period.py --data wine   # or breast_cancer, digits (sklearn, offline)
                                                       # -> experiments/critical_period_wine/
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
from som_lab import distances, load_iris, schedule, train_som  # noqa: E402

ROWS, COLS, T, AFTER = 8, 5, 10_000, 2_000
TIMES = [2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]
ALPHAS = [0.01, 0.02, 0.05, 0.1, 0.2]
SIGMAS = [0.5, 0.6, 0.7, 0.85, 1.0, 1.25, 1.5]
_, XZ, Y = load_iris()
SPECIES = tuple(sorted(set(Y)))
DATA = "iris"


def set_data(name):
    """Swap in another data set: z-scored like iris (ddof=0), labels as strings."""
    global XZ, Y, SPECIES, DATA
    DATA = name
    if name == "iris":
        _, XZ, Y = load_iris()
    else:
        from sklearn import datasets
        d = getattr(datasets, "load_" + name)()
        X = d.data.astype(float)
        sd = X.std(0)
        XZ = (X - X.mean(0)) / np.where(sd > 0, sd, 1.0)       # digits has constant pixels
        names = getattr(d, "target_names", None)
        Y = np.array([str(names[t]) if names is not None else str(t) for t in d.target])
    SPECIES = tuple(sorted(set(Y)))
_r, _c = np.repeat(np.arange(ROWS), COLS), np.tile(np.arange(COLS), ROWS)
GRID2 = (_r[:, None] - _r) ** 2 + (_c[:, None] - _c) ** 2


def run(W, idx, alpha, sigma):
    """The som_lab update rule, continued from W with alpha and sigma given per step."""
    W = W.copy()
    for i, a, s in zip(idx, alpha, sigma):
        d = W - XZ[i]
        W -= (a * np.exp(-GRID2[int((d * d).sum(1).argmin())] / (2 * s * s)))[:, None] * d
    return W


def owned(W, sp):
    """Nodes that win samples of this species and of no other."""
    b = distances(XZ, W).argmin(1)
    return set(b[Y == sp]) - set(b[Y != sp])


def curves(kind):
    """alpha and sigma per step. alpha is always the normal decay; only sigma differs."""
    a, s = np.array([schedule(t, T) for t in range(T)]).T
    if kind == "fast":            # sigma reaches 0.5 at half time, then stays there
        s = np.array([schedule(min(2 * t, T - 1), T)[1] for t in range(T)])
    elif kind == "slow":          # sigma only falls to 1.0
        s = np.array([schedule(t, T, sigma=(3.0, 1.0))[1] for t in range(T)])
    return a, s


def one_seed(seed):
    rows = []
    rng = np.random.default_rng(seed)                       # same draws as train_som
    W0 = XZ[rng.integers(0, len(XZ), ROWS * COLS)].astype(float)
    idx = rng.integers(0, len(XZ), T)
    after = np.random.default_rng([seed, 1])
    control = after.integers(0, len(XZ), AFTER)
    lesion = {}
    for sp in SPECIES:
        rest = np.where(Y != sp)[0]
        lesion[sp] = rest[after.integers(0, len(rest), AFTER)]

    def measure(W, a, s, **info):
        same = run(W, control, [a] * AFTER, [s] * AFTER)
        for sp in SPECIES:
            before = owned(W, sp)
            if not before:
                continue
            gone = run(W, lesion[sp], [a] * AFTER, [s] * AFTER)
            rows.append({**info, "seed": seed, "species": sp, "alpha": round(a, 4),
                         "sigma": round(s, 4), "nodes_before": len(before),
                         "kept_lesion": round(len(before & owned(gone, sp)) / len(before), 4),
                         "kept_control": round(len(before & owned(same, sp)) / len(before), 4)})

    final = None
    for kind in ("normal", "fast", "slow"):
        a, s = curves(kind)
        W, p = W0, 0
        for t in TIMES:
            W = run(W, idx[p:t], a[p:t], s[p:t])
            p = t
            measure(W, a[t - 1], s[t - 1], part="schedules", schedule=kind, step=t)
        if kind == "normal":
            final = W
    ref, _ = train_som(XZ, seed=seed)
    assert np.allclose(final, ref), "run() no longer matches som_lab.train_som"
    for a in ALPHAS:
        for s in SIGMAS:
            measure(final, a, s, part="knobs", schedule="normal", step=T)
    return rows


def example_maps(seed=0, sp="setosa", times=(5000, 9000)):
    """What one map looks like before and after the lesion. One letter per node:
    s, e, g = only setosa, versicolor, virginica; m = mixed; - = wins no flower."""
    letter = {"setosa": "s", "versicolor": "e", "virginica": "g"} if DATA == "iris" else \
        {c: "abcdefghijklmnopqrstuvwxyz"[i] for i, c in enumerate(SPECIES)}

    def draw(W):
        b = distances(XZ, W).argmin(1)
        kinds = [sorted(set(Y[b == k])) for k in range(ROWS * COLS)]
        return "".join("-" if not k else letter[k[0]] if len(k) == 1 else "m" for k in kinds)

    rng = np.random.default_rng(seed)
    W = XZ[rng.integers(0, len(XZ), ROWS * COLS)].astype(float)
    idx = rng.integers(0, len(XZ), T)
    a, s = curves("normal")
    rest = np.where(Y != sp)[0]
    les = rest[np.random.default_rng([seed, 1]).integers(0, len(rest), AFTER)]
    out, p = [], 0
    for t in times:
        W = run(W, idx[p:t], a[p:t], s[p:t])
        p = t
        gone = run(W, les, [a[t - 1]] * AFTER, [s[t - 1]] * AFTER)
        out.append({"step": t, "before": draw(W), "after": draw(gone)})
    return {"seed": seed, "removed": sp, "rows": ROWS, "cols": COLS, "maps": out}


def table(rows, keys, value="kept_lesion"):
    """Mean over species within a seed, then mean and 95% interval over seeds."""
    by = {}
    for r in rows:
        by.setdefault(tuple(r[k] for k in keys), {}).setdefault(r["seed"], []).append(r[value])
    out = {}
    for k, seeds in by.items():
        v = np.array([np.mean(x) for x in seeds.values()])
        out[k] = (v.mean(), 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--data", default="iris", choices=["iris", "wine", "breast_cancer", "digits"])
    ap.add_argument("--out")
    a = ap.parse_args()
    a.out = a.out or os.path.join(HERE, "critical_period" + ("" if a.data == "iris" else "_" + a.data))
    set_data(a.data)
    print(f"{a.data}: {XZ.shape[0]} samples, {XZ.shape[1]} features, {len(SPECIES)} classes")
    with ProcessPoolExecutor(a.jobs, initializer=set_data, initargs=(a.data,)) as pool:
        rows = [r for part in pool.map(one_seed, range(a.seeds)) for r in part]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, "example_maps.json"), "w", encoding="utf-8") as f:
        json.dump(example_maps(sp=SPECIES[0]), f, indent=1)
    sched = [r for r in rows if r["part"] == "schedules"]
    for kind in ("normal", "fast", "slow"):
        sel = [r for r in sched if r["schedule"] == kind]
        les, con = table(sel, ["step", "sigma"]), table(sel, ["step", "sigma"], "kept_control")
        print(f"\n{kind}: step  sigma  kept after lesion   kept in control")
        for k in les:
            print(f"  {k[0]:6d}  {k[1]:.2f}  {les[k][0]:.2f} +- {les[k][1]:.2f}   {con[k][0]:.2f}")
    kn = [r for r in rows if r["part"] == "knobs"]
    for value in ("kept_lesion", "kept_control"):
        g = table(kn, ["alpha", "sigma"], value)
        print(f"\nfinished map, {value}; columns sigma {SIGMAS}")
        for al in ALPHAS:
            print(f"  alpha {al:<5}", "  ".join(f"{g[al, s][0]:.2f}" for s in SIGMAS))
    print("\nper species, normal schedule:")
    for sp in SPECIES:
        g = table([r for r in sched if r["schedule"] == "normal" and r["species"] == sp], ["step"])
        print(f"  {sp:<11}", "  ".join(f"{g[t,][0]:.2f}" if (t,) in g else "  - " for t in TIMES))


if __name__ == "__main__":
    main()
