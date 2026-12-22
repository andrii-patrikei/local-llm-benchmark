"""How much does a map forget? A calculation with no fitted number.

pull_rule.py ended with a rule that fits but does not carry over: alpha * sigma^3, with a
threshold that moves with the grid size and the length of the lesion. This script replaces
it by the average of the update rule itself. While a class is missing, node k moves by

    dW_k/dt = alpha * sum_b p_b h(k,b) (m_b - W_k)

p_b and m_b: share and mean of the remaining samples that node b wins, h(k,b): the Gaussian
neighbourhood. As long as the winners stay the same this has an exact solution,

    W_k(T) = c_k + exp(-E_k) (W_k(0) - c_k),    E_k = alpha * T * sum_b p_b h(k,b)

with c_k the h-weighted mean of the m_b. E_k is the total pull node k gets. forecast() uses
this in 50 short pieces and looks up the winners again after each one. It explains why the
old threshold moved: on a bigger grid each node wins a smaller share p_b, and a longer
lesion adds up. Averaging the SOM rule is a classic tool (Ritter & Schulten 1988, Biol.
Cybern. 60:59); it ignores the jitter of single samples, so it must fail for large alpha.

  1 old      the 238 conditions of pull_rule/results.csv
  2 critical the critical-period curves of critical_period*/results.csv (4 data sets)
  3 new      60 random conditions with new grids, times and settings: the forecasts are
             written to disk BEFORE anything is measured

  python experiments/meanfield.py            # all three, about 10 minutes on 2 cores
"""
import argparse
import csv
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import som_core  # noqa: E402
from pull_rule import grid2, load  # noqa: E402
from som_lab import schedule, train_som  # noqa: E402

OUT = os.path.join(HERE, "meanfield")
SMALL = 0.05                                   # up to this alpha the jitter is small


def winners(X, W, xx=None):
    xx = (X * X).sum(1) if xx is None else xx
    return (xx[:, None] - 2 * (X @ W.T) + (W * W).sum(1)).argmin(1)


def forecast(W, X, G2, alpha, sigma, steps, pieces=50):
    """Where the map W will be after `steps` more steps on the samples X (constant alpha and
    sigma), without training. G2: squared grid distances between the nodes."""
    H, W, xx = np.exp(-G2 / (2 * sigma ** 2)), W.copy(), (X * X).sum(1)
    for _ in range(pieces):
        b = winners(X, W, xx)
        count = np.bincount(b, minlength=len(W))
        total = np.stack([np.bincount(b, X[:, j], len(W)) for j in range(X.shape[1])], 1)
        pull = H @ count / len(X)                                   # sum_b p_b h(k,b)
        c = (H @ total / len(X)) / np.maximum(pull, 1e-300)[:, None]
        W = c + np.exp(-alpha * pull * steps / pieces)[:, None] * (W - c)
    return W


def owned(W, X, gone):
    """Nodes that win samples of the missing class (gone: mask) and no others."""
    b = winners(X, W)
    return set(b[gone]) - set(b[~gone])


def kept(before, W, X, gone):
    return len(before & owned(W, X, gone)) / len(before)


def data(name):
    return load("blobs", int(name[5:]), 0) if name.startswith("blobs") else load(name)


# 1 ------------------------------------------------------------------------------ old
def old_job(job):
    (name, grid, seed), rows = job
    rc = tuple(map(int, grid.split("x")))
    X, y = load("blobs", int(name.split("sep")[1]), seed) if "sep" in name else load(name)
    W, G2, out = train_som(X, *rc, seed=seed)[0], grid2(*rc), []
    for r in rows:
        gone = y == r["class"]
        f = forecast(W, X[~gone], G2, float(r["alpha"]), float(r["sigma"]), int(r["steps"]))
        out.append(dict(part="old", data=name, grid=grid, seed=seed, cls=r["class"], alpha=float(r["alpha"]),
                        sigma=float(r["sigma"]), steps=int(r["steps"]), measured=float(r["kept"]),
                        forecast=kept(owned(W, X, gone), f, X, gone)))
    return out


def old(pool, digits_seeds=6):
    jobs = defaultdict(list)
    with open(os.path.join(HERE, "pull_rule", "results.csv")) as f:
        for r in csv.DictReader(f):
            if r["data"] != "digits" or int(r["seed"]) < digits_seeds:
                jobs[r["data"], r["grid"], int(r["seed"])].append(r)
    return [x for part in pool.map(old_job, jobs.items()) for x in part]


# 2 ------------------------------------------------------------------------- critical
def critical_job(job):
    name, seed, rows = job
    import critical_period as cp
    cp.set_data(name)
    X, y, T, n = cp.XZ, cp.Y, cp.T, cp.ROWS * cp.COLS
    rng = np.random.default_rng(seed)
    W0 = X[rng.integers(0, len(X), n)].astype(float)
    idx, maps, out = rng.integers(0, len(X), T), {}, []
    for kind in ("normal", "fast", "slow"):
        a, s = cp.curves(kind)
        W, p = np.ascontiguousarray(W0.copy()), 0
        for t in cp.TIMES:
            som_core.steps(W, X, idx[p:t], a[p:t].copy(), (s[p:t] ** 2).copy(), cp.ROWS, cp.COLS)
            p, maps[kind, t] = t, W.copy()
    for r in rows:
        kind, t = r["schedule"], int(r["step"])
        if r["part"] == "schedules":
            c = cp.curves(kind)
            al, sg = c[0][t - 1], c[1][t - 1]
        else:
            al, sg = float(r["alpha"]), float(r["sigma"])
        W, gone = maps[kind, t], y == r["species"]
        f = forecast(W, X[~gone], cp.GRID2, al, sg, cp.AFTER)
        out.append(dict(part="critical " + r["part"], data=name, grid=f"8x5 {kind} {t}", seed=seed, cls=r["species"],
                        alpha=round(float(al), 5), sigma=round(float(sg), 4), steps=cp.AFTER,
                        measured=float(r["kept_lesion"]), forecast=kept(owned(W, X, gone), f, X, gone)))
    return out


def critical(pool):
    jobs = []
    for name, seeds in (("iris", 30), ("wine", 30), ("breast_cancer", 20), ("digits", 4)):
        by = defaultdict(list)
        with open(os.path.join(HERE, "critical_period" + ("" if name == "iris" else "_" + name), "results.csv")) as f:
            for r in csv.DictReader(f):
                by[int(r["seed"])].append(r)
        jobs += [(name, s, by[s]) for s in sorted(by)[:seeds]]
    return [x for part in pool.map(critical_job, jobs) for x in part]


# 3 ------------------------------------------------------------------------------ new
GRIDS = [(6, 6), (10, 6), (14, 9), (20, 3), (20, 12)]


def random_condition(rng):
    return (str(rng.choice(["iris", "wine", "breast_cancer", "blobs3", "digits"])), GRIDS[rng.integers(len(GRIDS))],
            float(np.round(np.exp(rng.uniform(np.log(5e-4), np.log(SMALL))), 5)), float(np.round(rng.uniform(0.45, 3), 2)),
            int(np.round(np.exp(rng.uniform(np.log(300), np.log(20_000))), -2)))


def new_job(job):
    (name, (rows, cols), alpha, sigma, steps), seed, measure = job
    X, y = data(name)
    W, G2, out = train_som(X, rows, cols, seed=seed)[0], grid2(rows, cols), []
    for k, cls in enumerate(sorted(set(y))):
        gone = y == cls
        before = owned(W, X, gone)
        if not before:
            continue
        rest = X[~gone]
        if measure:
            V = np.ascontiguousarray(W.copy())
            idx = np.random.default_rng([seed, k, 77]).integers(0, len(rest), steps)
            som_core.steps(V, rest, idx, np.full(steps, alpha), np.full(steps, sigma ** 2), rows, cols)
        else:
            V = forecast(W, rest, G2, alpha, sigma, steps)
        out.append(dict(part="new", data=name, grid=f"{rows}x{cols}", seed=seed, cls=cls, alpha=alpha, sigma=sigma,
                        steps=steps, value=kept(before, V, X, gone)))
    return out


def new(pool, n=60, seeds=10):
    """Conditions are drawn with a fixed random seed. One is used if the FORECAST for a single
    seed says that something happens (0.05 to 0.95 kept); the outcome plays no role."""
    rng, conds = np.random.default_rng(20261221), []
    while len(conds) < n:
        c = random_condition(rng)
        if 0.05 < np.mean([r["value"] for r in new_job((c, 500, False))]) < 0.95:
            conds.append(c)
    jobs = [(c, 501 + s) for c in conds for s in range(4 if c[0] == "digits" else seeds)]
    pred = [x for part in pool.map(new_job, [(c, s, False) for c, s in jobs]) for x in part]
    write(os.path.join(OUT, "new_forecasts.csv"), pred)            # saved before measuring
    meas = [x for part in pool.map(new_job, [(c, s, True) for c, s in jobs]) for x in part]
    return [{**{k: v for k, v in p.items() if k != "value"}, "measured": m["value"], "forecast": p["value"]}
            for p, m in zip(pred, meas)]


# report ------------------------------------------------------------------------------
def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: round(v, 4) if isinstance(v, float) and k in ("value", "measured", "forecast") else v
                      for k, v in r.items()} for r in rows])


def conditions(rows):
    """One row per condition: mean over classes within a seed, then over seeds."""
    g = defaultdict(lambda: defaultdict(list))
    for r in rows:
        g[r["part"], r["data"], r["grid"], r["alpha"], r["sigma"], r["steps"]][r["seed"]].append((r["measured"], r["forecast"]))
    out = []
    for k, seeds in g.items():
        v = np.array([np.mean(x, axis=0) for x in seeds.values()])
        out.append(dict(zip(("part", "data", "grid", "alpha", "sigma", "steps"), k), seeds=len(v),
                        measured=v[:, 0].mean(), forecast=v[:, 1].mean(),
                        half_a=v[::2, 0].mean(), half_b=v[1::2, 0].mean() if len(v) > 1 else np.nan))
    return out


def fit(c, a="measured", b="forecast"):
    x, y = np.array([r[a] for r in c]), np.array([r[b] for r in c])
    return 1 - ((x - y) ** 2).sum() / ((x - x.mean()) ** 2).sum(), float(np.sqrt(((x - y) ** 2).mean()))


def report(cond):
    L = ["# A forecast of forgetting with no fitted number", "",
         "Share of a class's own nodes that it still has after a period without it: measured against",
         "`forecast()` (the averaged update rule, see `meanfield.py`). R2 is against the line forecast = measured.", "",
         "| Conditions | n | R2 | Typical error |", "|---|---|---|---|"]

    def line(name, sel):
        if len(sel) > 2:
            r2, e = fit(sel)
            L.append(f"| {name} | {len(sel)} | {r2:.3f} | {e:.3f} |")
    lo = [c for c in cond if c["alpha"] <= SMALL]
    line(f"**All with alpha up to {SMALL}**", lo)
    for p, t in (("old", "conditions of pull_rule.py"), ("critical schedules", "critical period, lesion during training"),
                 ("critical knobs", "critical period, finished map"), ("new", "new random conditions, forecast saved first")):
        line(t, [c for c in lo if c["part"] == p])
    line(f"All with alpha above {SMALL} (jitter is not small any more)", [c for c in cond if c["alpha"] > SMALL])
    half = [c for c in lo if c["seeds"] >= 10]
    r2, e = fit(half, "half_a", "half_b")
    L += ["", f"For comparison: half of the seeds against the other half, both measured: R2 {r2:.3f}, typical "
              f"difference {e:.3f} ({len(half)} conditions).", "",
          "By data set (alpha up to 0.05):", "", "| Data | n | R2 | Typical error |", "|---|---|---|---|"]
    for d in sorted({c["data"].split("_sep")[0] if "sep" in c["data"] else c["data"].rstrip("3") for c in lo}):
        line(d, [c for c in lo if c["data"].startswith(d)])
    L += ["", "By size of alpha:", "", "| alpha | n | R2 | Typical error | Forecast minus measured |", "|---|---|---|---|---|"]
    for a, b in ((0, 0.005), (0.005, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 1)):
        s = [c for c in cond if a < c["alpha"] <= b]
        if len(s) > 2:
            r2, e = fit(s)
            L.append(f"| {a} to {b} | {len(s)} | {r2:.3f} | {e:.3f} | {np.mean([c['forecast'] - c['measured'] for c in s]):+.3f} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--parts", default="old,critical,new")
    a = ap.parse_args()
    if som_core.lib() is None:
        raise SystemExit("This experiment needs the compiled core (gcc).")
    rows = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for p in a.parts.split(","):
            rows += {"old": old, "critical": critical, "new": new}[p](pool)
            print(f"{p}: done", flush=True)
    cond = conditions(rows)
    write(os.path.join(OUT, "conditions.csv"), [{k: v for k, v in c.items() if not k.startswith("half")} for c in cond])
    text = report(cond)
    with open(os.path.join(OUT, "report.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
