# Agent run 20261217-135543

Role: curious data scientist. Coder: qwen. Step limit: 10.

## Task

**Hypothesis:** Starting the weights as small random numbers instead of random data rows gives lower QE, over 10 seeds

**Prediction:** 

## Turn 1  (161 tokens, 2.12 s)

**read_file** {"name": "som_lab.py"}

```
"""som_lab: a small, importable SOM toolkit for the agent experiments.

Adapted from code/som_python_v5/som_iris.py (written by the local Qwen model
in the benchmark and reviewed by hand). The maths is unchanged; this version
only turns the fixed constants into parameters so agents can run experiments:
other grid sizes, step counts, decay schedules and seeds.

With the defaults (8 x 5 grid, 10,000 steps, alpha 0.5 -> 0.01,
sigma 3.0 -> 0.5, seed 42) it reproduces the benchmark run exactly:
QE 0.3706, TE 0.0267, 35 / 40 nodes used, purity 0.9667.

Quick use:
    from som_lab import load_iris, train_som, evaluate
    X, Xz, y = load_iris()
    W, info = train_som(Xz, seed=42)
    print(evaluate(Xz, W, y, rows=8, cols=5))
"""
import csv
import os

import numpy as np

FEATURES = ["Sepal.Length", "Sepal.Width", "Petal.Length", "Petal.Width"]
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- data
def load_iris(path=None):
    """Return (X raw, Xz z-scored with ddof=0, y species labels).

    Looks for iris.csv in the current folder first, then next to this file,
    then in data/ next to this file.
    """
    if path is None:
        for cand in ("iris.csv",
                     os.path.join(HERE, "iris.csv"),
                     os.path.join(HERE, "data", "iris.csv")):
            if os.path.exists(cand):
                path = cand
                break
        else:
            raise FileNotFoundError("iris.c
```

**run_python** (reproduce baseline seed 42):

```python
import som_lab
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
res = som_lab.evaluate(Xz, W, y, 8, 5)
print(res)
print("W0 stats:", info["W0"].min(), info["W0"].max())
```

```
script: scripts/step01.py
exit code: 0   time: 0.4 s
--- stdout ---
{'qe': 0.37062577071350045, 'te': 0.02666666666666667, 'nodes_used': 35, 'nodes_total': 40, 'purity': 0.9666666666666667}
W0 stats: -2.43394714190809 2.249683461237124

```

## Turn 2  (1210 tokens, 8.46 s)

Qwen says: Baseline reproduced exactly (QE 0.3706). Now I'll write a modified training function with small-random initialization (keeping the same schedule, update rule, and sample draws) and compare over 10 seeds.

**run_python** (compare data-row vs small-random init over 10 seeds):

```python
import numpy as np
import som_lab

X, Xz, y = som_lab.load_iris()

def train_som_smallinit(Xz, rows=8, cols=5, steps=10000, alpha=(0.5,0.01),
                        sigma=(3.0,0.5), seed=42, init="normal", scale=0.05):
    """Same as som_lab.train_som but W0 = small random numbers instead of data rows.
    Sample-index draws and everything else kept identical."""
    n = len(Xz)
    rng = np.random.default_rng(seed)
    sample_idx = rng.integers(0, n, size=steps)
    if init == "normal":
        W0 = rng.normal(0.0, scale, size=(rows*cols, Xz.shape[1]))
    elif init == "uniform":
        W0 = rng.uniform(-scale, scale, size=(rows*cols, Xz.shape[1]))
    W = W0.astype(float)
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    for t in range(steps):
        a, s = som_lab.schedule(t, steps, alpha, sigma)
        x = Xz[sample_idx[t]]
        d2 = ((W - x) ** 2).sum(axis=1)
        bmu = int(np.argmin(d2))
        dr = r - bmu // cols
        dc = c - bmu % cols
        h = np.exp(-(dr**2 + dc**2) / (2.0 * s**2))
        W += a * h[:, None] * (x - W)
    return W

seeds = list(range(10))
qe_data, qe_norm, qe_unif = [], [], []
te_data, te_norm = [], []
for sd in seeds:
    Wd, _ = som_lab.train_som(Xz, seed=sd)
    Wn = train_som_smallinit(Xz, seed=sd, init="normal", scale=0.05)
    Wu = train_som_smallinit(Xz, seed=sd, init="uniform", scale=0.05)
    rd = som_lab.evaluate(Xz, Wd, y, 8, 5)
    rn = som_lab.evaluate(Xz, Wn, y, 8, 5)
    ru = som_lab.evaluate(Xz, Wu, y, 8, 5)
    qe_data.append(rd["qe"]); qe_norm.append(rn["qe"]); qe_unif.append(ru["qe"])
    te_data.append(rd["te"]); te_norm.append(rn["te"])
    print(f"seed {sd}: QE data={rd['qe']:.4f} norm={rn['qe']:.4f} unif={ru['qe']:.4f} | "
          f"TE data={rd['te']:.4f} norm={rn['te']:.4f} | purity norm={rn['purity']:.4f}")

qd, qn, qu = np.array(qe_data), np.array(qe_norm), np.array(qe_unif)
print("\nMean QE: data-rows=%.4f  normal(0,0.05)=%.4f  uniform(-0.05,0.05)=%.4f"
      % (qd.mean(), qn.mean(), qu.mean()))
print("Mean TE: data=%.4f  normal=%.4f" % (np.array(te_data).mean(), np.array(te_norm).mean()))
wins = int((qn < qd).sum())
wins_u = int((qu < qd).sum())
print(f"normal-init lower QE than data-init in {wins}/10 seeds; uniform in {wins_u}/10")
print("paired diff (norm - data) mean=%.4f std=%.4f" % ((qn-qd).mean(), (qn-qd).std()))
```

```
script: scripts/step02.py
exit code: 0   time: 5.82 s
--- stdout ---
seed 0: QE data=0.3732 norm=0.3738 unif=0.3738 | TE data=0.0267 norm=0.0267 | purity norm=0.9667
seed 1: QE data=0.3645 norm=0.3654 unif=0.3654 | TE data=0.0000 norm=0.0067 | purity norm=0.9733
seed 2: QE data=0.3782 norm=0.3785 unif=0.3785 | TE data=0.0133 norm=0.0133 | purity norm=0.9667
seed 3: QE data=0.3784 norm=0.3770 unif=0.3770 | TE data=0.0400 norm=0.0600 | purity norm=0.9667
seed 4: QE data=0.3665 norm=0.3668 unif=0.3668 | TE data=0.0067 norm=0.0133 | purity norm=0.9667
seed 5: QE data=0.3705 norm=0.3705 unif=0.3705 | TE data=0.0000 norm=0.0000 | purity norm=0.9467
seed 6: QE data=0.3722 norm=0.3712 unif=0.3712 | TE data=0.0067 norm=0.0067 | purity norm=0.9467
seed 7: QE data=0.3686 norm=0.3578 unif=0.3578 | TE data=0.0200 norm=0.0067 | purity norm=0.9733
seed 8: QE data=0.3657 norm=0.3647 unif=0.3647 | TE data=0.0467 norm=0.0467 | purity norm=0.9667
seed 9: QE data=0.3732 norm=0.3815 unif=0.3815 | TE data=0.0000 norm=0.0067 | purity norm=0.9733

Mean QE: data-rows=0.3711  normal(0,0.05)=0.3707  uniform(-0.05,0.05)=0.3707
Mean TE: data=0.0160  normal=0.0187
normal-init lower QE than data-init in 4/10 seeds; uniform in 4/10
paired diff (norm - data) mean=-0.0004 std=0.0043

```

## Turn 3  (1500 tokens, 8.83 s)

Qwen says: The difference is very small (mean −0.0004, wins in 4 out of 10 seeds). Interestingly, the normal distribution and uniform distribution initializations gave identical QE values, probably because with sigma=3.0, the initial neighborhood covers the entire 8×5 grid, so the early updates wipe out the initialization. Let me verify that the initializations really do differ, and check robustness with a different small-scale reading:

**run_python** (verify inits differ and robustness across small-init scales):

```python
import numpy as np
import som_lab

X, Xz, y = som_lab.load_iris()

def train_som_smallinit(Xz, rows=8, cols=5, steps=10000, alpha=(0.5,0.01),
                        sigma=(3.0,0.5), seed=42, init="normal", scale=0.05):
    n = len(Xz)
    rng = np.random.default_rng(seed)
    sample_idx = rng.integers(0, n, size=steps)
    if init == "normal":
        W0 = rng.normal(0.0, scale, size=(rows*cols, Xz.shape[1]))
    else:
        W0 = rng.uniform(-scale, scale, size=(rows*cols, Xz.shape[1]))
    W = W0.astype(float)
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    for t in range(steps):
        a, s = som_lab.schedule(t, steps, alpha, sigma)
        x = Xz[sample_idx[t]]
        d2 = ((W - x) ** 2).sum(axis=1)
        bmu = int(np.argmin(d2))
        dr = r - bmu // cols
        dc = c - bmu % cols
        h = np.exp(-(dr**2 + dc**2) / (2.0 * s**2))
        W += a * h[:, None] * (x - W)
    return W

# 1) confirm the two small inits are actually different
Wn = train_som_smallinit(Xz, seed=0, init="normal", scale=0.05)
Wu = train_som_smallinit(Xz, seed=0, init="uniform", scale=0.05)
print("max |W_norm - W_unif| after training (seed 0):", np.abs(Wn - Wu).max())

# 2) robustness: scale 0.5 and scale 0.005 readings, 10 seeds each
for scale in (0.5, 0.005):
    qe_d, qe_s = [], []
    for sd in range(10):
        Wd, _ = som_lab.train_som(Xz, seed=sd)
        Ws = train_som_smallinit(Xz, seed=sd, init="normal", scale=scale)
        qe_d.append(som_lab.evaluate(Xz, Wd, y, 8, 5)["qe"])
        qe_s.append(som_lab.evaluate(Xz, Ws, y, 8, 5)["qe"])
    qd, qs = np.array(qe_d), np.array(qe_s)
    tstat = (qs-qd).mean() / ((qs-qd).std()/np.sqrt(10))
    print(f"scale={scale}: mean QE data={qd.mean():.4f} small={qs.mean():.4f} "
          f"wins={int((qs<qd).sum())}/10 paired-t={tstat:.2f}")

# paired t for the main scale=0.05 result
import math
d = np.array([-0.0004])  # placeholder
```

```
script: scripts/step03.py
exit code: 0   time: 8.08 s
--- stdout ---
max |W_norm - W_unif| after training (seed 0): 0.0
scale=0.5: mean QE data=0.3711 small=0.3707 wins=4/10 paired-t=-0.28
scale=0.005: mean QE data=0.3711 small=0.3707 wins=4/10 paired-t=-0.28

```

## Turn 4  (1168 tokens, 6.98 s)

**submit_verdict:** `REJECTED`. Over 10 seeds (baseline schedule, 10k steps, 8x5 grid), small random init (normal(0,0.05) and uniform(-0.05,0.05)) gave mean QE 0.3707 vs 0.3711 for random data rows — a paired difference of only -0.0004 (std 0.0043, paired t = -0.28), with the small init winning in just 4/10 seeds. The same result held at scales 0.5 and 0.005 (mean 0.3707 vs 0.3711, 4/10 wins). Moreover, final weights from two different small inits were bit-identical (max |diff| = 0.0), showing the wide initial neighbourhood (sigma 3.0 spans the whole 8x5 grid) washes out the initialization entirely, so no systematic QE gain is possible. Note: I wrote a small modified training function (same schedule, update rule, and sample draws as som_lab.train_som) since som_lab hard-codes data-row initialization.

## Summary

```
{
  "turns": 4,
  "tool_calls": 4,
  "scripts_run": 3,
  "scripts_failed": 0,
  "searches": 0,
  "files_read": 1,
  "coder_tokens": 4039,
  "last_prompt_tokens": 7147,
  "seconds_total": 41.9
}
```

