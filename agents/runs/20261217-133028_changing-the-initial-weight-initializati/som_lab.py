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
            raise FileNotFoundError("iris.csv not found")
    X, y = [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            X.append([float(row[c]) for c in FEATURES])
            y.append(row["Species"])
    X = np.array(X)
    y = np.array(y)
    Xz = (X - X.mean(axis=0)) / X.std(axis=0)
    return X, Xz, y


# ------------------------------------------------------- schedule
def schedule(t, steps, alpha=(0.5, 0.01), sigma=(3.0, 0.5)):
    """Geometric (exponential) decay of BOTH alpha and sigma, t in 0..steps-1."""
    frac = t / (steps - 1) if steps > 1 else 0.0
    a = alpha[0] * (alpha[1] / alpha[0]) ** frac
    s = sigma[0] * (sigma[1] / sigma[0]) ** frac
    return a, s


# ------------------------------------------------------------- training
def train_som(Xz, rows=8, cols=5, steps=10_000, alpha=(0.5, 0.01),
              sigma=(3.0, 0.5), seed=42, record_every=0):
    """Train a SOM. Same random draws and update rule as the benchmark script.

    Random draws (in this order, from numpy.random.default_rng(seed)):
      1. rows*cols initial weight rows (random data rows)
      2. one sample index per step

    Returns (W, info). W has shape (rows*cols, n_features), node k sits at
    grid row k // cols, column k % cols. info holds W0, the sample order, the
    BMU per step and, if record_every > 0, the QE every record_every steps.
    """
    n = len(Xz)
    rng = np.random.default_rng(seed)
    init_rows = rng.integers(0, n, size=rows * cols)
    sample_idx = rng.integers(0, n, size=steps)
    W0 = Xz[init_rows].astype(float)

    W = W0.copy()
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    bmus = np.empty(steps, dtype=int)
    qe_trace = []
    for t in range(steps):
        a, s = schedule(t, steps, alpha, sigma)
        x = Xz[sample_idx[t]]
        d2 = ((W - x) ** 2).sum(axis=1)
        bmu = int(np.argmin(d2))
        bmus[t] = bmu
        dr = r - bmu // cols
        dc = c - bmu % cols
        h = np.exp(-(dr ** 2 + dc ** 2) / (2.0 * s ** 2))
        W += a * h[:, None] * (x - W)
        if record_every and (t + 1) % record_every == 0:
            qe_trace.append((t + 1, quantisation_error(distances(Xz, W))))
    info = {"W0": W0, "sample_idx": sample_idx, "bmus": bmus,
            "qe_trace": qe_trace, "rows": rows, "cols": cols}
    return W, info


# ------------------------------------------------------------ metrics
def distances(Xz, W):
    """Squared distances, shape (n_samples, n_nodes)."""
    return ((Xz[:, None, :] - W[None, :, :]) ** 2).sum(axis=2)


def quantisation_error(d2):
    """Mean distance from each sample to its BMU."""
    return float(np.sqrt(d2.min(axis=1)).mean())


def topographic_error(d2, cols):
    """Fraction of samples whose 1st and 2nd BMU are not 8-neighbours."""
    order = np.argsort(d2, axis=1)
    b1, b2 = order[:, 0], order[:, 1]
    r1, c1 = np.divmod(b1, cols)
    r2, c2 = np.divmod(b2, cols)
    adjacent = (np.abs(r1 - r2) <= 1) & (np.abs(c1 - c2) <= 1)
    return float((~adjacent).mean())


def purity(d2, y):
    """Sample-weighted majority purity over all used nodes."""
    assign = np.argmin(d2, axis=1)
    correct = 0
    for node in np.unique(assign):
        _, counts = np.unique(y[assign == node], return_counts=True)
        correct += counts.max()
    return float(correct / len(y))


def evaluate(Xz, W, y, rows, cols):
    """All four benchmark metrics in one dict."""
    d2 = distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    return {
        "qe": quantisation_error(d2),
        "te": topographic_error(d2, cols),
        "nodes_used": int(len(np.unique(assign))),
        "nodes_total": int(rows * cols),
        "purity": purity(d2, y),
    }


def node_species(Xz, W, y):
    """For each sample: its BMU node index. Handy for 'where does setosa go' tests."""
    return np.argmin(distances(Xz, W), axis=1)


# ---------------------------------------------------------------- self-test
if __name__ == "__main__":
    X, Xz, y = load_iris()
    W, info = train_som(Xz)
    m = evaluate(Xz, W, y, 8, 5)
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()})
    expected = {"qe": 0.3706, "te": 0.0267, "nodes_used": 35, "purity": 0.9667}
    ok = (round(m["qe"], 4) == expected["qe"] and round(m["te"], 4) == expected["te"]
          and m["nodes_used"] == expected["nodes_used"]
          and round(m["purity"], 4) == expected["purity"])
    print("matches benchmark run:", ok)
