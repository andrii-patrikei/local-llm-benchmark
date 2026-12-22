"""som_lab: a small, importable SOM toolkit for the agent experiments.

Adapted from code/som_python_v5/som_iris.py (written by the local Qwen model
in the benchmark and reviewed by hand). The maths is unchanged; this version
only turns the fixed constants into parameters so agents can run experiments:
other grid sizes, step counts, decay schedules and seeds.

With the defaults (8 x 5 grid, 10,000 steps, alpha 0.5 -> 0.01,
sigma 3.0 -> 0.5, seed 42) it reproduces the benchmark run exactly:
QE 0.3706, TE 0.0267, 35 / 40 nodes used, purity 0.9667.

Training runs in compiled code when it can (som_core.c, bit for bit the same
weights, about 20 times faster), else in the NumPy loop below.

Quick use:
    from som_lab import load_iris, train_som, train_many, evaluate, evaluate_many
    X, Xz, y = load_iris()
    W, info = train_som(Xz, seed=42)
    print(evaluate(Xz, W, y, rows=8, cols=5))
    m = evaluate_many(Xz, train_many(Xz, seeds=range(200)), y, 8, 5)   # under 1 s
    print(m["qe"].mean(), m["te"].mean())
"""
import csv
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    import som_core
except ImportError:                      # a lone copy of this file still works
    som_core = None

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
def initial_weights(Xz, rows, cols, init, seed, init_scale=0.05):
    """Starting weights for the options other than "data".

    Uses its own random stream (seed, 1), so the SAMPLE ORDER in train_som is
    the same for every init: comparisons between inits are then fair.
      "uniform": uniform in [-init_scale, init_scale]
      "normal":  normal with mean 0 and sd init_scale
      "pca":     a flat sheet spanned by the first two principal components
                 (rows along PC1, cols along PC2, +-2 sd), no randomness
      an array:  used as given, shape (rows*cols, n_features)
    """
    n_nodes, p = rows * cols, Xz.shape[1]
    if isinstance(init, np.ndarray):
        if init.shape != (n_nodes, p):
            raise ValueError(f"init array must have shape {(n_nodes, p)}, got {init.shape}")
        return init.astype(float).copy()
    rng = np.random.default_rng([seed, 1])
    if init == "uniform":
        return rng.uniform(-init_scale, init_scale, size=(n_nodes, p))
    if init == "normal":
        return rng.normal(0.0, init_scale, size=(n_nodes, p))
    if init == "pca":
        mean = Xz.mean(axis=0)
        _, s, vt = np.linalg.svd(Xz - mean, full_matrices=False)
        sd = s / np.sqrt(len(Xz))
        a = np.linspace(-2, 2, rows) if rows > 1 else np.zeros(1)
        b = np.linspace(-2, 2, cols) if cols > 1 else np.zeros(1)
        r = np.repeat(a, cols)
        c = np.tile(b, rows)
        return mean + np.outer(r * sd[0], vt[0]) + np.outer(c * sd[1], vt[1])
    raise ValueError(f"unknown init {init!r}: use 'data', 'uniform', 'normal', 'pca' or an array")


def train_som(Xz, rows=8, cols=5, steps=10_000, alpha=(0.5, 0.01),
              sigma=(3.0, 0.5), seed=42, record_every=0, init="data",
              init_scale=0.05):
    """Train a SOM. Same random draws and update rule as the benchmark script.

    Random draws (in this order, from numpy.random.default_rng(seed)):
      1. rows*cols initial weight rows (random data rows)
      2. one sample index per step
    Draw 1 happens for every init, so the sample order depends only on the
    seed. init="data" (default) is the benchmark start; "uniform", "normal",
    "pca" or an array use initial_weights() instead.

    Returns (W, info). W has shape (rows*cols, n_features), node k sits at
    grid row k // cols, column k % cols. info holds W0, the sample order, the
    BMU per step and, if record_every > 0, the QE every record_every steps.
    """
    n = len(Xz)
    rng = np.random.default_rng(seed)
    init_rows = rng.integers(0, n, size=rows * cols)
    sample_idx = rng.integers(0, n, size=steps)
    if isinstance(init, str) and init == "data":
        W0 = Xz[init_rows].astype(float)          # the benchmark's start
    else:
        W0 = initial_weights(Xz, rows, cols, init, seed, init_scale)

    W = W0.copy()
    bmus = np.empty(steps, dtype=int)
    qe_trace = []
    fast = som_core is not None and som_core.lib() is not None and alpha[0] and sigma[0]
    if fast:                              # compiled loop, in pieces that end at every QE record
        a, s2 = som_core.schedule(steps, alpha, sigma)
        ends = list(range(record_every, steps + 1, record_every)) if record_every else []
        t0 = 0
        for t1 in ends + [steps] * (not ends or ends[-1] != steps):
            bmus[t0:t1] = som_core.steps(W, Xz, sample_idx[t0:t1], a[t0:t1], s2[t0:t1], rows, cols)
            if record_every and t1 % record_every == 0:
                qe_trace.append((t1, quantisation_error(distances(Xz, W))))
            t0 = t1
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    for t in range(0 if not fast else steps, steps):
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
            "qe_trace": qe_trace, "rows": rows, "cols": cols, "init": init if isinstance(init, str) else "array"}
    return W, info


def train_many(Xz, seeds, threads=None, **settings):
    """One map per seed, trained in parallel. settings: the options of train_som.
    Returns the weights as one array of shape (n_seeds, rows*cols, n_features)."""
    threads = threads or int(os.environ.get("SOM_THREADS", 2))
    with ThreadPoolExecutor(threads) as pool:
        return np.stack(list(pool.map(lambda s: train_som(Xz, seed=int(s), **settings)[0], seeds)))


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


def evaluate_many(Xz, Ws, y, rows, cols):
    """evaluate() for every map of train_many: a dict of arrays, one value per seed."""
    ms = [evaluate(Xz, W, y, rows, cols) for W in Ws]
    return {k: np.array([m[k] for m in ms]) for k in ms[0]}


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
