"""Self-organizing map (SOM) for the iris data.

Runs the training twice: once with plain Python loops (simple version) and
once with vectorized NumPy (fast version), then compares the final weights.

Outputs: weights.csv, nodes.csv, results.json
"""
import json
import math

import numpy as np

N_ROWS = 8
N_COLS = 5
N_NODES = N_ROWS * N_COLS
STEPS = 10000


def read_iris(path="iris.csv"):
    """Return z-scored measurements (150 x 4, population std) and species names."""
    with open(path, "r") as fh:
        lines = [ln.strip() for ln in fh if ln.strip()]
    def clean(parts):
        return [p.strip().strip('"').strip("'") for p in parts]

    header = clean(lines[0].split(","))
    assert header[:4] == ["Sepal.Length", "Sepal.Width", "Petal.Length", "Petal.Width"], header
    raw = []
    species = []
    for ln in lines[1:]:
        parts = clean(ln.split(","))
        raw.append([float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])])
        species.append(parts[4])
    x = np.array(raw, dtype=float)
    n = x.shape[0]
    mean = x.sum(axis=0) / n          # divide by n, not n - 1
    var = ((x - mean) ** 2).sum(axis=0) / n
    std = np.sqrt(var)
    z = (x - mean) / std
    return z, species


def read_index_list(path, header_first_word):
    with open(path, "r") as fh:
        lines = [ln.strip() for ln in fh if ln.strip()]
    first = lines[0].split(",")[0].strip().lower()
    assert first == header_first_word, "unexpected header %r in %s" % (lines[0], path)
    return [int(ln.split(",")[0].strip()) for ln in lines[1:]]


def node_geometry():
    """row and column of every node k = 0 .. 39 (row = k div 5, col = k mod 5)."""
    rows = [k // N_COLS for k in range(N_NODES)]
    cols = [k % N_COLS for k in range(N_NODES)]
    return rows, cols


def squared_d2(rows, cols):
    """(row_k - row_b)^2 + (col_k - col_b)^2 for every node k and best node b."""
    d2 = np.empty((N_NODES, N_NODES), dtype=float)
    for b in range(N_NODES):
        for k in range(N_NODES):
            d2[k, b] = float((rows[k] - rows[b]) ** 2 + (cols[k] - cols[b]) ** 2)
    return d2


def train_simple(x, start_w, order, d2):
    """Plain-loop training. Returns final weights (list of 40 lists of 4 floats)."""
    w = [[float(v) for v in row] for row in start_w]
    for t in range(STEPS):
        xi = x[order[t]]
        # best node: smallest squared Euclidean distance, ties -> lower number
        best_b = 0
        best_d = math.inf
        for k in range(N_NODES):
            acc = 0.0
            for j in range(4):
                diff = xi[j] - w[k][j]
                acc += diff * diff
            if acc < best_d:
                best_d = acc
                best_b = k
        frac = t / (STEPS - 1)
        alpha = 0.5 * (0.01 / 0.5) ** frac
        sigma = 3.0 * (0.5 / 3.0) ** frac
        two_sigma_sq = 2.0 * sigma * sigma
        for k in range(N_NODES):
            h = math.exp(-d2[k][best_b] / two_sigma_sq)
            coef = alpha * h
            wk = w[k]
            for j in range(4):
                wk[j] = wk[j] + coef * (xi[j] - wk[j])
    return w


def train_fast(x, start_w, order, d2):
    """Vectorized NumPy training, same mathematics as train_simple."""
    w = np.array(start_w, dtype=float)          # copy
    for t in range(STEPS):
        xi = x[order[t]]
        diff = xi - w                           # (40, 4)
        dist = (diff * diff).sum(axis=1)        # squared Euclidean distance
        b = int(np.argmin(dist))                # argmin -> first (lowest) index on ties
        frac = t / (STEPS - 1)
        alpha = 0.5 * (0.01 / 0.5) ** frac
        sigma = 3.0 * (0.5 / 3.0) ** frac
        h = np.exp(-d2[:, b] / (2.0 * sigma * sigma))
        w = w + (alpha * h)[:, None] * diff
    return w


def best_node(x, w):
    """Best node of every flower (lowest index wins ties)."""
    diff = x[:, None, :] - w[None, :, :]
    dist = (diff * diff).sum(axis=2)
    return np.argmin(dist, axis=1), dist


def metrics(z, species, w):
    nodes, dist = best_node(z, w)
    n = z.shape[0]

    # quantization error: mean Euclidean distance to the best node
    dmin = np.sqrt(dist[np.arange(n), nodes])
    qe = float(dmin.mean())

    # topological error: share of flowers whose best and second best node are
    # not neighbours (rows and columns differ by at most 1, diagonal counts)
    rows = [k // N_COLS for k in range(N_NODES)]
    cols = [k % N_COLS for k in range(N_NODES)]
    second = np.empty(n, dtype=int)
    for i in range(n):
        order_idx = np.argsort(dist[i], kind="stable")   # ties -> lower index
        second[i] = int(order_idx[1])
    not_neighbour = 0
    for i in range(n):
        b, s = int(nodes[i]), int(second[i])
        if abs(rows[b] - rows[s]) > 1 or abs(cols[b] - cols[s]) > 1:
            not_neighbour += 1
    te = not_neighbour / n

    # nodes used: nodes that are the best node of at least one flower
    nodes_used = int(len(set(int(v) for v in nodes)))

    # purity: share of flowers in the most frequent species of their node
    counts = {}
    for i in range(n):
        counts.setdefault(int(nodes[i]), {}).setdefault(species[i], 0)
        counts[int(nodes[i])][species[i]] += 1
    pure = 0
    for node, sp in counts.items():
        pure += max(sp.values())
    purity = pure / n

    return qe, te, nodes_used, purity, nodes


def main():
    z, species = read_iris("iris.csv")
    start_ids = read_index_list("start.csv", "flower")
    order = read_index_list("order.csv", "flower")
    assert len(start_ids) == N_NODES
    assert len(order) == STEPS

    rows, cols = node_geometry()
    d2_list = squared_d2(rows, cols)
    d2 = np.array(d2_list, dtype=float)

    start_w = [list(z[i]) for i in start_ids]

    w_simple = train_simple(z, start_w, order, d2_list)
    w_fast = train_fast(z, start_w, order, d2)

    w_simple_arr = np.array(w_simple, dtype=float)
    max_diff = float(np.abs(w_simple_arr - w_fast).max())

    w = w_fast  # the fast result is the reported one

    # ---- weights.csv -------------------------------------------------------
    with open("weights.csv", "w") as fh:
        fh.write("node,row,col,w1,w2,w3,w4\n")
        for k in range(N_NODES):
            vals = ",".join("%.16g" % w[k, j] for j in range(4))
            fh.write("%d,%d,%d,%s\n" % (k, rows[k], cols[k], vals))

    # ---- nodes.csv ---------------------------------------------------------
    qe, te, nodes_used, purity, nodes = metrics(z, species, w)
    with open("nodes.csv", "w") as fh:
        fh.write("flower,node\n")
        for i in range(z.shape[0]):
            fh.write("%d,%d\n" % (i, int(nodes[i])))

    # ---- results.json ------------------------------------------------------
    results = {
        "qe": qe,
        "te": te,
        "nodes_used": nodes_used,
        "purity": purity,
        "max_diff": max_diff,
    }
    with open("results.json", "w") as fh:
        json.dump(results, fh, indent=2)
        fh.write("\n")

    print("qe         = %.12f" % qe)
    print("te         = %.12f" % te)
    print("nodes_used = %d" % nodes_used)
    print("purity     = %.12f" % purity)
    print("max_diff   = %.3e" % max_diff)


if __name__ == "__main__":
    main()