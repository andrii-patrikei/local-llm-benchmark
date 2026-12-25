import csv, json, math
import numpy as np

ROWS = 8
COLS = 5
N_NODES = 40
N_STEPS = 10000

def load_iris():
    X = []
    species = []
    with open("iris.csv", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            X.append([float(row["Sepal.Length"]), float(row["Sepal.Width"]),
                      float(row["Petal.Length"]), float(row["Petal.Width"])])
            species.append(row["Species"].strip())
    return np.array(X, dtype=np.float64), species

def load_ids(path):
    vals = []
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            vals.append(int(row["flower"]))
    return vals

def train_simple(Z, start, order):
    # plain loops, double precision (Python float = double)
    W = [[float(Z[s][j]) for j in range(4)] for s in start]
    rows = [k // COLS for k in range(N_NODES)]
    cols = [k % COLS for k in range(N_NODES)]
    for t in range(N_STEPS):
        x = Z[order[t]]
        # best node: smallest squared Euclidean distance, lowest index on tie
        best = 0
        best_d2 = None
        for k in range(N_NODES):
            d2 = 0.0
            for j in range(4):
                diff = float(x[j]) - W[k][j]
                d2 += diff * diff
            if best_d2 is None or d2 < best_d2:
                best_d2 = d2
                best = k
        frac = t / 9999.0
        alpha = 0.5 * (0.01 / 0.5) ** frac
        sigma = 3.0 * (0.5 / 3.0) ** frac
        denom = 2.0 * sigma * sigma
        br, bc = rows[best], cols[best]
        for k in range(N_NODES):
            dr = rows[k] - br
            dc = cols[k] - bc
            d2 = dr * dr + dc * dc
            factor = alpha * math.exp(-d2 / denom)
            for j in range(4):
                W[k][j] += factor * (float(x[j]) - W[k][j])
    return np.array(W, dtype=np.float64)

def train_fast(Z, start, order):
    W = Z[start].astype(np.float64).copy()  # shape (40,4), node order
    rows = np.array([k // COLS for k in range(N_NODES)], dtype=np.float64)
    cols = np.array([k % COLS for k in range(N_NODES)], dtype=np.float64)
    # grid_dist2[k, b] = squared grid distance between node k and node b
    grid_dist2 = (rows[:, None] - rows[None, :]) ** 2 + (cols[:, None] - cols[None, :]) ** 2
    order_arr = np.array(order, dtype=int)
    for t in range(N_STEPS):
        x = Z[order_arr[t]]
        # squared distances, argmin gives lowest index on tie
        diff = W - x  # (40,4)
        d2 = np.sum(diff * diff, axis=1)
        b = int(np.argmin(d2))
        frac = t / 9999.0
        alpha = 0.5 * (0.01 / 0.5) ** frac
        sigma = 3.0 * (0.5 / 3.0) ** frac
        factors = alpha * np.exp(-grid_dist2[:, b] / (2.0 * sigma * sigma))
        W += factors[:, None] * (x - W)
    return W

def main():
    X, species = load_iris()
    start = load_ids("start.csv")
    order = load_ids("order.csv")
    assert len(X) == 150 and len(start) == 40 and len(order) == 10000
    # Z-score, population std (divide by n)
    mean = np.mean(X, axis=0)
    std = np.sqrt(np.mean((X - mean) ** 2, axis=0))
    Z = (X - mean) / std

    W_simple = train_simple(Z, start, order)
    W_fast = train_fast(Z, start, order)
    max_diff = float(np.max(np.abs(W_simple - W_fast)))

    # Use fast final weights (identical within max_diff)
    W = W_fast

    # Best and second best for each flower
    # diff shape (150,40,4)
    diff = Z[:, None, :] - W[None, :, :]
    d2 = np.sum(diff * diff, axis=2)  # (150,40)
    best = np.argmin(d2, axis=1)
    # second best: sort ascending; argmin gives lowest index on tie for best,
    # for second we take second entry of sorted order
    sorted_idx = np.argsort(d2, axis=1, kind="stable")
    second = sorted_idx[:, 1]
    dist_best = np.sqrt(d2[np.arange(150), best])
    qe = float(np.mean(dist_best))

    rows_arr = np.array([k // COLS for k in range(N_NODES)])
    cols_arr = np.array([k % COLS for k in range(N_NODES)])
    neighbour = (np.abs(rows_arr[best] - rows_arr[second]) <= 1) & (np.abs(cols_arr[best] - cols_arr[second]) <= 1)
    te = float(np.mean(~neighbour))

    nodes_used = int(len(np.unique(best)))

    # purity
    correct = 0
    for k in range(N_NODES):
        idx = [i for i in range(150) if best[i] == k]
        if idx:
            counts = {}
            for i in idx:
                counts[species[i]] = counts.get(species[i], 0) + 1
            correct += max(counts.values())  # only one species counts on tie
    purity = correct / 150.0

    with open("weights.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node", "row", "col", "w1", "w2", "w3", "w4"])
        for k in range(N_NODES):
            w.writerow([k, k // COLS, k % COLS] + [f"{float(v):.15f}" for v in W[k]])

    with open("nodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["flower", "node"])
        for i in range(150):
            w.writerow([i, int(best[i])])

    with open("results.json", "w") as f:
        json.dump({"qe": qe, "te": te, "nodes_used": nodes_used,
                   "purity": purity, "max_diff": max_diff}, f, indent=2)
    print(f"qe={qe} te={te} nodes_used={nodes_used} purity={purity} max_diff={max_diff}")

if __name__ == "__main__":
    main()
