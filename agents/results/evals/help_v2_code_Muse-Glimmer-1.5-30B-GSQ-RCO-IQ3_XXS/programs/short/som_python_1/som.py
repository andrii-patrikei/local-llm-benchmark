import csv, json, math
import numpy as np

ROWS = 8
COLS = 5
N_NODES = 40
N_STEPS = 10000

def load_data():
    with open("iris.csv", newline="") as f:
        reader = csv.DictReader(f)
        data = []
        species = []
        for row in reader:
            data.append([float(row["Sepal.Length"]), float(row["Sepal.Width"]),
                         float(row["Petal.Length"]), float(row["Petal.Width"])])
            species.append(row["Species"].strip('"').strip())
    X = np.array(data, dtype=np.float64)
    with open("start.csv", newline="") as f:
        start = [int(r["flower"]) for r in csv.DictReader(f)]
    with open("order.csv", newline="") as f:
        order = [int(r["flower"]) for r in csv.DictReader(f)]
    return X, species, start, order

def zscore(X):
    mean = np.mean(X, axis=0)
    # population std: divide by n
    var = np.mean((X - mean) ** 2, axis=0)
    std = np.sqrt(var)
    return (X - mean) / std

def train_simple(Z, start, order):
    # plain loops, Python lists
    n = len(Z)
    # initial weights as lists
    W = [[float(Z[start[k], j]) for j in range(4)] for k in range(N_NODES)]
    rows = [k // COLS for k in range(N_NODES)]
    cols = [k % COLS for k in range(N_NODES)]
    for t in range(N_STEPS):
        x = Z[order[t]]
        # best node: smallest squared distance, tie -> lower number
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
        alpha = 0.5 * (0.01 / 0.5) ** (t / 9999)
        sigma = 3.0 * (0.5 / 3.0) ** (t / 9999)
        denom = 2.0 * sigma * sigma
        br, bc = rows[best], cols[best]
        for k in range(N_NODES):
            dr = rows[k] - br
            dc = cols[k] - bc
            d2 = dr * dr + dc * dc
            factor = alpha * math.exp(-d2 / denom)
            for j in range(4):
                W[k][j] = W[k][j] + factor * (float(x[j]) - W[k][j])
    return np.array(W, dtype=np.float64)

def train_fast(Z, start, order):
    W = np.array([Z[start[k]] for k in range(N_NODES)], dtype=np.float64)
    rows = np.array([k // COLS for k in range(N_NODES)])
    cols = np.array([k % COLS for k in range(N_NODES)])
    order_arr = np.array(order, dtype=int)
    for t in range(N_STEPS):
        x = Z[order_arr[t]]
        # squared Euclidean distances, argmin gives first (lowest) on tie
        diff = W - x
        d2_nodes = np.sum(diff * diff, axis=1)
        best = int(np.argmin(d2_nodes))
        alpha = 0.5 * (0.01 / 0.5) ** (t / 9999)
        sigma = 3.0 * (0.5 / 3.0) ** (t / 9999)
        d2_grid = (rows - rows[best]) ** 2 + (cols - cols[best]) ** 2
        factors = alpha * np.exp(-d2_grid.astype(np.float64) / (2.0 * sigma * sigma))
        W = W + factors[:, None] * (x - W)
    return W

def main():
    X, species, start, order = load_data()
    Z = zscore(X)

    W_simple = train_simple(Z, start, order)
    W_fast = train_fast(Z, start, order)
    max_diff = float(np.max(np.abs(W_simple - W_fast))) if W_fast.size else 0.0
    W = W_fast  # final weights (fast version; difference checked)

    # best / second best for all flowers
    diff = Z[:, None, :] - W[None, :, :]  # 150 x 40 x 4
    dist2 = np.sum(diff * diff, axis=2)
    dist = np.sqrt(dist2)
    best_nodes = np.argmin(dist2, axis=1)  # first on tie
    # second best: sort distances; need second smallest distinct node
    sorted_idx = np.argsort(dist2, axis=1, kind="stable")
    second_nodes = sorted_idx[:, 1]

    qe = float(np.mean(dist[np.arange(len(Z)), best_nodes]))
    rows_arr = np.array([k // COLS for k in range(N_NODES)])
    cols_arr = np.array([k % COLS for k in range(N_NODES)])
    te_count = 0
    for i in range(len(Z)):
        b = int(best_nodes[i]); s = int(second_nodes[i])
        if not (abs(int(rows_arr[b]) - int(rows_arr[s])) <= 1 and abs(int(cols_arr[b]) - int(cols_arr[s])) <= 1):
            te_count += 1
    te = te_count / len(Z)
    nodes_used = int(len(np.unique(best_nodes)))

    # purity
    pure_count = 0
    for k in range(N_NODES):
        idx = [i for i in range(len(Z)) if int(best_nodes[i]) == k]
        if not idx:
            continue
        counts = {}
        for i in idx:
            counts[species[i]] = counts.get(species[i], 0) + 1
        # max frequency; tie does not change count
        pure_count += max(counts.values())
    purity = pure_count / len(Z)

    with open("weights.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node", "row", "col", "w1", "w2", "w3", "w4"])
        for k in range(N_NODES):
            w.writerow([k, k // COLS, k % COLS] + [format(float(v), ".15g") for v in W[k]])

    with open("nodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["flower", "node"])
        for i in range(len(Z)):
            w.writerow([i, int(best_nodes[i])])

    with open("results.json", "w") as f:
        json.dump({"qe": qe, "te": te, "nodes_used": nodes_used,
                   "purity": purity, "max_diff": max_diff}, f, indent=2)
    print(f"qe={qe} te={te} nodes_used={nodes_used} purity={purity} max_diff={max_diff}")

if __name__ == "__main__":
    main()
