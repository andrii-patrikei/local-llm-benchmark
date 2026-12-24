import csv, json, math
import numpy as np

ROWS, COLS = 8, 5
N_NODES = ROWS * COLS
N_FLOWERS = 150
N_STEPS = 10000

def load_iris():
    rows = []
    species = []
    with open("iris.csv", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append([float(r["Sepal.Length"]), float(r["Sepal.Width"]),
                         float(r["Petal.Length"]), float(r["Petal.Width"])])
            species.append(r["Species"].strip('"').strip())
    return np.array(rows, dtype=np.float64), species

def load_ints(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        # header is "flower"
        vals = []
        for r in reader:
            # first value
            v = next(iter(r.values()))
            vals.append(int(v))
    return vals

def zscore(data):
    mean = np.mean(data, axis=0)
    std = np.sqrt(np.mean((data - mean) ** 2, axis=0))  # divide by n
    return (data - mean) / std

# Simple version: plain loops, python lists
def train_simple(X_list, start, order):
    # X_list: list of lists
    w = [[X_list[start[k]][j] for j in range(4)] for k in range(N_NODES)]
    rows = [k // COLS for k in range(N_NODES)]
    cols = [k % COLS for k in range(N_NODES)]
    for t in range(N_STEPS):
        x = X_list[order[t]]
        # best node
        best = 0
        best_dist = None
        for k in range(N_NODES):
            d2 = 0.0
            for j in range(4):
                diff = x[j] - w[k][j]
                d2 += diff * diff
            if best_dist is None or d2 < best_dist:
                best_dist = d2
                best = k
        frac = t / 9999.0
        alpha = 0.5 * (0.01 / 0.5) ** frac
        sigma = 3.0 * (0.5 / 3.0) ** frac
        denom = 2.0 * sigma * sigma
        br, bc = rows[best], cols[best]
        for k in range(N_NODES):
            dr = rows[k] - br
            dc = cols[k] - bc
            d2_grid = dr * dr + dc * dc
            factor = alpha * math.exp(-d2_grid / denom)
            for j in range(4):
                w[k][j] = w[k][j] + factor * (x[j] - w[k][j])
    return w

# Fast version: numpy vectorised
def train_fast(X, start, order):
    w = np.array([X[start[k]] for k in range(N_NODES)], dtype=np.float64)  # (40,4)
    node_rows = np.array([k // COLS for k in range(N_NODES)], dtype=np.float64)
    node_cols = np.array([k % COLS for k in range(N_NODES)], dtype=np.float64)
    order_arr = np.array(order, dtype=np.int64)
    for t in range(N_STEPS):
        x = X[order_arr[t]]  # (4,)
        diff = w - x  # (40,4)
        dist2 = np.sum(diff * diff, axis=1)
        best = int(np.argmin(dist2))  # first minimum = lower number
        frac = t / 9999.0
        alpha = 0.5 * (0.01 / 0.5) ** frac
        sigma = 3.0 * (0.5 / 3.0) ** frac
        d2_grid = (node_rows - (best // COLS)) ** 2 + (node_cols - (best % COLS)) ** 2
        factor = alpha * np.exp(-d2_grid / (2.0 * sigma * sigma))  # (40,)
        w = w + factor[:, None] * (x - w)
    return w

def main():
    data, species = load_iris()
    X = zscore(data)
    start = load_ints("start.csv")
    order = load_ints("order.csv")
    assert len(start) == 40 and len(order) == 10000 and len(X) == 150

    X_list = [[float(v) for v in row] for row in X]
    w_simple = train_simple(X_list, start, order)
    w_fast = train_fast(X, start, order)

    w_simple_np = np.array(w_simple, dtype=np.float64)
    max_diff = float(np.max(np.abs(w_simple_np - w_fast)))
    # Use fast (vectorised) final weights for outputs; they should match simple.
    w = w_fast

    # Metrics with final weights
    # Distances (150,40)
    diff = X[:, None, :] - w[None, :, :]  # (150,40,4)
    dist2 = np.sum(diff * diff, axis=2)
    dist = np.sqrt(dist2)

    # BMU: argmin (first)
    bmu = np.argmin(dist2, axis=1)
    qe = float(np.mean(np.min(dist, axis=1)))

    # Second best: sorted by (dist2, node index)
    # Use lexsort: primary dist2, secondary node index
    node_idx = np.arange(N_NODES)
    # For each flower, order nodes by dist2 then index
    # np.lexsort keys last is primary
    te_count = 0
    for i in range(N_FLOWERS):
        ordered = np.lexsort((node_idx, dist2[i]))
        b = int(ordered[0]); s = int(ordered[1])
        if not (abs((b // COLS) - (s // COLS)) <= 1 and abs((b % COLS) - (s % COLS)) <= 1):
            te_count += 1
    te = te_count / N_FLOWERS
    nodes_used = int(len(np.unique(bmu)))

    # purity
    correct = 0
    for k in range(N_NODES):
        members = [species[i] for i in range(N_FLOWERS) if bmu[i] == k]
        if members:
            counts = {}
            for s in members:
                counts[s] = counts.get(s, 0) + 1
            correct += max(counts.values())
    purity = correct / N_FLOWERS

    with open("weights.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["node", "row", "col", "w1", "w2", "w3", "w4"])
        for k in range(N_NODES):
            writer.writerow([k, k // COLS, k % COLS] + [format(float(v), ".15g") for v in w[k]])

    with open("nodes.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["flower", "node"])
        for i in range(N_FLOWERS):
            writer.writerow([i, int(bmu[i])])

    with open("results.json", "w") as f:
        json.dump({"qe": qe, "te": te, "nodes_used": nodes_used,
                   "purity": purity, "max_diff": max_diff}, f, indent=2)

    print(f"qe={qe} te={te} nodes_used={nodes_used} purity={purity} max_diff={max_diff}")

if __name__ == "__main__":
    main()
