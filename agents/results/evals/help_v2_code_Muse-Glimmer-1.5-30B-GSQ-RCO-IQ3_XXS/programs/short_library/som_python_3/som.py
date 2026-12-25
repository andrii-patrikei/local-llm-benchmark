import csv, json, math
import numpy as np

ROWS, COLS = 8, 5
N_NODES = ROWS * COLS
N_STEPS = 10000

def read_iris():
    rows = []
    with open("iris.csv", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(([float(row["Sepal.Length"]), float(row["Sepal.Width"]),
                         float(row["Petal.Length"]), float(row["Petal.Width"])],
                         row["Species"].strip()))
    return rows

def read_numbers(path):
    vals = []
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            vals.append(int(row["flower"]))
    return vals

def main():
    data = read_iris()
    X_raw = np.array([d[0] for d in data], dtype=np.float64)
    species = [d[1] for d in data]
    start = read_numbers("start.csv")
    order = read_numbers("order.csv")
    assert len(X_raw) == 150 and len(start) == 40 and len(order) == 10000

    # Z-score, population std (divide by n)
    mean = X_raw.mean(axis=0)
    std = X_raw.std(axis=0)  # ddof=0 by default
    X = (X_raw - mean) / std

    rows = [k // COLS for k in range(N_NODES)]
    cols = [k % COLS for k in range(N_NODES)]

    # ---------- Simple version: plain loops ----------
    # weights as list of lists
    w_simple = []
    for k in range(N_NODES):
        w_simple.append([float(X[start[k], j]) for j in range(4)])

    for t in range(N_STEPS):
        x = [float(X[order[t], j]) for j in range(4)]
        # best node: smallest squared Euclidean, tie -> lower number
        best = 0
        best_d2 = None
        for k in range(N_NODES):
            d2 = 0.0
            for j in range(4):
                diff = x[j] - w_simple[k][j]
                d2 += diff * diff
            if best_d2 is None or d2 < best_d2:
                best_d2 = d2
                best = k
        frac = t / 9999.0
        alpha = 0.5 * (0.01 / 0.5) ** frac
        sigma = 3.0 * (0.5 / 3.0) ** frac
        denom = 2.0 * sigma * sigma
        for k in range(N_NODES):
            dr = rows[k] - rows[best]
            dc = cols[k] - cols[best]
            d2g = dr * dr + dc * dc
            h = alpha * math.exp(-d2g / denom)
            for j in range(4):
                w_simple[k][j] += h * (x[j] - w_simple[k][j])

    # ---------- Fast version: NumPy ----------
    w_fast = np.array([X[start[k]] for k in range(N_NODES)], dtype=np.float64)
    row_arr = np.array(rows, dtype=np.float64)
    col_arr = np.array(cols, dtype=np.float64)
    # grid distance squared between all node pairs
    d2_grid = (row_arr[:, None] - row_arr[None, :]) ** 2 + (col_arr[:, None] - col_arr[None, :]) ** 2

    for t in range(N_STEPS):
        x = X[order[t]]
        # squared Euclidean distances, argmin picks first (lowest) on ties
        diffs = w_fast - x
        d2 = np.sum(diffs * diffs, axis=1)
        b = int(np.argmin(d2))
        frac = t / 9999.0
        alpha = 0.5 * (0.01 / 0.5) ** frac
        sigma = 3.0 * (0.5 / 3.0) ** frac
        influence = alpha * np.exp(-d2_grid[b] / (2.0 * sigma * sigma))
        w_fast += influence[:, None] * (x[None, :] - w_fast)

    max_diff = float(np.max(np.abs(np.array(w_simple, dtype=np.float64) - w_fast)))
    # Use fast version as final weights (both agree to within max_diff)
    W = w_fast

    # Best node (and second best) for each flower, tie -> lower number
    best_nodes = []
    qe_sum = 0.0
    te_count = 0
    for i in range(150):
        diffs = W - X[i]
        d2 = np.sum(diffs * diffs, axis=1)
        order_idx = sorted(range(N_NODES), key=lambda k: (d2[k], k))
        b = order_idx[0]
        second = order_idx[1]
        best_nodes.append(b)
        qe_sum += math.sqrt(float(d2[b]))
        if not (abs(rows[b] - rows[second]) <= 1 and abs(cols[b] - cols[second]) <= 1):
            te_count += 1
    qe = qe_sum / 150.0
    te = te_count / 150.0
    nodes_used = len(set(best_nodes))

    # purity: per node, count of flowers of the most frequent species (one species on ties)
    purity_sum = 0
    for k in range(N_NODES):
        counts = {}
        for i, b in enumerate(best_nodes):
            if b == k:
                counts[species[i]] = counts.get(species[i], 0) + 1
        if counts:
            purity_sum += max(counts.values())
    purity = purity_sum / 150.0

    with open("weights.csv", "w", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["node", "row", "col", "w1", "w2", "w3", "w4"])
        for k in range(N_NODES):
            wcsv.writerow([k, rows[k], cols[k]] + [format(float(v), ".17g") for v in W[k]])

    with open("nodes.csv", "w", newline="") as f:
        ncsv = csv.writer(f)
        ncsv.writerow(["flower", "node"])
        for i, b in enumerate(best_nodes):
            ncsv.writerow([i, b])

    results = {"qe": qe, "te": te, "nodes_used": nodes_used, "purity": purity, "max_diff": max_diff}
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(results)

if __name__ == "__main__":
    main()
