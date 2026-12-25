import csv, json, math
import numpy as np

ROWS, COLS, N_NODES, DIM = 8, 5, 40, 4
N_FLOWERS = 150
N_STEPS = 10000

def read_iris():
    rows = []
    species = []
    with open("iris.csv", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append([float(r["Sepal.Length"]), float(r["Sepal.Width"]),
                         float(r["Petal.Length"]), float(r["Petal.Width"])])
            species.append(r["Species"].strip())
    return rows, species

def read_indices(path):
    vals = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            vals.append(int(r["flower"]))
    return vals

def zscore(data):
    arr = np.array(data, dtype=np.float64)
    mean = arr.mean(axis=0)
    # population std: divide by n
    var = ((arr - mean) ** 2).mean(axis=0)
    std = np.sqrt(var)
    return (arr - mean) / std, mean, std

def train_simple(Z_list, start, order):
    # plain loops, Python floats (double precision)
    W = [[Z_list[start[k]][j] for j in range(DIM)] for k in range(N_NODES)]
    rows_k = [k // COLS for k in range(N_NODES)]
    cols_k = [k % COLS for k in range(N_NODES)]
    for t in range(N_STEPS):
        x = Z_list[order[t]]
        # best node: smallest squared Euclidean, lowest index on tie
        best = 0
        best_d2 = None
        for k in range(N_NODES):
            d2 = 0.0
            wk = W[k]
            for j in range(DIM):
                diff = x[j] - wk[j]
                d2 += diff * diff
            if best_d2 is None or d2 < best_d2:
                best_d2 = d2
                best = k
        alpha = 0.5 * (0.01 / 0.5) ** (t / 9999)
        sigma = 3 * (0.5 / 3) ** (t / 9999)
        denom = 2 * sigma * sigma
        br, bc = rows_k[best], cols_k[best]
        for k in range(N_NODES):
            dr = rows_k[k] - br
            dc = cols_k[k] - bc
            d2 = dr * dr + dc * dc
            factor = alpha * math.exp(-d2 / denom)
            wk = W[k]
            for j in range(DIM):
                wk[j] = wk[j] + factor * (x[j] - wk[j])
    return W

def train_fast(Z, start, order):
    W = np.array([Z[start[k]] for k in range(N_NODES)], dtype=np.float64)
    # precompute grid squared distances between all node pairs
    coords = np.array([(k // COLS, k % COLS) for k in range(N_NODES)], dtype=np.float64)
    diff = coords[:, None, :] - coords[None, :, :]  # diff[k, b, axis]
    d2_grid = np.sum(diff * diff, axis=2)  # d2_grid[k, b]
    for t in range(N_STEPS):
        x = Z[order[t]]
        # squared Euclidean distances, argmin returns first (lowest) on tie
        dist2 = np.sum((W - x) ** 2, axis=1)
        best = int(np.argmin(dist2))
        alpha = 0.5 * (0.01 / 0.5) ** (t / 9999)
        sigma = 3 * (0.5 / 3) ** (t / 9999)
        factor = alpha * np.exp(-d2_grid[:, best] / (2 * sigma * sigma))
        W = W + factor[:, None] * (x - W)
    return W

def main():
    data, species = read_iris()
    start = read_indices("start.csv")
    order = read_indices("order.csv")
    assert len(data) == 150 and len(start) == 40 and len(order) == 10000
    Z, mean, std = zscore(data)
    Z_list = [[float(v) for v in row] for row in Z]

    W_simple = train_simple(Z_list, start, order)
    W_fast = train_fast(Z, start, order)

    W_simple_arr = np.array(W_simple, dtype=np.float64)
    max_diff = float(np.max(np.abs(W_simple_arr - W_fast)))
    W = W_fast  # final weights

    # metrics with final weights
    dist2_all = np.sum((Z[:, None, :] - W[None, :, :]) ** 2, axis=2)  # 150 x 40
    order_idx = np.argsort(dist2_all, axis=1, kind="stable")
    best_nodes = order_idx[:, 0]
    second_nodes = order_idx[:, 1]
    qe = float(np.mean(np.sqrt(dist2_all[np.arange(N_FLOWERS), best_nodes])))

    coords = [(k // COLS, k % COLS) for k in range(N_NODES)]
    te_count = 0
    for i in range(N_FLOWERS):
        b, s = int(best_nodes[i]), int(second_nodes[i])
        if abs(coords[b][0] - coords[s][0]) > 1 or abs(coords[b][1] - coords[s][1]) > 1:
            te_count += 1
    te = te_count / N_FLOWERS
    nodes_used = int(len(set(int(v) for v in best_nodes)))

    # purity
    correct = 0
    for k in range(N_NODES):
        assigned = [species[i] for i in range(N_FLOWERS) if int(best_nodes[i]) == k]
        if assigned:
            counts = {}
            for s in assigned:
                counts[s] = counts.get(s, 0) + 1
            correct += max(counts.values())
    purity = correct / N_FLOWERS

    with open("weights.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node", "row", "col", "w1", "w2", "w3", "w4"])
        for k in range(N_NODES):
            w.writerow([k, k // COLS, k % COLS] + [format(float(v), ".15g") for v in W[k]])

    with open("nodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["flower", "node"])
        for i in range(N_FLOWERS):
            w.writerow([i, int(best_nodes[i])])

    with open("results.json", "w") as f:
        json.dump({"qe": qe, "te": te, "nodes_used": nodes_used,
                   "purity": purity, "max_diff": max_diff}, f, indent=2)
    print(f"qe={qe} te={te} nodes_used={nodes_used} purity={purity} max_diff={max_diff}")

if __name__ == "__main__":
    main()
