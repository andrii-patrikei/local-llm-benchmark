import csv
import json
import math

import numpy as np

ROWS = 8
COLS = 5
N_NODES = ROWS * COLS
N_STEPS = 10000


def read_iris():
    with open("iris.csv", newline="") as f:
        reader = csv.DictReader(f)
        data = []
        species = []
        for row in reader:
            data.append([float(row["Sepal.Length"]), float(row["Sepal.Width"]),
                         float(row["Petal.Length"]), float(row["Petal.Width"])])
            species.append(row["Species"])
    return data, species


def read_indices(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        return [int(row["flower"]) for row in reader]


def zscore(data):
    # population std (divide by n)
    n = len(data)
    means = []
    stds = []
    for j in range(4):
        mean = sum(row[j] for row in data) / n
        var = sum((row[j] - mean) ** 2 for row in data) / n
        means.append(mean)
        stds.append(math.sqrt(var))
    return [[(row[j] - means[j]) / stds[j] for j in range(4)] for row in data]


def train_simple(z, start, order):
    # plain loops, double precision (Python floats)
    w = [[z[start[k]][j] for j in range(4)] for k in range(N_NODES)]
    rows = [k // COLS for k in range(N_NODES)]
    cols = [k % COLS for k in range(N_NODES)]
    for t in range(N_STEPS):
        x = z[order[t]]
        # best node: smallest squared distance, tie -> lower number
        best = 0
        best_d2 = None
        for k in range(N_NODES):
            d2 = 0.0
            for j in range(4):
                diff = x[j] - w[k][j]
                d2 += diff * diff
            if best_d2 is None or d2 < best_d2:
                best_d2 = d2
                best = k
        alpha = 0.5 * (0.01 / 0.5) ** (t / 9999)
        sigma = 3 * (0.5 / 3) ** (t / 9999)
        denom = 2 * sigma * sigma
        for k in range(N_NODES):
            dr = rows[k] - rows[best]
            dc = cols[k] - cols[best]
            d2_grid = dr * dr + dc * dc
            factor = alpha * math.exp(-d2_grid / denom)
            for j in range(4):
                w[k][j] = w[k][j] + factor * (x[j] - w[k][j])
    return w


def train_fast(z, start, order):
    # numpy version
    Z = np.array(z, dtype=np.float64)
    w = np.array([Z[start[k]] for k in range(N_NODES)], dtype=np.float64)
    rows = np.array([k // COLS for k in range(N_NODES)], dtype=np.int64)
    cols = np.array([k % COLS for k in range(N_NODES)], dtype=np.int64)
    # grid squared distances between all pairs of nodes
    d2_grid = (rows[:, None] - rows[None, :]) ** 2 + (cols[:, None] - cols[None, :]) ** 2
    d2_grid = d2_grid.astype(np.float64)
    for t in range(N_STEPS):
        x = Z[order[t]]
        # squared distances to all nodes
        diffs = w - x  # (40, 4)
        dist2 = np.sum(diffs * diffs, axis=1)
        best = int(np.argmin(dist2))  # first occurrence -> lower number on tie
        alpha = 0.5 * (0.01 / 0.5) ** (t / 9999)
        sigma = 3 * (0.5 / 3) ** (t / 9999)
        factors = alpha * np.exp(-d2_grid[best] / (2 * sigma * sigma))
        w = w + factors[:, None] * (x - w)
    return w


def main():
    data, species = read_iris()
    start = read_indices("start.csv")
    order = read_indices("order.csv")
    assert len(data) == 150
    assert len(start) == 40
    assert len(order) == 10000

    z = zscore(data)

    w_simple = train_simple(z, start, order)
    w_fast = train_fast(z, start, order)

    max_diff = 0.0
    for k in range(N_NODES):
        for j in range(4):
            d = abs(w_simple[k][j] - w_fast[k][j])
            if d > max_diff:
                max_diff = d

    # Use fast final weights for metrics / outputs
    W = w_fast  # numpy array (40, 4)
    Z = np.array(z, dtype=np.float64)

    # distances from each flower to each node
    # (150, 40)
    diffs = Z[:, None, :] - W[None, :, :]
    dist2 = np.sum(diffs * diffs, axis=2)
    dist = np.sqrt(dist2)

    # best and second best by (distance, node index)
    best_nodes = []
    second_nodes = []
    for i in range(len(Z)):
        order_idx = sorted(range(N_NODES), key=lambda k: (dist[i, k], k))
        best_nodes.append(order_idx[0])
        second_nodes.append(order_idx[1])

    qe = float(np.mean([dist[i, best_nodes[i]] for i in range(len(Z))]))

    def are_neighbours(a, b):
        return abs((a // COLS) - (b // COLS)) <= 1 and abs((a % COLS) - (b % COLS)) <= 1

    te = sum(1 for b, s in zip(best_nodes, second_nodes) if not are_neighbours(b, s)) / len(Z)
    nodes_used = len(set(best_nodes))

    # purity
    counts_per_node = {}
    for i, node in enumerate(best_nodes):
        counts_per_node.setdefault(node, {}).setdefault(species[i], 0)
        counts_per_node[node][species[i]] += 1
    correct = sum(max(c.values()) for c in counts_per_node.values())
    purity = correct / len(Z)

    # weights.csv
    with open("weights.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["node", "row", "col", "w1", "w2", "w3", "w4"])
        for k in range(N_NODES):
            writer.writerow([k, k // COLS, k % COLS] + [format(float(W[k, j]), ".15g") for j in range(4)])

    # nodes.csv
    with open("nodes.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["flower", "node"])
        for i, node in enumerate(best_nodes):
            writer.writerow([i, node])

    results = {
        "qe": qe,
        "te": float(te),
        "nodes_used": int(nodes_used),
        "purity": float(purity),
        "max_diff": float(max_diff),
    }
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(results)


if __name__ == "__main__":
    main()
