import csv, json, math
import numpy as np

# Load iris
with open('iris.csv', newline='') as f:
    reader = csv.reader(f)
    header = next(reader)
    data = []
    species = []
    for row in reader:
        if not row:
            continue
        data.append([float(row[0]), float(row[1]), float(row[2]), float(row[3])])
        species.append(row[4].strip().strip('"'))
X_raw = data  # list of lists
n = len(X_raw)  # 150

# Z-score population std (divide by n)
means = []
stds = []
for j in range(4):
    m = sum(X_raw[i][j] for i in range(n)) / n
    var = sum((X_raw[i][j] - m) ** 2 for i in range(n)) / n
    means.append(m)
    stds.append(math.sqrt(var))

X = [[(X_raw[i][j] - means[j]) / stds[j] for j in range(4)] for i in range(n)]

# Load start and order
def load_numbers(fname):
    with open(fname, newline='') as f:
        reader = csv.reader(f)
        next(reader)
        return [int(r[0]) for r in reader if r]
start = load_numbers('start.csv')
order = load_numbers('order.csv')

ROWS = 8
COLS = 5
NODES = 40
STEPS = 10000

# rows/cols for node k
node_row = [k // COLS for k in range(NODES)]
node_col = [k % COLS for k in range(NODES)]

# --- Simple version (plain loops) ---
def train_simple():
    W = [[X[start[k]][j] for j in range(4)] for k in range(NODES)]
    for t in range(STEPS):
        x = X[order[t]]
        # best node: smallest squared Euclidean, tie lowest
        best = 0
        best_d = None
        for k in range(NODES):
            d = 0.0
            for j in range(4):
                diff = x[j] - W[k][j]
                d += diff * diff
            if best_d is None or d < best_d:
                best_d = d
                best = k
        frac = t / 9999
        alpha = 0.5 * (0.01 / 0.5) ** frac
        sigma = 3 * (0.5 / 3) ** frac
        denom = 2 * sigma * sigma
        br = node_row[best]
        bc = node_col[best]
        for k in range(NODES):
            dr = node_row[k] - br
            dc = node_col[k] - bc
            d2 = dr * dr + dc * dc
            factor = alpha * math.exp(-d2 / denom)
            if factor == 0.0:
                continue
            for j in range(4):
                W[k][j] = W[k][j] + factor * (x[j] - W[k][j])
    return W

# --- Fast version (NumPy) ---
def train_fast():
    Xn = np.array(X, dtype=np.float64)
    W = np.array([Xn[start[k]] for k in range(NODES)], dtype=np.float64)  # copy
    # precompute row/col arrays
    rows = np.array(node_row, dtype=np.float64)
    cols = np.array(node_col, dtype=np.float64)
    for t in range(STEPS):
        x = Xn[order[t]]
        # squared distances: (W - x)^2 sum
        diff = W - x  # broadcasting
        dists = np.sum(diff * diff, axis=1)
        best = int(np.argmin(dists))  # argmin returns first (lowest) on tie
        frac = t / 9999.0
        alpha = 0.5 * (0.01 / 0.5) ** frac
        sigma = 3.0 * (0.5 / 3.0) ** frac
        d2 = (rows - rows[best]) ** 2 + (cols - cols[best]) ** 2
        factors = alpha * np.exp(-d2 / (2.0 * sigma * sigma))
        # W += factors[:,None] * (x - W)
        W = W + factors[:, None] * (x - W)
    return W

W_simple = train_simple()
W_fast = train_fast()

max_diff = 0.0
for k in range(NODES):
    for j in range(4):
        d = abs(W_simple[k][j] - W_fast[k][j])
        if d > max_diff:
            max_diff = d

# Use fast weights as final (they agree to ~1e-12)
W_final = W_fast

# Compute metrics using final weights (NumPy for clarity, equivalent to loops)
# BMU and second best per flower
bmu = []
second = []
dists_all = []
for i in range(n):
    x = X[i]
    dists = []
    for k in range(NODES):
        d = 0.0
        for j in range(4):
            diff = x[j] - W_final[k][j]
            d += diff * diff
        dists.append(d)
    dists_all.append(dists)
    # sorted by (dist, node)
    order_sorted = sorted(range(NODES), key=lambda k: (dists[k], k))
    bmu.append(order_sorted[0])
    second.append(order_sorted[1])

qe = sum(math.sqrt(dists_all[i][bmu[i]]) for i in range(n)) / n

def are_neighbours(a, b):
    return abs(node_row[a] - node_row[b]) <= 1 and abs(node_col[a] - node_col[b]) <= 1

te = sum(1 for i in range(n) if not are_neighbours(bmu[i], second[i])) / n
nodes_used = len(set(bmu))

# purity
from collections import Counter, defaultdict
by_node = defaultdict(list)
for i in range(n):
    by_node[bmu[i]].append(species[i])
correct = 0
for k, lst in by_node.items():
    cnt = Counter(lst)
    correct += max(cnt.values())
purity = correct / n

# Write weights.csv
with open('weights.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['node', 'row', 'col', 'w1', 'w2', 'w3', 'w4'])
    for k in range(NODES):
        w.writerow([k, node_row[k], node_col[k]] + [format(float(W_final[k][j]), '.15g') for j in range(4)])

with open('nodes.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['flower', 'node'])
    for i in range(n):
        w.writerow([i, bmu[i]])

with open('results.json', 'w') as f:
    json.dump({"qe": float(qe), "te": float(te), "nodes_used": int(nodes_used), "purity": float(purity), "max_diff": float(max_diff)}, f, indent=2)

print(f"qe={qe} te={te} nodes_used={nodes_used} purity={purity} max_diff={max_diff}")
