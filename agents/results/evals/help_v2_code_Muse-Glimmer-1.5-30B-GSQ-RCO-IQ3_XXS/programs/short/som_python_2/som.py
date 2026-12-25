import csv, json, math
import numpy as np

ROWS = 8
COLS = 5
N_NODES = ROWS * COLS
N_FLOWERS = 150
N_STEPS = 10000
DIMS = 4

# ---- load iris ----
with open("iris.csv", newline="") as f:
    reader = csv.DictReader(f)
    data = []
    species = []
    for row in reader:
        data.append([float(row["Sepal.Length"]), float(row["Sepal.Width"]),
                     float(row["Petal.Length"]), float(row["Petal.Width"])])
        species.append(row["Species"])

# ---- load start / order ----
def load_numbers(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        return [int(r["flower"]) for r in reader]

start = load_numbers("start.csv")
order = load_numbers("order.csv")
assert len(start) == 40 and len(order) == 10000 and len(data) == 150

# ---- z-score (population std, divide by n) ----
means = []
stds = []
for j in range(DIMS):
    m = sum(data[i][j] for i in range(N_FLOWERS)) / N_FLOWERS
    var = sum((data[i][j] - m) ** 2 for i in range(N_FLOWERS)) / N_FLOWERS
    means.append(m)
    stds.append(math.sqrt(var))

# z-scored data as nested lists (simple version)
z_list = [[(data[i][j] - means[j]) / stds[j] for j in range(DIMS)]
          for i in range(N_FLOWERS)]

# z-scored data as numpy array (fast version)
z_np = np.array(z_list, dtype=np.float64)

rows_of = [k // COLS for k in range(N_NODES)]
cols_of = [k % COLS for k in range(N_NODES)]

# initial weights (lists)
init_list = [[z_list[start[k]][j] for j in range(DIMS)] for k in range(N_NODES)]
init_np = np.array(init_list, dtype=np.float64)

# ================= simple version (plain loops) =================
def train_simple():
    w = [row[:] for row in init_list]
    for t in range(N_STEPS):
        x = z_list[order[t]]
        # best node: smallest squared distance, tie -> lower number
        best = 0
        best_d2 = None
        for k in range(N_NODES):
            d2 = 0.0
            for j in range(DIMS):
                diff = x[j] - w[k][j]
                d2 += diff * diff
            if best_d2 is None or d2 < best_d2:
                best_d2 = d2
                best = k
        frac = t / 9999.0
        alpha = 0.5 * (0.01 / 0.5) ** frac
        sigma = 3.0 * (0.5 / 3.0) ** frac
        denom = 2.0 * sigma * sigma
        br, bc = rows_of[best], cols_of[best]
        for k in range(N_NODES):
            dr = rows_of[k] - br
            dc = cols_of[k] - bc
            d2_grid = dr * dr + dc * dc
            factor = alpha * math.exp(-d2_grid / denom)
            for j in range(DIMS):
                w[k][j] = w[k][j] + factor * (x[j] - w[k][j])
    return w

# ================= fast version (numpy) =================
def train_fast():
    w = init_np.copy()
    rows_np = np.array(rows_of, dtype=np.float64)
    cols_np = np.array(cols_of, dtype=np.float64)
    # grid squared distance matrix between nodes
    d2_grid = (rows_np[:, None] - rows_np[None, :]) ** 2 + (cols_np[:, None] - cols_np[None, :]) ** 2
    for t in range(N_STEPS):
        x = z_np[order[t]]
        diff = x - w
        dist2 = np.einsum('ij,ij->i', diff, diff)
        best = int(np.argmin(dist2))  # first occurrence -> lowest index on tie
        frac = t / 9999.0
        alpha = 0.5 * (0.01 / 0.5) ** frac
        sigma = 3.0 * (0.5 / 3.0) ** frac
        factor = alpha * np.exp(-d2_grid[best] / (2.0 * sigma * sigma))
        w = w + factor[:, None] * (x - w)
    return w

w_simple = train_simple()
w_fast = train_fast()

max_diff = 0.0
for k in range(N_NODES):
    for j in range(DIMS):
        d = abs(w_simple[k][j] - w_fast[k][j])
        if d > max_diff:
            max_diff = d

# Use fast weights for outputs / metrics
weights = w_fast  # numpy array 40 x 4

# ---- best and second-best nodes for all flowers ----
# distances: 150 x 40 squared Euclidean
diff_all = z_np[:, None, :] - weights[None, :, :]  # 150 x 40 x 4
dist2_all = np.einsum('ijk,ijk->ij', diff_all, diff_all)
dist_all = np.sqrt(dist2_all)

best_nodes = []
second_nodes = []
for i in range(N_FLOWERS):
    # order by (distance, node index)
    order_idx = sorted(range(N_NODES), key=lambda k: (dist2_all[i, k], k))
    best_nodes.append(order_idx[0])
    second_nodes.append(order_idx[1])

qe = float(np.mean(dist_all[np.arange(N_FLOWERS), np.array(best_nodes)]))

# te: share whose best and second best are not neighbours (row/col diff <=1)
te_count = 0
for i in range(N_FLOWERS):
    b = best_nodes[i]
    s = second_nodes[i]
    if abs(rows_of[b] - rows_of[s]) > 1 or abs(cols_of[b] - cols_of[s]) > 1:
        te_count += 1
te = te_count / N_FLOWERS

nodes_used = len(set(best_nodes))

# purity: per node, most frequent species; tie -> first in sorted species order
sorted_species = sorted(set(species))
# map species -> index in sorted order
# count per node
purity_count = 0
for k in range(N_NODES):
    flowers_at = [i for i in range(N_FLOWERS) if best_nodes[i] == k]
    if not flowers_at:
        continue
    counts = {sp: 0 for sp in sorted_species}
    for i in flowers_at:
        counts[species[i]] += 1
    # max count, tie-break by sorted order (first)
    dominant = sorted_species[0]
    best_count = -1
    for sp in sorted_species:
        if counts[sp] > best_count:
            best_count = counts[sp]
            dominant = sp
    purity_count += best_count
purity = purity_count / N_FLOWERS

# ---- write outputs ----
with open("weights.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["node", "row", "col", "w1", "w2", "w3", "w4"])
    for k in range(N_NODES):
        writer.writerow([k, rows_of[k], cols_of[k]] +
                       [format(float(weights[k, j]), ".15g") for j in range(DIMS)])

with open("nodes.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["flower", "node"])
    for i in range(N_FLOWERS):
        writer.writerow([i, best_nodes[i]])

with open("results.json", "w") as f:
    json.dump({"qe": qe, "te": te, "nodes_used": nodes_used,
               "purity": purity, "max_diff": max_diff}, f, indent=2)

print(f"qe={qe} te={te} nodes_used={nodes_used} purity={purity} max_diff={max_diff}")
