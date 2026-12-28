import csv, json, numpy as np
from collections import Counter

with open('movement.csv', newline='', encoding='utf-8') as f:
    reader = csv.reader(f)
    header = next(reader)
    rows = list(reader)
# rows: child, task, 27 features
assert len(rows)==432, len(rows)
children = [r[0] for r in rows]
tasks = np.array([int(r[1]) for r in rows], dtype=int)
X_raw = np.array([[float(v) for v in r[2:]] for r in rows], dtype=np.float64)
assert X_raw.shape==(432,27), X_raw.shape

# Scaling per child using its 8 recordings (file order grouping by name)
X = np.zeros_like(X_raw)
# group indices by child name
from collections import defaultdict
by_child = defaultdict(list)
for idx, c in enumerate(children):
    by_child[c].append(idx)
for c, idxs in by_child.items():
    sub = X_raw[idxs]  # 8 x 27
    mean = sub.mean(axis=0)
    # std ddof=1
    std = sub.std(axis=0, ddof=1)
    scaled = np.zeros_like(sub)
    nonzero = std != 0.0
    scaled[:, nonzero] = (sub[:, nonzero] - mean[nonzero]) / std[nonzero]
    # zero std -> 0 already
    X[idxs] = scaled

def winners(Xdata, prototypes):
    # prototypes 25 x d, return winners, distances sorted?
    # Compute distances n x 25
    # Use broadcasting
    # diff
    # n up to 432, fine
    dists = np.sqrt(((Xdata[:, None, :] - prototypes[None, :, :])**2).sum(axis=2))
    # winner: smallest dist, tie smaller node: argmin does that (first)
    win = np.argmin(dists, axis=1)
    return win, dists

def train_som(Xtrain):
    n = Xtrain.shape[0]
    prototypes = np.zeros((25, Xtrain.shape[1]), dtype=np.float64)
    for i in range(25):
        prototypes[i] = Xtrain[(i*n)//25]  # floor
    # grid coords
    grid_r = np.array([i//5 for i in range(25)])
    grid_c = np.array([i%5 for i in range(25)])
    # grid distance matrix 25x25
    d_grid = np.sqrt((grid_r[:,None]-grid_r[None,:])**2 + (grid_c[:,None]-grid_c[None,:])**2)
    for t in range(50):
        s = 2.5 - 2.0*t/49.0
        win, dists = winners(Xtrain, prototypes)
        # weights: for each node i, weight over recordings: exp(-d_grid[i, win_j]^2/(2 s^2))
        # Compute W matrix 25 x n
        # d2 = d_grid[:, win]  shape 25 x n
        d2 = d_grid[:, win]  # 25 x n
        W = np.exp(-(d2**2)/(2.0*s**2))
        # new prototypes = weighted mean
        # numerator: W @ Xtrain (25 x d)
        denom = W.sum(axis=1)  # 25
        prototypes = (W @ Xtrain) / denom[:, None]
    return prototypes

def node_task_from_counts(counts):
    # counts dict task->count, return smallest task among max
    if not counts:
        return None
    maxc = max(counts.values())
    return min(k for k,v in counts.items() if v==maxc)

# Part 1
proto1 = train_som(X)
win1, dists1 = winners(X, proto1)
qe = float(np.mean(np.min(dists1, axis=1)))
# topographic: order by dist asc then node asc
# For each recording, sorted indices
topo_bad = 0
for j in range(len(X)):
    order = sorted(range(25), key=lambda i: (dists1[j,i], i))
    b, s2 = order[0], order[1]
    if max(abs(b//5 - s2//5), abs(b%5 - s2%5)) != 1:
        topo_bad += 1
te = topo_bad / len(X)
empty_nodes = int(np.sum(np.bincount(win1, minlength=25)==0))
print("part1 qe", qe, "te", te, "empty", empty_nodes)

# Part 2
sorted_children = sorted(set(children))
child_to_idx = {c:i for i,c in enumerate(sorted_children)}
print("num children", len(sorted_children), sorted_children[:10])
right_by_node = 0
right_by_group = 0

for fold in range(9):
    test_children = {c for c in sorted_children if child_to_idx[c] % 9 == fold}
    train_idx = [j for j,c in enumerate(children) if c not in test_children]
    test_idx = [j for j,c in enumerate(children) if c in test_children]
    Xtrain = X[train_idx]; ytrain = tasks[train_idx]
    Xtest = X[test_idx]; ytest = tasks[test_idx]
    proto = train_som(Xtrain)
    win_train, _ = winners(Xtrain, proto)
    win_test, _ = winners(Xtest, proto)

    # by node
    node_task = []
    for node in range(25):
        cnt = Counter(ytrain[win_train==node].tolist())
        node_task.append(node_task_from_counts(cnt))
    for k, w in enumerate(win_test):
        if node_task[w] is not None and node_task[w]==ytest[k]:
            right_by_node += 1

    # by group hierarchical average linkage to 7 groups
    # groups as lists of node ids
    groups = [[i] for i in range(25)]
    # Precompute pairwise prototype distances 25x25
    pdists = np.sqrt(((proto[:,None,:]-proto[None,:,:])**2).sum(axis=2))
    def group_dist(g1, g2):
        vals = [pdists[a,b] for a in g1 for b in g2]
        return float(np.mean(vals))
    while len(groups) > 7:
        best = None  # (dist, key tuple, i, j)
        # iterate pairs i<j, key = (min(g_i), min(g_j)) sorted? Since groups may not be sorted by min? Keep groups sorted by min? Let's sort groups by min each iteration?
        # Determine pair key lexicographically: (smallest smallest-node, second smallest smallest-node)
        # We need iterate all pairs and choose smallest dist, tie smallest key.
        for i in range(len(groups)):
            for j in range(i+1, len(groups)):
                d = group_dist(groups[i], groups[j])
                key = tuple(sorted((min(groups[i]), min(groups[j]))))
                if best is None or d < best[0] - 1e-12 or (abs(d-best[0])<=1e-12 and key < best[1]):
                    # Need exact tie? Floating distances unlikely exact except duplicates? Use strict < and tie handling with equality.
                    # Simplify: if d < best_dist or (d==best_dist and key<best_key)
                    # above tolerance may be problematic. Re-evaluate logic below
                    best = (d, key, i, j)
        # Actually above tolerance logic flawed for near but not equal. Recompute best with exact comparison:
        best2 = None
        for i in range(len(groups)):
            for j in range(i+1, len(groups)):
                d = group_dist(groups[i], groups[j])
                key = tuple(sorted((min(groups[i]), min(groups[j]))))
                if best2 is None or d < best2[0] or (d == best2[0] and key < best2[1]):
                    best2 = (d, key, i, j)
        _, _, i, j = best2
        # merge j into i
        groups[i] = sorted(groups[i] + groups[j])
        del groups[j]

    # map node -> group index
    node_to_group = {}
    for gi, g in enumerate(groups):
        for node in g:
            node_to_group[node]=gi
    group_task = []
    for g in groups:
        cnt = Counter(ytrain[np.isin(win_train, g)].tolist())
        group_task.append(node_task_from_counts(cnt))
    for k, w in enumerate(win_test):
        gt = group_task[node_to_group[w]]
        if gt is not None and gt==ytest[k]:
            right_by_group += 1
    print(f"fold {fold} groups {groups} node_right_cum {right_by_node} group_right_cum {right_by_group}")

results = {
    "quantization_error": qe,
    "topographic_error": te,
    "empty_nodes": empty_nodes,
    "right_by_node": int(right_by_node),
    "right_by_group": int(right_by_group)
}
with open('results.json','w') as f:
    json.dump(results, f, indent=2)
print(results)
