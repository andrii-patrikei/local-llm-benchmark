import csv, json, math
import numpy as np
from collections import Counter

def load():
    with open('movement.csv', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        feature_names = fields[2:]
        children = []
        tasks = []
        rows = []
        for r in reader:
            children.append(r['child'])
            tasks.append(int(r['task']))
            rows.append([float(r[name]) for name in feature_names])
    X_raw = np.array(rows, dtype=np.float64)
    tasks_arr = np.array(tasks, dtype=int)
    children_arr = np.array(children)
    # Scaling per child over its 8 recordings
    X = np.zeros_like(X_raw)
    for child in np.unique(children_arr):
        idx = np.where(children_arr == child)[0]
        sub = X_raw[idx]
        mean = sub.mean(axis=0)
        std = sub.std(axis=0, ddof=1)
        scaled = np.zeros_like(sub)
        nz = std != 0.0
        scaled[:, nz] = (sub[:, nz] - mean[nz]) / std[nz]
        X[idx] = scaled
    return children_arr, tasks_arr, X

def train_map(X_train):
    n = X_train.shape[0]
    nodes = np.empty((25, X_train.shape[1]), dtype=np.float64)
    for i in range(25):
        nodes[i] = X_train[(i * n) // 25]
    coords = np.array([(i // 5, i % 5) for i in range(25)], dtype=np.float64)
    for t in range(50):
        s = 2.5 - 2.0 * t / 49.0
        # distances recordings x nodes
        # X (n, d), nodes (25, d)
        diff = X_train[:, None, :] - nodes[None, :, :]
        dists = np.sqrt(np.sum(diff * diff, axis=2))  # n x 25
        winners = np.argmin(dists, axis=1)  # ties -> smaller node
        # grid distance node i to winner of recording j
        # coords[winners] shape n x 2
        w_coords = coords[winners]  # n x 2
        # d2 shape 25 x n
        dc = coords[:, None, :] - w_coords[None, :, :]
        d2 = np.sum(dc * dc, axis=2)
        weights = np.exp(-d2 / (2.0 * s * s))  # 25 x n
        denom = weights.sum(axis=1, keepdims=True)
        nodes = (weights @ X_train) / denom
    return nodes

def winner_info(X, nodes):
    diff = X[:, None, :] - nodes[None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=2))  # n x 25
    # stable argsort by distance preserves node order for ties
    order = np.argsort(dists, axis=1, kind='stable')
    best = order[:, 0]
    second = order[:, 1]
    return dists, best, second

def majority_task(tasks):
    # tasks array, return smallest task with max count, or None if empty
    if len(tasks) == 0:
        return None
    counts = Counter(list(tasks))
    maxc = max(counts.values())
    return min(k for k, v in counts.items() if v == maxc)

def main():
    children, tasks, X = load()
    assert X.shape == (432, 27), X.shape
    nodes1 = train_map(X)
    dists, best, second = winner_info(X, nodes1)
    qe = float(np.mean(dists[np.arange(len(X)), best]))
    # neighbour check: Chebyshev <=1
    def coords_of(idx): return (idx // 5, idx % 5)
    non_neigh = 0
    for b, sec in zip(best, second):
        br, bc = coords_of(int(b)); sr, sc = coords_of(int(sec))
        if max(abs(br - sr), abs(bc - sc)) > 1:
            non_neigh += 1
    te = non_neigh / len(X)
    counts = Counter(best.tolist())
    empty_nodes = int(sum(1 for i in range(25) if counts.get(i, 0) == 0))

    sorted_children = sorted(np.unique(children).tolist())
    child_to_fold = {name: i % 9 for i, name in enumerate(sorted_children)}
    folds = np.array([child_to_fold[c] for c in children])

    right_by_node = 0
    right_by_group = 0

    for fold in range(9):
        train_idx = np.where(folds != fold)[0]  # original file order
        test_idx = np.where(folds == fold)[0]
        X_train = X[train_idx]; tasks_train = tasks[train_idx]
        nodes = train_map(X_train)
        _, train_best, _ = winner_info(X_train, nodes)
        _, test_best, _ = winner_info(X[test_idx], nodes)

        node_task = {}
        for i in range(25):
            node_task[i] = majority_task(tasks_train[train_best == i])
        for j, test_i in enumerate(test_idx):
            pred = node_task[int(test_best[j])]
            if pred is not None and pred == tasks[test_i]:
                right_by_node += 1

        # Hierarchical grouping to 7 groups
        # pairwise Euclidean between node values
        diff = nodes[:, None, :] - nodes[None, :, :]
        pair_dist = np.sqrt(np.sum(diff * diff, axis=2))  # 25x25
        groups = [[i] for i in range(25)]
        while len(groups) > 7:
            best_key = None
            best_pair = None
            for a in range(len(groups)):
                for b in range(a + 1, len(groups)):
                    # average over all cross pairs
                    vals = []
                    for u in groups[a]:
                        for v in groups[b]:
                            vals.append(pair_dist[u, v])
                    avg = sum(vals) / len(vals)
                    mins = sorted([min(groups[a]), min(groups[b])])
                    key = (avg, mins[0], mins[1])
                    if best_key is None or key < best_key:
                        best_key = key
                        best_pair = (a, b)
            a, b = best_pair
            merged = sorted(groups[a] + groups[b])
            groups = [g for idx, g in enumerate(groups) if idx not in (a, b)] + [merged]

        # map node -> group index
        node_to_group = {}
        group_tasks = []
        for gi, g in enumerate(groups):
            for node in g:
                node_to_group[node] = gi
            member_set = set(g)
            won_tasks = [tasks_train[k] for k in range(len(train_idx)) if int(train_best[k]) in member_set]
            group_tasks.append(majority_task(won_tasks))
        for j, test_i in enumerate(test_idx):
            gi = node_to_group[int(test_best[j])]
            pred = group_tasks[gi]
            if pred is not None and pred == tasks[test_i]:
                right_by_group += 1

    results = {
        "quantization_error": qe,
        "topographic_error": te,
        "empty_nodes": empty_nodes,
        "right_by_node": int(right_by_node),
        "right_by_group": int(right_by_group),
    }
    with open('results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(results)

if __name__ == '__main__':
    main()
