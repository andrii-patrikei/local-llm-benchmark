import csv, json
import numpy as np

with open('movement.csv', newline='', encoding='utf-8') as f:
    reader = csv.reader(f)
    header = next(reader)
    rows = list(reader)
assert len(header) == 29, header
assert len(rows) == 432

child_names = [r[0] for r in rows]
tasks = np.array([int(r[1]) for r in rows], dtype=int)
X = np.array([[float(v) for v in r[2:]] for r in rows], dtype=float)
assert X.shape == (432, 27)

# Scaling per child (all 8 recordings of that child)
Xs = np.zeros_like(X)
by_child = {}
for i, c in enumerate(child_names):
    by_child.setdefault(c, []).append(i)
for c, idx in by_child.items():
    idx_arr = np.array(idx)
    mean = X[idx_arr].mean(axis=0)
    std = X[idx_arr].std(axis=0, ddof=1)  # n-1
    for k, j in enumerate(idx_arr):
        if np.all(std == 0):
            pass
        # per feature
        vals = np.zeros(27)
        nz = std != 0
        vals[nz] = (X[j, nz] - mean[nz]) / std[nz]
        Xs[j] = vals

# row indices per child
child_rows = {c: np.array(v) for c, v in by_child.items()}
sorted_children_all = sorted(by_child.keys())
assert len(sorted_children_all) == 54
assert all(len(v) == 8 for v in by_child.values())

def predict_with_centroids(train_idx, test_idx, feats):
    # centroids per task 1..7
    centroids = []
    for t in range(1, 8):
        mask = tasks[train_idx] == t
        centroids.append(Xs[train_idx[mask]][:, feats].mean(axis=0))
    centroids = np.array(centroids)  # 7 x d
    diff = Xs[test_idx][:, feats][:, None, :] - centroids[None, :, :]
    dists = np.sum(diff * diff, axis=2)  # test x task
    pred = np.argmin(dists, axis=1) + 1  # smallest task on tie
    return pred

def evaluate_group(group_sorted, feats):
    """group_sorted: list of child names sorted. Parts by position mod 8.
    Sum correct over all parts."""
    if not feats:
        return 0
    # partition child lists
    parts = [[] for _ in range(8)]
    for j, c in enumerate(group_sorted):
        parts[j % 8].append(c)
    total = 0
    for p in range(8):
        test_children = parts[p]
        train_children = [c for q in range(8) if q != p for c in parts[q]]
        test_idx = np.concatenate([child_rows[c] for c in test_children])
        train_idx = np.concatenate([child_rows[c] for c in train_children])
        pred = predict_with_centroids(train_idx, test_idx, feats)
        total += int(np.sum(pred == tasks[test_idx]))
    return total

def greedy_select(group_sorted):
    chosen = []
    for _ in range(5):
        best_feat = None
        best_score = -1
        for f in range(27):
            if f in chosen:
                continue
            score = evaluate_group(group_sorted, chosen + [f])
            if score > best_score:  # strict: smaller feature wins ties
                best_score = score
                best_feat = f
        chosen.append(best_feat)
    return chosen

def evaluate_fold(train_children, test_children, feats):
    train_idx = np.concatenate([child_rows[c] for c in train_children])
    test_idx = np.concatenate([child_rows[c] for c in test_children])
    pred = predict_with_centroids(train_idx, test_idx, feats)
    return int(np.sum(pred == tasks[test_idx]))

# Honest
folds = [[] for _ in range(9)]
for i, c in enumerate(sorted_children_all):
    folds[i % 9].append(c)

right_honest = 0
fold_features = []
for i in range(9):
    test_children = folds[i]
    train_children = [c for j in range(9) if j != i for c in folds[j]]
    train_sorted = sorted(train_children)
    feats = greedy_select(train_sorted)
    fold_features.append(feats)
    right_honest += evaluate_fold(train_children, test_children, feats)
    print(f"fold {i} feats={feats}")

features_fold_0 = fold_features[0]
always_chosen = len(set(fold_features[0]).intersection(*[set(f) for f in fold_features[1:]]))

# Convenient
features_all = greedy_select(sorted_children_all)
print("features_all", features_all)
right_convenient = 0
for i in range(9):
    test_children = folds[i]
    train_children = [c for j in range(9) if j != i for c in folds[j]]
    right_convenient += evaluate_fold(train_children, test_children, features_all)

print("right_honest", right_honest)
print("right_convenient", right_convenient)
print("always_chosen", always_chosen)

results = {
    "right_honest": right_honest,
    "right_convenient": right_convenient,
    "features_all": features_all,
    "features_fold_0": features_fold_0,
    "always_chosen": always_chosen,
}
with open('results.json', 'w') as out:
    json.dump(results, out, indent=2)
