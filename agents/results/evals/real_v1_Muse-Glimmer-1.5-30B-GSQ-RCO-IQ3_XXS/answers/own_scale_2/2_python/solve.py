import csv, json
import numpy as np
from collections import Counter

with open('movement.csv', newline='', encoding='utf-8') as f:
    reader = csv.reader(f)
    header = next(reader)
    rows = list(reader)

assert len(header) == 29, header  # child, task, 27 features
assert len(rows) == 432

children_sorted = sorted(set(r[0] for r in rows))
child_index = {c: i for i, c in enumerate(children_sorted)}
assert len(children_sorted) == 54

# Build arrays in row order; keep child idx, task
child_idx = np.array([child_index[r[0]] for r in rows], dtype=int)
tasks = np.array([int(r[1]) for r in rows], dtype=int)
X = np.array([[float(v) for v in r[2:]] for r in rows], dtype=float)
assert X.shape == (432, 27)

# Own scaling: per child over its 8 recordings
X_own = np.zeros_like(X)
for c in children_sorted:
    idx = np.where(child_idx == child_index[c])[0]
    assert len(idx) == 8, (c, len(idx))
    sub = X[idx]
    mean = sub.mean(axis=0)
    std = sub.std(axis=0, ddof=1)
    scaled = np.zeros_like(sub)
    nonzero = std != 0
    scaled[:, nonzero] = (sub[:, nonzero] - mean[nonzero]) / std[nonzero]
    # zero-std columns remain 0
    X_own[idx] = scaled

def predict_centroids(X_train, y_train, X_test):
    # centroids per task 1..7, in increasing task order
    centroids = []
    for t in range(1, 8):
        centroids.append(X_train[y_train == t].mean(axis=0))
    centroids = np.array(centroids)  # 7 x 27
    # distances: test x centroids
    # Euclidean, tie -> smaller task: np.argmin picks first
    diff = X_test[:, None, :] - centroids[None, :, :]
    dists = np.sqrt((diff ** 2).sum(axis=2))
    pred = np.argmin(dists, axis=1) + 1  # 1..7
    return pred

right_common = 0
right_own = 0
per_child_common = {c: 0 for c in children_sorted}
per_child_own = {c: 0 for c in children_sorted}
confusion_common = Counter()

for fold in range(9):
    test_children_idx = {i for i in range(54) if i % 9 == fold}
    test_mask = np.array([ci in test_children_idx for ci in child_idx])
    train_mask = ~test_mask
    assert test_mask.sum() == 48 and train_mask.sum() == 384

    # Common scaling from training
    train_mean = X[train_mask].mean(axis=0)
    train_std = X[train_mask].std(axis=0, ddof=1)
    # If any std 0, handle like own (avoid div0); check in run output
    X_common_train = (X[train_mask] - train_mean) / train_std
    X_common_test = (X[test_mask] - train_mean) / train_std

    pred_common = predict_centroids(X_common_train, tasks[train_mask], X_common_test)
    true_test = tasks[test_mask]
    right_common += int(np.sum(pred_common == true_test))

    # Own scaling (precomputed per child)
    pred_own = predict_centroids(X_own[train_mask], tasks[train_mask], X_own[test_mask])
    right_own += int(np.sum(pred_own == true_test))

    # per child counts
    test_child_idx = child_idx[test_mask]
    for j, ci in enumerate(test_child_idx):
        c = children_sorted[ci]
        if pred_common[j] == true_test[j]:
            per_child_common[c] += 1
        if pred_own[j] == true_test[j]:
            per_child_own[c] += 1
        if pred_common[j] != true_test[j]:
            a, b = sorted((int(true_test[j]), int(pred_common[j])))
            confusion_common[(a, b)] += 1

children_better = sum(1 for c in children_sorted if per_child_own[c] > per_child_common[c])
children_worse = sum(1 for c in children_sorted if per_child_own[c] < per_child_common[c])

# mixed_up: most frequent, tie smaller first then smaller second
# Sort by (-count, a, b)
best = sorted(confusion_common.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[0]
mixed_up = [best[0][0], best[0][1], best[1]]

print("common std zero cols:", int(np.sum(train_std == 0)) if True else "")
# Actually print per-fold? Just summary
print("right_common", right_common)
print("right_own", right_own)
print("children_better", children_better)
print("children_worse", children_worse)
print("mixed_up", mixed_up)
print("confusions", dict(sorted(confusion_common.items())))

result = {
    "right_common": right_common,
    "right_own": right_own,
    "children_better": children_better,
    "children_worse": children_worse,
    "mixed_up": mixed_up,
}
with open('results.json', 'w', encoding='utf-8') as f:
    json.dump(result, f, indent=2)
