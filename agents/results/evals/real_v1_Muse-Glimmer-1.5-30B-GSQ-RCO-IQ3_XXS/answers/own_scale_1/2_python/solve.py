import csv, json
import numpy as np
from collections import Counter

with open('movement.csv', newline='', encoding='utf-8') as f:
    reader = csv.reader(f)
    header = next(reader)
    rows = list(reader)

print('header cols', len(header))
print('rows', len(rows))
assert len(header) == 29, header
assert len(rows) == 432

children_sorted = sorted(set(r[0] for r in rows))
print('children', len(children_sorted), children_sorted[:10])
assert len(children_sorted) == 54

# data arrays in file order
child_names = [r[0] for r in rows]
tasks = np.array([int(r[1]) for r in rows], dtype=int)
X = np.array([[float(v) for v in r[2:]] for r in rows], dtype=float)
print('X shape', X.shape)
assert X.shape == (432, 27)

child_index = {c:i for i,c in enumerate(children_sorted)}
child_idx = np.array([child_index[c] for c in child_names])

# Verify each child 8 recordings
counts = Counter(child_names)
assert all(v==8 for v in counts.values())

pred_common = np.full(432, -1, dtype=int)
pred_own = np.full(432, -1, dtype=int)

def predict(train_scaled, train_tasks, test_scaled):
    tasks_sorted = sorted(set(train_tasks.tolist()))
    centroids = {}
    for t in tasks_sorted:
        centroids[t] = train_scaled[train_tasks == t].mean(axis=0)
    preds = []
    for x in test_scaled:
        best_t = None
        best_d = None
        for t in tasks_sorted:  # ascending, so tie keeps smaller
            d = np.linalg.norm(x - centroids[t])
            if best_d is None or d < best_d:  # strict < keeps earlier on tie
                best_d = d
                best_t = t
        preds.append(best_t)
    return np.array(preds, dtype=int)

for fold in range(9):
    test_mask = (child_idx % 9 == fold)
    train_mask = ~test_mask
    print('fold', fold, 'train', train_mask.sum(), 'test', test_mask.sum())

    # Common scale
    train_X = X[train_mask]
    mean = train_X.mean(axis=0)
    std = train_X.std(axis=0, ddof=1)  # n-1
    # If std 0? Not specified for common; presumably none. Guard? Check.
    print(' common std zeros', int((std==0).sum()))
    X_common = np.empty_like(X)
    # Use training mean/std for all (test and train scaled same way)
    # Avoid division by zero: if std 0, set 0 (not expected)
    denom = np.where(std==0, 1.0, std)
    X_common = (X - mean) / denom
    X_common[:, std==0] = 0.0
    pred_common[test_mask] = predict(X_common[train_mask], tasks[train_mask], X_common[test_mask])

    # Own scale: per child mean/std over its 8 recordings (all recordings of that child)
    X_own = np.empty_like(X)
    for c in children_sorted:
        mask = (child_idx == child_index[c])
        vals = X[mask]
        m = vals.mean(axis=0)
        s = vals.std(axis=0, ddof=1)
        scaled = np.zeros_like(vals)
        nz = s != 0
        scaled[:, nz] = (vals[:, nz] - m[nz]) / s[nz]
        # zero-std features remain 0
        X_own[mask] = scaled
    pred_own[test_mask] = predict(X_own[train_mask], tasks[train_mask], X_own[test_mask])

right_common = int((pred_common == tasks).sum())
right_own = int((pred_own == tasks).sum())
print('right_common', right_common)
print('right_own', right_own)

children_better = 0
children_worse = 0
for c in children_sorted:
    mask = (child_idx == child_index[c])
    rc = int((pred_common[mask] == tasks[mask]).sum())
    ro = int((pred_own[mask] == tasks[mask]).sum())
    if ro > rc: children_better += 1
    elif ro < rc: children_worse += 1
print('better', children_better, 'worse', children_worse)

# mixed_up common scale: unordered pairs distinct, both directions
pair_counts = Counter()
for true_t, pred_t in zip(tasks, pred_common):
    if true_t != pred_t:
        a, b = sorted((int(true_t), int(pred_t)))
        pair_counts[(a,b)] += 1
print('pairs', pair_counts)
# max by count, then smaller first, then smaller second
best = sorted(pair_counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[0]
mixed_up = [best[0][0], best[0][1], best[1]]
print('mixed_up', mixed_up)

results = {
    "right_common": right_common,
    "right_own": right_own,
    "children_better": children_better,
    "children_worse": children_worse,
    "mixed_up": mixed_up,
}
with open('results.json','w') as out:
    json.dump(results, out, indent=2)
print(results)
