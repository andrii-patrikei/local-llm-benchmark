import csv, json, itertools
import numpy as np

with open('movement.csv', newline='') as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = list(reader)

feature_names = fieldnames[2:]
assert len(feature_names) == 27
children = sorted(set(r['child'] for r in rows))
assert len(children) == 54

# data[child] = list of (task, vector) in file order
data = {c: [] for c in children}
for r in rows:
    vec = np.array([float(r[name]) for name in feature_names], dtype=float)
    data[r['child']].append((int(r['task']), vec))
for c in children:
    assert len(data[c]) == 8

def scale_rows(vecs):
    """Scale each vector using mean/std (ddof=1) of vecs. std 0 -> 0."""
    arr = np.stack(vecs)  # m x 27
    mean = arr.mean(axis=0)
    std = arr.std(axis=0, ddof=1) if len(arr) > 1 else np.zeros(arr.shape[1])
    out = np.zeros_like(arr)
    nz = std != 0
    out[:, nz] = (arr[:, nz] - mean[nz]) / std[nz]
    return out

def centroids_from_scaled(scaled_with_tasks):
    # scaled_with_tasks: list of (task, vector)
    cents = {}
    for t in range(1, 8):
        vecs = [v for (tt, v) in scaled_with_tasks if tt == t]
        assert vecs, f"missing task {t}"
        cents[t] = np.mean(np.stack(vecs), axis=0)
    return np.stack([cents[t] for t in range(1, 8)])  # 7 x 27, order task 1..7

def predict(scaled_vec, centroids):
    # Euclidean distance; argmin returns smallest task on tie
    dists = np.linalg.norm(centroids - scaled_vec, axis=1)
    return int(np.argmin(dists)) + 1

# Own scale
correct_own = {k: 0 for k in range(2, 9)}
total_own = {k: 0 for k in range(2, 9)}

# Common scale
correct_common = 0
total_common = 0

for idx, child in enumerate(children):
    fold = idx % 9
    train_children = [c for j, c in enumerate(children) if j % 9 != fold]
    assert len(train_children) == 48

    # --- Own centroids ---
    scaled_train = []
    for c in train_children:
        vecs = [v for _, v in data[c]]
        scaled = scale_rows(vecs)
        for (t, _), sv in zip(data[c], scaled):
            scaled_train.append((t, sv))
    cents_own = centroids_from_scaled(scaled_train)

    # --- Own predictions over all subsets ---
    for k in range(2, 9):
        for subset in itertools.combinations(range(8), k):
            vecs = [data[child][i][1] for i in subset]
            scaled = scale_rows(vecs)
            for pos, i in enumerate(subset):
                pred = predict(scaled[pos], cents_own)
                if pred == data[child][i][0]:
                    correct_own[k] += 1
                total_own[k] += 1

    # --- Common centroids ---
    train_vecs = []
    train_tasks = []
    for c in train_children:
        for t, v in data[c]:
            train_vecs.append(v); train_tasks.append(t)
    scaled_all_train = scale_rows(train_vecs)  # pooled mean/std ddof=1
    scaled_train_common = list(zip(train_tasks, scaled_all_train))
    cents_common = centroids_from_scaled(scaled_train_common)

    # Test child's all 8 recordings scaled with same pooled training mean/std
    # Recompute pooled mean/std explicitly (same as scale_rows on train)
    arr_train = np.stack(train_vecs)
    mean = arr_train.mean(axis=0)
    std = arr_train.std(axis=0, ddof=1)
    for t, v in data[child]:
        sv = np.zeros(27)
        nz = std != 0
        sv[nz] = (v[nz] - mean[nz]) / std[nz]
        if predict(sv, cents_common) == t:
            correct_common += 1
        total_common += 1

share_own = [correct_own[k] / total_own[k] for k in range(2, 9)]
share_common = correct_common / total_common

enough = None
for k in range(2, 9):
    if all(share_own[j - 2] > share_common for j in range(k, 9)):
        enough = k
        break
assert enough is not None, "no k satisfies condition"

result = {
    "share_own": share_own,
    "share_common": share_common,
    "enough": enough,
    "right_with_3": correct_own[3],
}
print(result)
print("totals own:", total_own, "correct own:", correct_own)
print("common:", correct_common, total_common)
with open('results.json', 'w') as f:
    json.dump(result, f, indent=2)
