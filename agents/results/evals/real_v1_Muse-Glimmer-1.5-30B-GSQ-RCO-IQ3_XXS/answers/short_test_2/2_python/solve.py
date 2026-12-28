import csv, json, itertools
import numpy as np

with open('movement.csv', newline='', encoding='utf-8') as f:
    reader = csv.reader(f)
    header = next(reader)
    rows = list(reader)
assert len(header) == 29, header
assert len(rows) == 432

children_sorted = sorted(set(r[0] for r in rows))  # lexicographic plain
# Preserve file order per child for recordings? Combinations are over the 8 recordings as set; order irrelevant.
data = {}  # child -> (tasks array, X array in file order)
for child in children_sorted:
    recs = [r for r in rows if r[0] == child]
    assert len(recs) == 8
    tasks = np.array([int(r[1]) for r in recs], dtype=int)
    X = np.array([[float(v) for v in r[2:]] for r in recs], dtype=float)
    assert X.shape == (8, 27)
    data[child] = (tasks, X)

def scale_group(X):
    # X: n x 27, sample std ddof=1; std 0 -> scaled 0
    mean = X.mean(axis=0)
    if X.shape[0] > 1:
        std = X.std(axis=0, ddof=1)
    else:
        std = np.zeros(X.shape[1])
    out = np.zeros_like(X)
    nz = std != 0
    out[:, nz] = (X[:, nz] - mean[nz]) / std[nz]
    return out

def prototypes_from_scaled(scaled_list, task_list):
    # scaled_list list of arrays, task_list list of arrays
    # mean over all scaled training recordings per task 1..7
    all_scaled = np.vstack(scaled_list)
    all_tasks = np.concatenate(task_list)
    proto = np.zeros((7, 27))
    for t in range(1, 8):
        proto[t-1] = all_scaled[all_tasks == t].mean(axis=0)
    return proto

def classify(X_scaled, proto):
    # distances squared, tie -> smaller task (np.argmin picks first)
    # X_scaled k x27, proto 7x27
    diff = X_scaled[:, None, :] - proto[None, :, :]
    dist2 = np.sum(diff*diff, axis=2)  # k x7
    return np.argmin(dist2, axis=1) + 1  # tasks 1..7

# Own scale prototypes per fold
own_proto = {}
common_proto = {}
common_params = {}
for fold in range(9):
    test_children = [c for i, c in enumerate(children_sorted) if i % 9 == fold]
    train_children = [c for i, c in enumerate(children_sorted) if i % 9 != fold]
    # own
    scaled_train = []
    tasks_train = []
    for c in train_children:
        tasks, X = data[c]
        scaled_train.append(scale_group(X))
        tasks_train.append(tasks)
    own_proto[fold] = prototypes_from_scaled(scaled_train, tasks_train)
    # common
    X_train_all = np.vstack([data[c][1] for c in train_children])
    tasks_train_all = np.concatenate([data[c][0] for c in train_children])
    mean = X_train_all.mean(axis=0)
    std = X_train_all.std(axis=0, ddof=1)
    common_params[fold] = (mean, std)
    def scale_common(X, mean=mean, std=std):
        out = np.zeros_like(X)
        nz = std != 0
        out[:, nz] = (X[:, nz] - mean[nz]) / std[nz]
        return out
    scaled_common = scale_common(X_train_all)
    common_proto[fold] = prototypes_from_scaled([scaled_common], [tasks_train_all])

# Common share
correct_common = 0
total_common = 0
for fold in range(9):
    mean, std = common_params[fold]
    proto = common_proto[fold]
    for i, c in enumerate(children_sorted):
        if i % 9 != fold:
            continue
        tasks, X = data[c]
        out = np.zeros_like(X)
        nz = std != 0
        out[:, nz] = (X[:, nz] - mean[nz]) / std[nz]
        pred = classify(out, proto)
        correct_common += int(np.sum(pred == tasks))
        total_common += len(tasks)
share_common = correct_common / total_common
print(f"common correct {correct_common}/{total_common} = {share_common}")

# Own shares
share_own = []
right_counts = {}
for k in range(2, 9):
    correct = 0
    total = 0
    for i, c in enumerate(children_sorted):
        fold = i % 9
        tasks, X = data[c]
        proto = own_proto[fold]
        for idx in itertools.combinations(range(8), k):
            idx_arr = np.array(idx)
            Xs = X[idx_arr]
            scaled = scale_group(Xs)
            pred = classify(scaled, proto)
            correct += int(np.sum(pred == tasks[idx_arr]))
            total += k
    share_own.append(correct / total)
    right_counts[k] = correct
    print(f"k={k} correct {correct}/{total} = {correct/total}")

enough = None
for idx, k in enumerate(range(2, 9)):
    if all(share_own[j] > share_common for j in range(idx, 7)):
        enough = k
        break
print("enough", enough)

results = {
    "share_own": share_own,
    "share_common": share_common,
    "enough": enough,
    "right_with_3": right_counts[3],
}
with open('results.json', 'w') as f:
    json.dump(results, f)
print(results)
