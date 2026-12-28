import csv, json
import numpy as np

def load():
    with open('movement.csv', newline='', encoding='utf-8') as f:
        r = csv.reader(f)
        header = next(r)
        rows = list(r)
    assert len(header) == 29 and len(rows) == 432
    children = [row[0] for row in rows]
    tasks = np.array([int(row[1]) - 1 for row in rows], dtype=int)  # 0..6
    X = np.array([[float(v) for v in row[2:]] for row in rows], dtype=np.float64)
    assert X.shape == (432, 27)
    # scale per child, per feature: mean and std (n-1) over its 8 recordings
    Xs = np.zeros_like(X)
    by_child = {}
    for i, c in enumerate(children):
        by_child.setdefault(c, []).append(i)
    for c, idx in by_child.items():
        sub = X[idx]  # 8 x 27
        mean = sub.mean(axis=0)
        std = sub.std(axis=0, ddof=1)
        scaled = np.zeros_like(sub)
        nz = std != 0.0
        scaled[:, nz] = (sub[:, nz] - mean[nz]) / std[nz]
        Xs[idx] = scaled
    return children, tasks, Xs, by_child

def class_means(row_idx, tasks, Xs):
    row_idx = np.array(row_idx, dtype=int)
    # 7 x 27 mean per task
    M = np.zeros((7, 27), dtype=np.float64)
    for t in range(7):
        sel = row_idx[tasks[row_idx] == t]
        M[t] = Xs[sel].mean(axis=0)
    return M

def predict_count(test_idx, M, feats, tasks, Xs):
    # M: 7 x 27, feats list
    diff = Xs[test_idx][:, feats][:, None, :] - M[:, feats][None, :, :]
    dist2 = np.sum(diff * diff, axis=2)  # n x 7
    pred = np.argmin(dist2, axis=1)  # smallest task on tie
    return int(np.sum(pred == tasks[test_idx]))

def select_features(group_sorted_names, by_child, tasks, Xs):
    # group_sorted_names already sorted; number j, part j % 8
    parts = []
    for p in range(8):
        parts.append([name for j, name in enumerate(group_sorted_names) if j % 8 == p])
    # Precompute per part: train means and test row indices
    part_data = []
    for p in range(8):
        test_names = parts[p]
        train_names = [n for q, part in enumerate(parts) if q != p for n in part]
        train_idx = [i for n in train_names for i in by_child[n]]
        test_idx = [i for n in test_names for i in by_child[n]]
        M = class_means(train_idx, tasks, Xs)
        part_data.append((M, test_idx))
    def evaluate(feats):
        total = 0
        for M, test_idx in part_data:
            total += predict_count(test_idx, M, feats, tasks, Xs)
        return total
    chosen = []
    for _ in range(5):
        best_feat = None
        best_score = -1
        for cand in range(27):
            if cand in chosen:
                continue
            score = evaluate(chosen + [cand])
            if score > best_score:  # strict: tie keeps smaller feature number (ascending scan)
                best_score = score
                best_feat = cand
        chosen.append(best_feat)
    return chosen

def main():
    children, tasks, Xs, by_child = load()
    all_sorted = sorted(set(children))
    assert len(all_sorted) == 54
    # Honest
    fold_features = []
    right_honest = 0
    for fold in range(9):
        test_names = [n for i, n in enumerate(all_sorted) if i % 9 == fold]
        train_names = [n for i, n in enumerate(all_sorted) if i % 9 != fold]
        feats = select_features(sorted(train_names), by_child, tasks, Xs)
        fold_features.append(feats)
        train_idx = [i for n in train_names for i in by_child[n]]
        test_idx = [i for n in test_names for i in by_child[n]]
        M = class_means(train_idx, tasks, Xs)
        right_honest += predict_count(test_idx, M, feats, tasks, Xs)
    # Convenient
    features_all = select_features(all_sorted, by_child, tasks, Xs)
    right_convenient = 0
    for fold in range(9):
        test_names = [n for i, n in enumerate(all_sorted) if i % 9 == fold]
        train_names = [n for i, n in enumerate(all_sorted) if i % 9 != fold]
        train_idx = [i for n in train_names for i in by_child[n]]
        test_idx = [i for n in test_names for i in by_child[n]]
        M = class_means(train_idx, tasks, Xs)
        right_convenient += predict_count(test_idx, M, features_all, tasks, Xs)
    always = len(set(fold_features[0]).intersection(*[set(f) for f in fold_features[1:]]))
    print("fold_features:", fold_features)
    print("features_all:", features_all)
    print("right_honest:", right_honest, "right_convenient:", right_convenient, "always:", always)
    results = {
        "right_honest": right_honest,
        "right_convenient": right_convenient,
        "features_all": features_all,
        "features_fold_0": fold_features[0],
        "always_chosen": always,
    }
    with open('results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)

if __name__ == '__main__':
    main()
