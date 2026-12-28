import csv, json, math
import numpy as np

def load_recordings(path):
    recs = []
    cur_key = None
    cur_rows = []
    with open(path, newline='') as f:
        r = csv.reader(f)
        header = next(r)
        for row in r:
            key = (row[0], int(row[1]))
            if key != cur_key:
                if cur_key is not None:
                    recs.append((cur_key[0], cur_key[1], np.array(cur_rows, dtype=np.float64)))
                cur_key = key
                cur_rows = []
            cur_rows.append([float(x) for x in row[2:8]])
        if cur_key is not None:
            recs.append((cur_key[0], cur_key[1], np.array(cur_rows, dtype=np.float64)))
    return recs

def compute_looks(data, H, sumH2):
    n = data.shape[0]
    if n < 400:
        return np.zeros((0, 243), dtype=np.float64)
    starts = range(0, n - 400 + 1, 200)
    looks = []
    denom = 100.0 * sumH2
    for st in starts:
        win = data[st:st+400]
        means = win.mean(axis=0)  # 6
        y = (win - means) * H[:, None]
        F = np.fft.fft(y, axis=0)[1:41]  # 40 x 6
        power = (np.abs(F) ** 2) / denom + 0.000001
        feat = np.log10(power)  # 40 x 6
        look = np.empty(243, dtype=np.float64)
        for c in range(6):
            look[c*40:(c+1)*40] = feat[:, c]
        look[240:243] = means[:3]
        looks.append(look)
    if looks:
        return np.stack(looks)
    return np.zeros((0, 243), dtype=np.float64)

# grid distances
GRID_COORDS = [(i // 5, i % 5) for i in range(25)]
GD2 = np.zeros((25, 25), dtype=np.float64)
for a in range(25):
    for b in range(25):
        GD2[a, b] = (GRID_COORDS[a][0] - GRID_COORDS[b][0]) ** 2 + (GRID_COORDS[a][1] - GRID_COORDS[b][1]) ** 2

def assign_nearest(X, nodes, sqrtInv=None):
    if sqrtInv is None:
        x_norm = np.sum(X * X, axis=1)
        w_norm = np.sum(nodes * nodes, axis=1)
        d2 = x_norm[:, None] + w_norm[None, :] - 2.0 * (X @ nodes.T)
    else:
        Xt = X @ sqrtInv
        Wt = nodes @ sqrtInv
        x_norm = np.sum(Xt * Xt, axis=1)
        w_norm = np.sum(Wt * Wt, axis=1)
        d2 = x_norm[:, None] + w_norm[None, :] - 2.0 * (Xt @ Wt.T)
    return np.argmin(d2, axis=1)

def train_som(X_train, X_test, sqrtInv=None):
    N = X_train.shape[0]
    init_idx = [(i * N) // 25 for i in range(25)]
    nodes = X_train[init_idx].copy()
    if sqrtInv is None:
        Xt = X_train
    else:
        Xt = X_train @ sqrtInv
    x_norm = np.sum(Xt * Xt, axis=1)  # precompute, not changing
    for t in range(50):
        s = 2.5 - 2.0 * t / 49.0
        if sqrtInv is None:
            Wt = nodes
        else:
            Wt = nodes @ sqrtInv
        w_norm = np.sum(Wt * Wt, axis=1)
        d2 = x_norm[:, None] + w_norm[None, :] - 2.0 * (Xt @ Wt.T)
        assign = np.argmin(d2, axis=1)
        W = np.exp(-GD2[:, assign] / (2.0 * s * s))  # 25 x N
        nodes = (W @ X_train) / np.sum(W, axis=1, keepdims=True)
    train_assign = assign_nearest(X_train, nodes, sqrtInv)
    test_assign = assign_nearest(X_test, nodes, sqrtInv)
    return nodes, train_assign, test_assign

def majority_from_counts(counts):
    # counts indexed by task value (0..8), tasks 1..8 possible
    best_task = None
    best_count = -1
    for task in range(1, 9):
        if counts[task] > best_count:
            best_count = counts[task]
            best_task = task
    if best_count == 0:
        return None
    return best_task

def predict_accuracy(train_assign, test_assign, train_tasks, test_tasks, grouping=None, by_group=False):
    if not by_group:
        counts = [np.zeros(9, dtype=int) for _ in range(25)]
        for a, task in zip(train_assign, train_tasks):
            counts[a][task] += 1
        preds = [majority_from_counts(c) for c in counts]
        correct = 0
        for a, task in zip(test_assign, test_tasks):
            p = preds[a]
            if p is not None and p == task:
                correct += 1
        return correct
    else:
        counts = [np.zeros(9, dtype=int) for _ in range(7)]
        for a, task in zip(train_assign, train_tasks):
            counts[grouping[a]][task] += 1
        preds = [majority_from_counts(c) for c in counts]
        correct = 0
        for a, task in zip(test_assign, test_tasks):
            p = preds[grouping[a]]
            if p is not None and p == task:
                correct += 1
        return correct

def agglomerate_usual(nodes):
    # pairwise Euclidean distances between node values
    n_norm = np.sum(nodes * nodes, axis=1)
    d2 = n_norm[:, None] + n_norm[None, :] - 2.0 * (nodes @ nodes.T)
    # clip small negatives
    d2 = np.maximum(d2, 0.0)
    dist = np.sqrt(d2)
    groups = [[i] for i in range(25)]
    while len(groups) > 7:
        # groups should be sorted by smallest node
        groups.sort(key=lambda g: g[0])
        best_val = None
        best_pair = None
        for p in range(len(groups)):
            for q in range(p+1, len(groups)):
                total = 0.0
                for a in groups[p]:
                    for b in groups[q]:
                        total += dist[a, b]
                avg = total / (len(groups[p]) * len(groups[q]))
                if best_val is None or avg < best_val:
                    best_val = avg
                    best_pair = (p, q)
        p, q = best_pair
        merged = sorted(groups[p] + groups[q])
        new_groups = []
        for idx, g in enumerate(groups):
            if idx != p and idx != q:
                new_groups.append(g)
        new_groups.append(merged)
        groups = new_groups
    groups.sort(key=lambda g: g[0])
    assign = np.empty(25, dtype=int)
    for gi, g in enumerate(groups):
        for node in g:
            assign[node] = gi
    return assign

def information(assign, J, Gnum):
    M = np.zeros((25, Gnum), dtype=np.float64)
    M[np.arange(25), assign] = 1.0
    Gmat = M.T @ (J @ M)
    r = np.sum(Gmat, axis=1)
    pos = Gmat > 0
    term1 = np.sum(Gmat[pos] * np.log(Gmat[pos]))
    posr = r > 0
    term2 = np.sum(r[posr] * np.log(r[posr]))
    return term1 - 2.0 * term2

def agglomerate_pairs(J):
    groups = [[i] for i in range(25)]
    while len(groups) > 7:
        groups.sort(key=lambda g: g[0])
        best_info = None
        best_pair = None
        for p in range(len(groups)):
            for q in range(p+1, len(groups)):
                trial_groups = []
                for idx, g in enumerate(groups):
                    if idx != p and idx != q:
                        trial_groups.append(g)
                trial_groups.append(sorted(groups[p] + groups[q]))
                assign = np.empty(25, dtype=int)
                for gi, g in enumerate(trial_groups):
                    for node in g:
                        assign[node] = gi
                info = information(assign, J, len(trial_groups))
                if best_info is None or info > best_info:
                    best_info = info
                    best_pair = (p, q)
        p, q = best_pair
        merged = sorted(groups[p] + groups[q])
        new_groups = []
        for idx, g in enumerate(groups):
            if idx != p and idx != q:
                new_groups.append(g)
        new_groups.append(merged)
        groups = new_groups
    groups.sort(key=lambda g: g[0])
    assign = np.empty(25, dtype=int)
    for gi, g in enumerate(groups):
        for node in g:
            assign[node] = gi
    # local moves, group numbers fixed, 7 groups
    cur_info = information(assign, J, 7)
    while True:
        changed = False
        for node in range(25):
            for target in range(7):
                if target == assign[node]:
                    continue
                trial = assign.copy()
                trial[node] = target
                info_trial = information(trial, J, 7)
                if info_trial - cur_info > 0.000000000001:
                    assign = trial
                    cur_info = info_trial
                    changed = True
        if not changed:
            break
    return assign

def build_R(T, I, S, kappa):
    A = T - kappa * I
    # symmetric eigendecomposition
    eigvals, eigvecs = np.linalg.eigh(A)
    clipped = np.where(eigvals < 0, 0.0, eigvals)
    # reconstruct: V diag(clipped) V^T
    A_clip = (eigvecs * clipped) @ eigvecs.T
    M = A_clip + S
    trace_val = np.trace(M)
    R = M.copy()
    diag_add = 0.03 * (trace_val / 243.0)
    R[np.diag_indices_from(R)] += diag_add
    return R

def sqrt_inv_R(R):
    eigvals, eigvecs = np.linalg.eigh(R)
    # assume positive; if non-positive, clip? but spec expects positive
    # Use 1/sqrt; guard
    inv_sqrt = 1.0 / np.sqrt(eigvals)
    return (eigvecs * inv_sqrt) @ eigvecs.T

def main():
    recs_raw = load_recordings('movement_raw.csv')
    i_arr = np.arange(400, dtype=np.float64)
    H = 0.5 - 0.5 * np.cos(2.0 * np.pi * i_arr / 400.0)
    sumH2 = np.sum(H * H)

    recordings = []  # each: child, activity, task, mean_look, looks
    total_looks = 0
    for child, activity, data in recs_raw:
        looks = compute_looks(data, H, sumH2)
        total_looks += looks.shape[0]
        task = 2 if activity == 8 else activity
        if looks.shape[0] > 0:
            mean_look = np.mean(looks, axis=0)
        else:
            mean_look = np.zeros(243, dtype=np.float64)
        recordings.append({
            'child': child,
            'activity': activity,
            'task': task,
            'mean_look': mean_look,
            'looks': looks,
        })

    children_sorted = sorted(set(r['child'] for r in recordings))
    child_to_idx = {c: i for i, c in enumerate(children_sorted)}
    for r in recordings:
        r['child_idx'] = child_to_idx[r['child']]

    usual_by_node = 0
    usual_by_group = 0
    pairs_by_node = 0
    pairs_by_group = 0
    kappa_sum = 0.0
    usual_groups_fold0 = None
    pairs_groups_fold0 = None

    for fold in range(9):
        train_recs = [r for r in recordings if r['child_idx'] % 9 != fold]
        test_recs = [r for r in recordings if r['child_idx'] % 9 == fold]
        N = len(train_recs)  # 384
        assert N == 384 and len(test_recs) == 48
        X_train_raw = np.stack([r['mean_look'] for r in train_recs])
        X_test_raw = np.stack([r['mean_look'] for r in test_recs])
        train_tasks = np.array([r['task'] for r in train_recs], dtype=int)
        test_tasks = np.array([r['task'] for r in test_recs], dtype=int)
        mean_vec = np.mean(X_train_raw, axis=0)
        std_vec = np.std(X_train_raw, axis=0, ddof=1)
        X_train = (X_train_raw - mean_vec) / std_vec
        X_test = (X_test_raw - mean_vec) / std_vec
        looks_scaled_list = []
        for r in train_recs:
            looks_scaled_list.append((r['looks'] - mean_vec) / std_vec)
        L_all = np.vstack(looks_scaled_list) if looks_scaled_list else np.zeros((0, 243))
        L = L_all.shape[0]

        # Usual map
        nodes_u, train_assign_u, test_assign_u = train_som(X_train, X_test, None)
        usual_groups = agglomerate_usual(nodes_u)
        usual_by_node += predict_accuracy(train_assign_u, test_assign_u, train_tasks, test_tasks, by_group=False)
        usual_by_group += predict_accuracy(train_assign_u, test_assign_u, train_tasks, test_tasks, grouping=usual_groups, by_group=True)
        if fold == 0:
            usual_groups_fold0 = [int(x) for x in usual_groups]

        # Precompute T, I, S for pairs
        Xc = X_train - np.mean(X_train, axis=0)
        T = (Xc.T @ Xc) / (N - 1)
        # I
        # group by child
        child_to_indices = {}
        for idx, r in enumerate(train_recs):
            child_to_indices.setdefault(r['child'], []).append(idx)
        I_sum = np.zeros((243, 243), dtype=np.float64)
        for child, idxs in child_to_indices.items():
            Xchild = X_train[idxs]
            Q = Xchild - np.mean(Xchild, axis=0)
            I_sum += Q.T @ Q
        I_mat = I_sum / (N - 48)
        # S
        S_sum = np.zeros((243, 243), dtype=np.float64)
        for idx, looks_scaled in enumerate(looks_scaled_list):
            Q = looks_scaled - X_train[idx]
            S_sum += Q.T @ Q
        S_mat = S_sum / (L - N) / (L / N)

        kappa_used = 1.0
        ks = []
        final_nodes_p = None
        final_train_assign_p = None
        final_test_assign_p = None
        final_groups_p = None

        for round_idx in range(3):
            R = build_R(T, I_mat, S_mat, kappa_used)
            sqrtInv = sqrt_inv_R(R)
            nodes_p, train_assign_p, test_assign_p = train_som(X_train, X_test, sqrtInv)
            # single look assignments
            look_assign = assign_nearest(L_all, nodes_p, sqrtInv)
            # C matrix
            C_mat = np.zeros((25, 25), dtype=np.float64)
            ptr = 0
            for looks_scaled in looks_scaled_list:
                n = looks_scaled.shape[0]
                if n >= 2:
                    counts = np.bincount(look_assign[ptr:ptr+n], minlength=25).astype(np.float64)
                    C_mat += (np.outer(counts, counts) - np.diag(counts)) / (n * (n - 1))
                ptr += n
            # D between nodes (squared Mahalanobis)
            Wt = nodes_p @ sqrtInv
            w_norm = np.sum(Wt * Wt, axis=1)
            D_mat = w_norm[:, None] + w_norm[None, :] - 2.0 * (Wt @ Wt.T)
            D_mat = np.maximum(D_mat, 0.0)
            # min to other node
            D_tmp = D_mat.copy()
            np.fill_diagonal(D_tmp, np.inf)
            mins = np.min(D_tmp, axis=1)
            h = np.median(mins)
            K_mat = np.exp(-D_mat / (2.0 * h))
            np.fill_diagonal(K_mat, 0.0)
            row_sum = np.sum(K_mat, axis=1)
            K_mat = K_mat / row_sum[:, None]
            counts_train_node = np.bincount(train_assign_p, minlength=25).astype(np.float64)
            K_mat = K_mat * (counts_train_node + 0.000000001)[:, None]
            K_mat = K_mat + K_mat.T
            J_mat = C_mat / np.sum(C_mat) + 0.2 * K_mat / np.sum(K_mat)
            J_mat = (J_mat + J_mat.T) / 2.0
            J_mat = J_mat / np.sum(J_mat)
            groups_p = agglomerate_pairs(J_mat)
            # compute k
            # group per recording
            rec_groups = groups_p[train_assign_p]
            # within-child same
            same_within = 0
            total_within = 0
            # group by child again
            for child, idxs in child_to_indices.items():
                # counts per group for this child
                cnt = np.bincount(rec_groups[idxs], minlength=7)
                same_within += np.sum(cnt * (cnt - 1) // 2)
                total_within += len(idxs) * (len(idxs) - 1) // 2
            cnt_all = np.bincount(rec_groups, minlength=7)
            total_same = np.sum(cnt_all * (cnt_all - 1) // 2)
            total_pairs = N * (N - 1) // 2
            total_diff = total_pairs - total_within
            same_diff = total_same - same_within
            share_diff = same_diff / total_diff if total_diff else 0.0
            share_same = same_within / total_within if total_within else 0.0
            k_new = (1.0 - share_diff) / max(0.2, 1.0 - share_same)
            ks.append(k_new)
            final_nodes_p = nodes_p
            final_train_assign_p = train_assign_p
            final_test_assign_p = test_assign_p
            final_groups_p = groups_p
            if round_idx == 0:
                kappa_used = ks[0]
            elif round_idx == 1:
                kappa_used = np.mean(ks[:2])
            else:
                kappa_used = np.mean(ks[:3])
        last_kappa = np.mean(ks)
        kappa_sum += last_kappa
        pairs_by_node += predict_accuracy(final_train_assign_p, final_test_assign_p, train_tasks, test_tasks, by_group=False)
        pairs_by_group += predict_accuracy(final_train_assign_p, final_test_assign_p, train_tasks, test_tasks, grouping=final_groups_p, by_group=True)
        if fold == 0:
            pairs_groups_fold0 = [int(x) for x in final_groups_p]
        print(f"fold {fold} done: usual_node={usual_by_node} usual_group={usual_by_group} pairs_node={pairs_by_node} pairs_group={pairs_by_group} kappa_mean_sofar={kappa_sum/(fold+1)}")

    results = {
        "looks": int(total_looks),
        "usual_by_node": int(usual_by_node),
        "usual_by_group": int(usual_by_group),
        "pairs_by_node": int(pairs_by_node),
        "pairs_by_group": int(pairs_by_group),
        "kappa": float(kappa_sum / 9.0),
        "usual_groups_fold0": usual_groups_fold0,
        "pairs_groups_fold0": pairs_groups_fold0,
    }
    with open('results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(results)

if __name__ == '__main__':
    main()
