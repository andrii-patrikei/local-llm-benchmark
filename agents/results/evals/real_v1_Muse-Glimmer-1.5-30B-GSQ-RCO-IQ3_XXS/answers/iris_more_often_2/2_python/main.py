import csv, json, math
import numpy as np

MOD = 2**31

def run_one(seed, train_list_X, eval_X, eval_labels):
    x_state = seed
    def next_u():
        nonlocal x_state
        x_state = (1103515245 * x_state + 12345) % MOD
        return x_state / MOD

    lows = eval_X.min(axis=0)  # 150 flowers min/max same as eval set
    highs = eval_X.max(axis=0)
    W = np.empty((40, 4), dtype=np.float64)
    for i in range(40):
        for j in range(4):
            W[i, j] = lows[j] + next_u() * (highs[j] - lows[j])

    rows = np.arange(40) // 5
    cols = np.arange(40) % 5
    n_train = len(train_list_X)

    for t in range(10000):
        u = next_u()
        idx = int(math.floor(u * n_train))  # u in [0,1), idx < n_train
        flower = train_list_X[idx]
        # winner: smallest Euclidean, tie smallest node (np.argmin first)
        diffs = W - flower
        dists2 = np.einsum('ij,ij->i', diffs, diffs)
        winner = int(np.argmin(dists2))
        a = 0.5 - 0.49 * t / 9999
        s = 3 - 2.5 * t / 9999
        d = np.sqrt((rows - rows[winner])**2 + (cols - cols[winner])**2)
        h = np.exp(-(d**2) / (2 * s * s))
        # every node moves by a*h * (flower - W)
        W += (a * h)[:, None] * (flower - W)

    # final assignment for 150 flowers
    # counts per node per species
    species_list = ['setosa', 'versicolor', 'virginica']
    counts = np.zeros((40, 3), dtype=int)
    total_dist = 0.0
    for flower, lab in zip(eval_X, eval_labels):
        diffs = W - flower
        dists2 = np.einsum('ij,ij->i', diffs, diffs)
        winner = int(np.argmin(dists2))
        total_dist += math.sqrt(dists2[winner])
        counts[winner, species_list.index(lab)] += 1

    setosa_nodes = 0
    others_nodes = 0
    for i in range(40):
        if counts[i].sum() == 0:
            continue
        # unique max?
        max_c = counts[i].max()
        if np.sum(counts[i] == max_c) != 1:
            continue  # tie
        winner_species = int(np.argmax(counts[i]))
        if winner_species == 0:
            setosa_nodes += 1
        else:
            others_nodes += 1
    qe = total_dist / len(eval_X)
    return setosa_nodes, others_nodes, qe

def main():
    with open('iris.csv', newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        rows_data = []
        labels = []
        for r in reader:
            if not r:
                continue
            rows_data.append([float(r[0]), float(r[1]), float(r[2]), float(r[3])])
            labels.append(r[4].strip().strip('"'))
    X = np.array(rows_data, dtype=np.float64)
    # scale n-1 std
    means = X.mean(axis=0)
    stds = X.std(axis=0, ddof=1)
    Xs = (X - means) / stds

    setosa_idx = [i for i, lab in enumerate(labels) if lab == 'setosa']
    listA = Xs  # 150 in file order
    listB = np.concatenate([Xs] + [Xs[setosa_idx]] * 3, axis=0)  # 300

    setosa_a = setosa_b = others_a = others_b = 0
    qe_a_list = []
    qe_b_list = []
    maps_with_more = 0
    for seed in range(1, 21):
        sa, oa, qea = run_one(seed, listA, Xs, labels)
        sb, ob, qeb = run_one(seed, listB, Xs, labels)
        setosa_a += sa; others_a += oa; qe_a_list.append(qea)
        setosa_b += sb; others_b += ob; qe_b_list.append(qeb)
        if sb > sa:
            maps_with_more += 1
        print(seed, sa, sb, oa, ob, qea, qeb, flush=True)

    results = {
        "setosa_nodes_a": setosa_a,
        "setosa_nodes_b": setosa_b,
        "others_nodes_a": others_a,
        "others_nodes_b": others_b,
        "quantization_error_a": float(np.mean(qe_a_list)),
        "quantization_error_b": float(np.mean(qe_b_list)),
        "maps_with_more": maps_with_more,
    }
    with open('results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(results)

if __name__ == '__main__':
    main()
