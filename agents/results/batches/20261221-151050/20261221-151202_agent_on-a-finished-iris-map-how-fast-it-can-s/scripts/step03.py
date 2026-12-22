import som_lab, numpy as np

# 1) verify schedule is constant when start==end
a, s = som_lab.schedule(0, 2000, (0.0125, 0.0125), (1.0, 1.0))
a2, s2 = som_lab.schedule(1999, 2000, (0.0125, 0.0125), (1.0, 1.0))
print("schedule const check:", a, a2, s, s2)

# 2) hand-check setosa_only_nodes on a tiny example
assign = np.array([0, 1, 2, 3, 4])  # samples 0-1 setosa(win node0,1), 2-4 others(win 2,3,4)
y = np.array(["setosa","setosa","versicolor","virginica","virginica"])
is_set = y == "setosa"
nodes = set(assign[~is_set].tolist())
base = set(assign[is_set].tolist()) - nodes
print("tiny example setosa-only nodes:", sorted(base))  # expect {0,1}

# 3) robustness: seeds 200-209
X, Xz, y = som_lab.load_iris()
is_set = (y == "setosa"); Xz_ns = Xz[~is_set]
def setosa_only(assign):
    ns = set(assign[~is_set].tolist()); st = set(assign[is_set].tolist())
    return st - ns
means = {}
for s in [0.7, 1.0, 1.5]:
    al = 0.0125 / s**3
    shares = []
    for seed in range(200, 210):
        W, _ = som_lab.train_som(Xz, seed=seed)
        base = setosa_only(np.argmin(som_lab.distances(Xz, W), axis=1))
        W2, _ = som_lab.train_som(Xz_ns, rows=8, cols=5, steps=2000,
                                  alpha=(al, al), sigma=(s, s), seed=seed, init=W)
        after = setosa_only(np.argmin(som_lab.distances(Xz, W2), axis=1))
        shares.append(len(base & after) / len(base))
    means[s] = np.mean(shares)
    print(f"seeds200-209 sigma={s}: mean={means[s]:.4f} std={np.std(shares):.4f}")
diffs = [abs(means[x]-means[z]) for x in [0.7,1.0,1.5] for z in [0.7,1.0,1.5] if x < z]
print("max pairwise diff:", round(max(diffs),4), "all in [0.3,0.7]:", all(0.3<=v<=0.7 for v in means.values()))