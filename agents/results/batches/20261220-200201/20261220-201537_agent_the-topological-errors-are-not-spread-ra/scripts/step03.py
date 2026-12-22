import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
cols = 5
is_set = y == "setosa"; is_vv = ~is_set
# overlap reference in raw feature space: versicolor vs virginica petal length overlap
pl = X[:, 2]
print("petal length ranges: setosa %.2f-%.2f, versicolor %.2f-%.2f, virginica %.2f-%.2f" % (
    pl[y=='setosa'].min(), pl[y=='setosa'].max(), pl[y=='versicolor'].min(), pl[y=='versicolor'].max(),
    pl[y=='virginica'].min(), pl[y=='virginica'].max()))
overlap = (pl >= 3.0) & (pl <= 6.9)  # region where versicolor and virginica ranges overlap (from printed ranges below)

pairs4_counts, err_near = [], []
for seed in range(20):
    W, _ = som_lab.train_som(Xz, seed=seed)
    d2 = som_lab.distances(Xz, W)
    order = np.argsort(d2, axis=1); b1, b2 = order[:,0], order[:,1]
    r1,c1 = np.divmod(b1,cols); r2,c2 = np.divmod(b2,cols)
    err = ~((np.abs(r1-r2)<=1)&(np.abs(c1-c2)<=1))
    assign = np.argmin(d2, axis=1)
    maj = {}
    for node in np.unique(assign):
        u, cnt = np.unique(y[assign==node], return_counts=True)
        maj[node] = u[cnt.argmax()]
    nodes = np.array(sorted(maj)); n4 = 0
    for i,a in enumerate(nodes):
        for b in nodes[i+1:]:
            ra,ca = divmod(a,cols); rb,cb = divmod(b,cols)
            dr,dc = abs(ra-rb), abs(ca-cb)
            if dr+dc != 1: continue  # 4-neighbour only
            if maj[a]!=maj[b] and maj[a] in ("versicolor","virginica") and maj[b] in ("versicolor","virginica"):
                n4 += 1
    pairs4_counts.append(n4)
    # are vv error samples in the versicolor/virginica overlap? (petal length in overlap band)
    ev = np.where(err & is_vv)[0]
    if len(ev): err_near.append(overlap[ev].mean())

p4 = np.array(pairs4_counts)
print("4-neighbour vv-majority-differing pairs: seeds with >=2: %d/20, mean %.2f, min %d, max %d" % (
    (p4>=2).sum(), p4.mean(), p4.min(), p4.max()))
print("per-seed 4-adj counts:", p4.tolist())
print("fraction of vv error samples with petal length in versicolor/virginica overlap band: mean %.3f over %d seeds with errors" % (
    np.mean(err_near), len(err_near)))
# setosa samples: any in overlap band?
print("setosa samples in overlap band:", int(overlap[is_set].sum()), "of 50")