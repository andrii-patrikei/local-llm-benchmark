import numpy as np, som_lab
from step05 import hull_dist  # reuse validated helper

X, Xz, y = som_lab.load_iris()
vv = (y == 'versicolor') | (y == 'virginica')
V_data = Xz[vv]                       # reading A: overlap zone in data space
TOL = 1e-6

rows = []
for seed in range(26):                # seeds 0-24 plus 42 at the end
    s = 42 if seed == 25 else seed
    W, info = som_lab.train_som(Xz, seed=s)
    bmu = som_lab.node_species(Xz, W, y)
    counts = np.bincount(bmu, minlength=40)
    used = counts > 0
    unused = ~used
    # reading B: weights of nodes that are BMU of versicolor/virginica samples
    vv_nodes = np.unique(bmu[vv])
    V_w = W[vv_nodes]
    dA = hull_dist(V_data, W, iters=10000)
    dB = hull_dist(V_w, W, iters=10000)
    inA = dA < TOL
    inB = dB < TOL
    fu_A = inA[unused].mean(); fa_A = inA[used].mean()
    fu_B = inB[unused].mean(); fb_B = inB[used].mean()
    rows.append((s, int(unused.sum()), fu_A, fa_A, fu_A - fa_A, fu_B, fb_B, fu_B - fb_B,
                 int(inA.sum()), len(vv_nodes), int(unused.sum() - (unused & inA).sum())))
    print(f"seed {s:2d} | unused {int(unused.sum()):2d} | A: unf_in {fu_A:.3f} used_in {fa_A:.3f} diff {fu_A-fa_A:+.3f} | "
          f"B: unf_in {fu_B:.3f} used_in {fb_B:.3f} diff {fu_B-fb_B:+.3f} | tot_inA {int(inA.sum())}/40, vv_nodes {len(vv_nodes)}")

arr = np.array([[r[0], r[4], r[7]] for r in rows])
m = arr[:25]  # seeds 0-24
print("\n--- seeds 0-24 ---")
print("mean diff A:", round(m[:,1].mean(), 4), " mean diff B:", round(m[:,2].mean(), 4))
print("seeds with diffA >= 0.15:", int((m[:,1] >= 0.15).sum()), "/25;  diffB >= 0.15:", int((m[:,2] >= 0.15).sum()), "/25")
print("seeds with diffA > 0:", int((m[:,1] > 0).sum()), "; diffB > 0:", int((m[:,2] > 0).sum()))
fu = np.array([r[2] for r in rows[:25]]); fa = np.array([r[3] for r in rows[:25]])
print("mean frac unused in hull A:", round(fu.mean(), 4), " mean frac used in hull A:", round(fa.mean(), 4))
fuB = np.array([r[5] for r in rows[:25]]); fbB = np.array([r[6] for r in rows[:25]])
print("mean frac unused in hull B:", round(fuB.mean(), 4), " mean frac used in hull B:", round(fB := fbB.mean(), 4))
print("mean #unused nodes:", round(np.mean([r[1] for r in rows[:25]]), 2))
print("seed42 row (unused, fuA, faA, diffA, fuB, fbB, diffB):", rows[25][1:])