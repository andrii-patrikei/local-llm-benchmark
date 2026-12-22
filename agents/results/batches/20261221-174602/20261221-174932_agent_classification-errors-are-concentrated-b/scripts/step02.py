import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5

def edges():
    E = []
    for r in range(rows):
        for c in range(cols):
            k = r*cols + c
            if c+1 < cols: E.append((k, k+1))
            if r+1 < rows: E.append((k, k+cols))
    return E
E = edges()
print("n edges:", len(E), "(expect 8*4 + 7*5 = 67)")

# hand-check on a tiny case: 2x2 grid, weights
Wt = np.array([[0.,0],[3.,0],[0.,4],[12.,0]])
Et = [(0,1),(0,2),(1,3),(2,3)]
gaps = np.linalg.norm(Wt[Et[:,0]] - Wt[Et[:,1]], axis=1)
print("tiny gaps:", gaps)  # expect 3,4,9,12 ; median 6.5, mean wall node 0 edges {0,1},{0,2} mean 3.5, ratio 3.5/6.5

ratios, qs, tes, nmm = [], [], [], []
undef = 0
for seed in range(20):
    W, info = som_lab.train_som(Xz, rows=rows, cols=cols, seed=seed)
    bmu = som_lab.node_species(Xz, W, y)          # node index per sample
    res = som_lab.evaluate(Xz, W, y, rows, cols)
    # majority species per node among assigned samples
    maj = {}
    for s, b in zip(y, bmu):
        maj.setdefault(b, []).append(s)
    maj = {b: max(set(v), key=v.count) for b, v in maj.items()}
    mismatched = np.array([y[i] != maj[bmu[i]] for i in range(len(y))])
    nmm.append(int(mismatched.sum()))
    qs.append(res['qe']); tes.append(res['te'])
    gaps = np.linalg.norm(W[E[:,0]] - W[E[:,1]], axis=1)
    wall_nodes = set(bmu[mismatched].tolist())
    inc = np.array([(a in wall_nodes) or (b in wall_nodes) for a, b in E])
    med = np.median(gaps)
    if inc.sum() == 0:
        undef += 1
        ratios.append(np.nan)
        print(f"seed {seed:2d}: no mismatched samples (TE={tes[-1]:.4f}), ratio undefined")
    else:
        ratio = gaps[inc].mean() / med
        ratios.append(ratio)
        print(f"seed {seed:2d}: mismatched={nmm[-1]:2d} inc_edges={inc.sum():2d} med_gap={med:.3f} wall_mean={gaps[inc].mean():.3f} ratio={ratio:.3f}")

ratios = np.array(ratios)
ok = ratios >= 1.5
print("--- summary ---")
print("seeds with ratio>=1.5:", int(ok.sum()), "of 20;", "undefined:", undef)
med_all = np.nanmedian(ratios)
print("median ratio over all 20 seeds:", round(med_all,3))
print("median ratio over defined seeds:", round(np.nanmedian(ratios),3))
print("mean ratio (defined):", round(np.nanmean(ratios),3), "spread min/max:", round(np.nanmin(ratios),3), round(np.nanmax(ratios),3))
print("QE mean:", round(np.mean(qs),4), " TE mean:", round(np.mean(tes),4))
print("mismatched counts per seed:", nmm)