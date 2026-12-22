import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5
E = []
for r in range(rows):
    for c in range(cols):
        k = r*cols + c
        if c+1 < cols: E.append((k, k+1))
        if r+1 < rows: E.append((k, k+cols))
E = np.array(E)

# tiny hand-check: 2x2 grid
Wt = np.array([[0.,0],[3.,0],[0.,4],[12.,0]])
Et = np.array([(0,1),(0,2),(1,3),(2,3)])
gaps = np.linalg.norm(Wt[Et[:,0]] - Wt[Et[:,1]], axis=1)
print("tiny gaps:", gaps, "(expect [3,4,9,12])")
wall = {0}
inc = np.array([(a in wall) or (b in wall) for a,b in Et])
print("tiny ratio:", gaps[inc].mean()/np.median(gaps), "(expect 3.5/6.5 = 0.538)")

ratios, qs, tes, nmm = [], [], [], []
undef = 0
for seed in range(20):
    W, info = som_lab.train_som(Xz, rows=rows, cols=cols, seed=seed)
    bmu = som_lab.node_species(Xz, W, y)
    res = som_lab.evaluate(Xz, W, y, rows, cols)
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
        print(f"seed {seed:2d}: mismatched={nmm[-1]:2d} inc_edges={int(inc.sum()):2d} med_gap={med:.3f} wall_mean={gaps[inc].mean():.3f} ratio={ratio:.3f}")

ratios = np.array(ratios)
ok = ratios >= 1.5
print("--- summary ---")
print("seeds with ratio>=1.5:", int(ok.sum()), "of 20;", "undefined:", undef)
print("median ratio over all 20 seeds:", round(float(np.nanmedian(ratios)),3))
print("mean ratio (defined):", round(float(np.nanmean(ratios)),3), "min/max:", round(float(np.nanmin(ratios)),3), round(float(np.nanmax(ratios)),3))
print("QE mean:", round(float(np.mean(qs)),4), " TE mean:", round(float(np.mean(tes)),4))
print("mismatched counts per seed:", nmm)