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

variants = {k: [] for k in ["med_all","mean_all","med_wall","single_only","max_ratio"]}
for seed in range(20):
    W, info = som_lab.train_som(Xz, rows=rows, cols=cols, seed=seed)
    bmu = som_lab.node_species(Xz, W, y)
    maj = {}
    for s, b in zip(y, bmu): maj.setdefault(b, []).append(s)
    maj = {b: max(set(v), key=v.count) for b, v in maj.items()}
    mis = np.array([y[i] != maj[bmu[i]] for i in range(len(y))])
    wall = set(bmu[mis].tolist())
    gaps = np.linalg.norm(W[E[:,0]] - W[E[:,1]], axis=1)
    inc = np.array([(a in wall) or (b in wall) for a,b in E])
    single = np.array([(a in wall) != (b in wall) for a,b in E])
    variants["med_all"].append(gaps[inc].mean()/np.median(gaps))
    variants["mean_all"].append(gaps[inc].mean()/gaps.mean())
    variants["med_wall"].append(np.median(gaps[inc])/np.median(gaps))
    variants["single_only"].append(gaps[single].mean()/np.median(gaps))
    variants["max_ratio"].append(np.nan)
for k in ["med_all","mean_all","med_wall","single_only"]:
    v = np.array(variants[k])
    print(f"{k:11s}: n>=1.5 {int((v>=1.5).sum()):2d}/20  median {np.median(v):.3f}  mean {v.mean():.3f}  min {v.min():.3f} max {v.max():.3f}")