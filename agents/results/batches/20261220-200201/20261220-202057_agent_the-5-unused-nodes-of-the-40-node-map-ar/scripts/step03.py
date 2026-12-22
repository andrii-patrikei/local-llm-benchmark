import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5
ctr = ((rows-1)/2, (cols-1)/2)

def run(seeds):
    recs = []
    for s in seeds:
        W, info = som_lab.train_som(Xz, seed=s)
        bmu = som_lab.node_species(Xz, W, y)
        used = np.unique(bmu)
        dead = np.array(sorted(set(range(rows*cols)) - set(used.tolist())), dtype=int)
        rr, cc = np.divmod(np.arange(rows*cols), cols)
        md = np.abs(rr - ctr[0]) + np.abs(cc - ctr[1])
        d_mean = md[dead].mean() if len(dead) else float('nan')
        u_mean = md[used].mean()
        ring = (rr == 0) | (rr == rows-1) | (cc == 0) | (cc == cols-1)
        n_ring_dead = int(ring[dead].sum())
        recs.append((s, len(dead), d_mean, u_mean, d_mean - u_mean, n_ring_dead,
                     sorted(dead.tolist()), round(float(som_lab.quantisation_error(som_lab.distances(Xz,W))),4),
                     round(som_lab.topographic_error(som_lab.distances(Xz,W), cols),4)))
    return recs

recs = run(range(20))
print("seed nDead deadMD usedMD diff nRingDead deadNodes qe te")
for r in recs:
    print(r[0], r[1], f"{r[2]:.3f}", f"{r[3]:.3f}", f"{r[4]:+.3f}", r[5], r[6], r[7], r[8])

diffs = np.array([r[4] for r in recs])
rings = np.array([r[5] for r in recs])
ndead = np.array([r[1] for r in recs])
print("\nmean diff(dead-used MD):", round(diffs.mean(),3), "sd", round(diffs.std(),3),
      "min", round(diffs.min(),3), "max", round(diffs.max(),3))
print("seeds with diff >= 0.8:", int((diffs>=0.8).sum()), "/20")
print("mean ring-dead count:", round(rings.mean(),2), "distribution:", dict(zip(*np.unique(rings, return_counts=True))))
print("seeds with >=3 ring dead:", int((rings>=3).sum()), "/20")
print("dead counts per seed:", ndead.tolist())