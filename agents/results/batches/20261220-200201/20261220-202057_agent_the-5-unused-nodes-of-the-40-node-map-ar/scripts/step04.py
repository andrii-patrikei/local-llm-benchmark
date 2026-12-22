import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5
ctr = ((rows-1)/2, (cols-1)/2)
centroid = Xz.mean(axis=0)

def run(seeds):
    diffs, rings, fspaces = [], [], []
    for s in seeds:
        W, info = som_lab.train_som(Xz, seed=s)
        bmu = som_lab.node_species(Xz, W, y)
        used = np.unique(bmu)
        dead = np.array(sorted(set(range(rows*cols)) - set(used.tolist())), dtype=int)
        rr, cc = np.divmod(np.arange(rows*cols), cols)
        md = np.abs(rr - ctr[0]) + np.abs(cc - ctr[1])
        diffs.append(md[dead].mean() - md[used].mean())
        rings.append(int(((rr==0)|(rr==rows-1)|(cc==0)|(cc==cols-1))[dead].sum()))
        fspaces.append(np.linalg.norm(W[dead]-centroid, axis=1).mean() -
                        np.linalg.norm(W[used]-centroid, axis=1).mean())
    return np.array(diffs), np.array(rings), np.array(fspaces)

for name, seeds in [("seeds 0-19", range(20)), ("seeds 100-119", range(100,120)), ("seeds 40-59", range(40,60))]:
    d, rg, fs = run(seeds)
    print(f"{name}: diff(dead-used) mean {d.mean():+.3f} sd {d.std():.3f}, "
          f"seeds diff>=+0.8: {(d>=0.8).sum()}/20; ring-dead mean {rg.mean():.2f}, "
          f"seeds >=3 ring: {(rg>=3).sum()}/20; feature-space dead-vs-used dist diff mean {fs.mean():+.3f}, "
          f"seeds dead farther in feature space: {(fs>0).sum()}/20")