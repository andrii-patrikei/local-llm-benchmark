import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
species = np.array(y)

def run(rows, cols, seed):
    W, info = som_lab.train_som(Xz, rows=rows, cols=cols, steps=10000, seed=seed)
    ev = som_lab.evaluate(Xz, W, y, rows, cols)
    # per-species separation: does each sample's BMU node majority species match?
    bmu = som_lab.node_species(Xz, W, y)
    d2 = som_lab.distances(Xz, W)
    maj = som_lab.purity(d2, y)  # returns overall? check
    # compute majority species per node manually
    counts = np.zeros((rows*cols, 3), dtype=int)
    names = sorted(set(y))
    nmap = {n:i for i,n in enumerate(names)}
    for s, b in zip(species, bmu):
        counts[b, nmap[s]] += 1
    maj_species = np.argmax(counts, axis=1)
    match = (maj_species[bmu] == np.array([nmap[s] for s in species]))
    vs_vv = (species != 'setosa')
    sep_vv = match[vs_vv].mean()   # share of versicolor+virginica correctly matched
    return ev['qe'], ev['te'], ev['nodes_used'], ev['purity'], sep_vv

seeds = list(range(10))
res = {}
for label,(r,c) in [('8x5',(8,5)), ('10x5',(10,5))]:
    rows_ = []
    for s in seeds:
        rows_.append(run(r,c,s))
    res[label] = rows_
    a = np.array(rows_)
    print(label, 'TE per seed:', np.round(a[:,1],4))
    print(label, f'TE mean={a[:,1].mean():.4f} QE mean={a[:,0].mean():.4f} purity mean={a[:,3].mean():.4f} vv-sep mean={a[:,4].mean():.4f} nodes_used mean={a[:,2].mean():.1f}')

te8 = np.array(res['8x5'])[:,1]; te10 = np.array(res['10x5'])[:,1]
diff = te10 - te8
print('per-seed TE diff (10x5 - 8x5):', np.round(diff,4))
print(f'mean diff={diff.mean():.4f}, wins 10x5={int((diff<0).sum())}, ties={int((diff==0).sum())}, losses={int((diff>0).sum())}')
print('literal prediction: mean TE 10x5 (seeds 0-9) =', round(te10.mean(),4), '< 0.0267?', te10.mean() < 0.0267)