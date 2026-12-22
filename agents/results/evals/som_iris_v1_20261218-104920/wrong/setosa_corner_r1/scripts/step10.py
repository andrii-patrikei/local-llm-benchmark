import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5
sp = {'setosa':0,'versicolor':1,'virginica':2}
seeds = [42, 0,1,2,3,4,5,6,7,8,9, 100,101,102,103,104]
stray_counts = []
for seed in seeds:
    W, _ = som_lab.train_som(Xz, rows=rows, cols=cols, seed=seed)
    bmu = np.argmin(som_lab.distances(Xz, W), axis=1)
    lab = np.full(rows*cols, -1)
    for k in range(rows*cols):
        idx = np.where(bmu==k)[0]          # correct: sample indices
        if len(idx):
            lab[k] = int(np.bincount([sp[s] for s in y[idx]]).argmax())
    stray = int(sum(1 for i in np.where(y=='setosa')[0] if lab[bmu[i]] != 0))
    stray_counts.append(stray)
    if stray: print(f"seed {seed}: stray setosa on non-setosa-majority nodes = {stray}")
print("seeds with zero stray setosa:", sum(1 for s in stray_counts if s==0), "/", len(seeds))
print("stray counts:", stray_counts)