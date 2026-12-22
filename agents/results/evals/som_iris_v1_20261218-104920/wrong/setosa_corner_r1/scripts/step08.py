import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
sp = {'setosa':0,'versicolor':1,'virginica':2}
W, _ = som_lab.train_som(Xz, rows=8, cols=5, seed=4)
bmu = np.argmin(som_lab.distances(Xz, W), axis=1)
for k in [13,14,15]:
    mm = bmu[bmu==k]
    labs = [sp[s] for s in y[mm]]
    print(k, "mm:", mm, "y:", y[mm], "labs:", labs, "bincount:", np.bincount(labs), "argmax:", np.bincount(labs).argmax())
grid_lab = np.empty(40, dtype=int)
for k in range(40):
    mm = bmu[bmu==k]
    grid_lab[k] = -1 if len(mm)==0 else int(np.bincount([sp[s] for s in y[mm]]).argmax())
print("grid_lab[13:16]:", grid_lab[13:16])