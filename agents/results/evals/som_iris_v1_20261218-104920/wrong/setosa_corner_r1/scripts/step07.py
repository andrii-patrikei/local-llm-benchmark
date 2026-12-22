import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
sp = {'setosa':0,'versicolor':1,'virginica':2}
W, _ = som_lab.train_som(Xz, rows=8, cols=5, seed=4)
d2 = som_lab.distances(Xz, W)
bmu = np.argmin(d2, axis=1)
m = bmu == 14
labels = [sp[s] for s in y[m]]
print("y[m]:", y[m], "-> labels:", labels, "bincount:", np.bincount(labels), "argmax:", np.bincount(labels).argmax())
print("bmu[41]:", bmu[41], "y[41]:", y[41])
grid_lab = np.empty(40, dtype=int)
for k in range(40):
    mm = bmu[bmu==k]
    grid_lab[k] = -1 if len(mm)==0 else int(np.bincount([sp[s] for s in y[mm]]).argmax())
print("grid_lab[14]:", grid_lab[14])
print("setosa samples on non-setosa-majority nodes:", int(sum(1 for i in np.where(y=='setosa')[0] if grid_lab[bmu[i]] != 0)))