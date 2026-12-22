import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5
sp = {'setosa':0,'versicolor':1,'virginica':2}

W, _ = som_lab.train_som(Xz, rows=rows, cols=cols, seed=4)
bmu = np.argmin(som_lab.distances(Xz, W), axis=1)
grid_lab = np.empty(rows*cols, dtype=int)
for k in range(rows*cols):
    m = bmu[bmu==k]
    grid_lab[k] = -1 if len(m)==0 else np.bincount([sp[s] for s in y[m]]).argmax()
print("label of node 14:", grid_lab[14])
setosa_idx = np.where(y=='setosa')[0]
stray = [(i, int(bmu[i]), int(grid_lab[bmu[i]])) for i in setosa_idx if grid_lab[bmu[i]] != 0]
print("stray setosa samples:", stray)