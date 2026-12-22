import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
sp = {'setosa':0,'versicolor':1,'virginica':2}
W, _ = som_lab.train_som(Xz, rows=8, cols=5, seed=4)
bmu = np.argmin(som_lab.distances(Xz, W), axis=1)
grid_lab = np.empty(40, dtype=int)
for k in range(40):
    mm = bmu[bmu==k]
    if len(mm)==0:
        grid_lab[k] = -1
    else:
        labs = [sp[s] for s in y[mm]]
        grid_lab[k] = int(np.bincount(labs).argmax())
        if k in (13,14,15):
            print(k, "mm:", mm.tolist(), "labs:", labs, "bincount:", np.bincount(labs).tolist(), "label:", grid_lab[k])
print("grid_lab[13:16]:", grid_lab[13:16].tolist())