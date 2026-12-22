import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
W, _ = som_lab.train_som(Xz, rows=8, cols=5, seed=4)
bmu = np.argmin(som_lab.distances(Xz, W), axis=1)
m = bmu == 14
print("node 14 composition:", np.unique(y[m], return_counts=True))
print("which samples:", [(i, y[i]) for i in np.where(m)[0]])
print("setosa on node 14?:", np.sum(m & (y=='setosa')), " versicolor on node 14?:", np.sum(m & (y=='versicolor')))