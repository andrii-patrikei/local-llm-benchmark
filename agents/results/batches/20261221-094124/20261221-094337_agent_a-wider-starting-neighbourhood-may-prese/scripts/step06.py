import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, sigma=(5.0,0.5), seed=3)
d2 = som_lab.distances(Xz, W)
assign = np.argmin(d2, axis=1)
maj = np.empty(40, dtype=object)
for node in np.unique(assign):
    _, c = np.unique(y[assign == node], return_counts=True)
    maj[node] = y[assign == node][np.argmax(c)]
print("restrict=False branch value:", float((maj[assign] == y).mean()))
print("evaluate purity          :", som_lab.evaluate(Xz, W, y, 8, 5)['purity'])