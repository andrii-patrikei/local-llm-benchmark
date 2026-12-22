from som_lab import load_iris, train_som, distances
import numpy as np

X, Xz, y = load_iris()
Wd,_ = train_som(Xz, seed=0, init="data")
Wn,_ = train_som(Xz, seed=0, init="normal")
ad = np.argmin(distances(Xz,Wd),axis=1)
an = np.argmin(distances(Xz,Wn),axis=1)
print("assignments identical:", np.array_equal(ad,an))
used_d = set(ad.tolist()); used_n = set(an.tolist())
print("unused nodes (data):", sorted(set(range(40))-used_d), "(normal):", sorted(set(range(40))-used_n))
d = np.abs(Wd-Wn).max(axis=1)
print("max|dW| per node (top 6):", np.sort(d)[-6:])
print("max|dW| among used nodes:", d[list(used_d)].max())
print("max|dW| among unused nodes:", d[list(set(range(40))-used_d)].max())