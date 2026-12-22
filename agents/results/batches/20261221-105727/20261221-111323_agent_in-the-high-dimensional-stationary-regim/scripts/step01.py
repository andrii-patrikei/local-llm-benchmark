import numpy as np, som_lab, inspect
X, Xz, y = som_lab.load_iris()
print("shapes", X.shape, Xz.shape, y.shape, np.unique(y, return_counts=True))
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline:", {k: (round(v,4) if isinstance(v,(int,float,np.floating)) else v) for k,v in ev.items()})
# tiny hand check of 3rd-NN distance
P = np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.],[3.,3.]])
D = np.sqrt(((P[:,None,:]-P[None,:,:])**2).sum(-1))
np.fill_diagonal(D, np.inf)
print("sorted dists row0:", np.round(np.sort(D[0]),3), "-> 3rd NN =", round(np.sort(D[0])[2],4), "expect sqrt2=1.4142")
print("sig train_som:", inspect.signature(som_lab.train_som))