import numpy as np, som_lab
X,Xz,y=som_lab.load_iris()
# Leave-one-out 1-NN in z-scored feature space (no SOM)
d2=((Xz[:,None,:]-Xz[None,:,:])**2).sum(axis=2)
np.fill_diagonal(d2, np.inf)
pred=y[np.argmin(d2,axis=1)]
from collections import Counter
pairs=Counter((t,p) for t,p in zip(y,pred) if t!=p)
print('LOO 1NN errors', int(np.sum(pred!=y)), 'pairs', dict(pairs))
print('by true', {s:int(np.sum((y==s)&(pred!=s))) for s in np.unique(y)})
# setosa separability: max setosa feature vs others? show centroid distances
for s in np.unique(y):
    print(s, 'centroid', np.round(Xz[y==s].mean(axis=0),3))
