from som_lab import load_iris, train_som, evaluate
import numpy as np

X, Xz, y = load_iris()
Wd,_ = train_som(Xz, seed=1, init="data")
Wn,_ = train_som(Xz, seed=1, init="normal")
A, B = Wd.reshape(8,5,4), Wn.reshape(8,5,4)
print("rot180:", np.allclose(A, B[::-1,::-1], atol=1e-8))
print("eval data:", evaluate(Xz,Wd,y,8,5))
print("eval normal:", evaluate(Xz,Wn,y,8,5))
# try matching each normal node to its nearest data node
from som_lab import distances
d = distances(B.reshape(40,4), A.reshape(40,4))
match = np.argmin(d,axis=1)
print("nearest data node for each normal node:", match[:10])
print("is a permutation:", sorted(match.tolist())==list(range(40)))