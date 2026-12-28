import numpy as np
from som_lab import load_iris, train_som, evaluate, distances, node_species
X, Xz, y = load_iris()
print("y counts", {v:int((y==v).sum()) for v in np.unique(y)})
# Hand-check seed42 setosa nodes
W,info=train_som(Xz,seed=42)
d2=distances(Xz,W)
assign=np.argmin(d2,axis=1)
print("seed42 assign setosa", np.unique(assign[assign==0], return_counts=True))
print("seed42 nodes_used", np.unique(assign))
print("first10 setosa indices", np.where(np.array_equal(assign,0[:30]))[0][:10])
# Check uniqueness per setosa node
uniques=np.unique(assign, return_counts=True)[0]
print("setosa node unique winners", {u:counts for u,counts in zip(np.unique(uniques), np.unique(uniques, return_counts=True)[1])})
print("node_species seed42", node_species(Xz,W,y)[:20])
W2,info2=train_som(Xz,seed=42)
print("W0 equal", np.array_equal(W2, W))
print("info W0 equal", np.array_equal(info['W0'], info2['W0']))
