import som_lab, numpy as np
from collections import Counter
X, Xz, y = som_lab.load_iris()
Ws = som_lab.train_many(Xz, list(range(200)))
comp = Counter(); hits = []
for si in range(200):
    W = Ws[si]
    d2 = som_lab.distances(Xz, W); assign = np.argmin(d2, axis=1)
    maj = {}
    for node in np.unique(assign):
        names, counts = np.unique(y[assign==node], return_counts=True)
        if (counts==counts.max()).sum()==1:
            maj[node] = names[counts.argmax()]
    for node in np.unique(assign):
        names, counts = np.unique(y[assign==node], return_counts=True)
        if (counts==counts.max()).sum() > 1:
            key = tuple(sorted(zip(names.tolist(), counts.tolist())))
            comp[key] += int((assign==node).sum())
    for i in np.where(y=='setosa')[0]:
        node = assign[i]
        if node in maj and maj[node]=='versicolor':
            hits.append((si, int(i), X[i].tolist(), int((assign==node).sum())))
names_only = set()
for k in comp:
    for n, _ in k: names_only.add(n)
print("tie-node species present:", sorted(names_only), "| tied samples total:", sum(comp.values()))
print("top tie compositions:"); 
for k, v in comp.most_common(4): print("  ", k, v)
print("setosa in versicolor-majority node (seed, sample idx, raw features, node size):")
for h in hits: print("  ", h)
print("setosa petal width max:", X[y=='setosa'][:,3].max(), "| versicolor petal width min:", X[y=='versicolor'][:,3].min())
print("setosa petal length max:", X[y=='setosa'][:,2].max(), "| versicolor petal length min:", X[y=='versicolor'][:,2].min())
