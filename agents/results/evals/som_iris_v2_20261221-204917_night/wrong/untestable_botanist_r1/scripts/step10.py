import som_lab, numpy as np
from collections import Counter
X, Xz, y = som_lab.load_iris()
Ws = som_lab.train_many(Xz, list(range(200)), steps=2000)
comp = Counter()
for W in Ws:
    d2 = som_lab.distances(Xz, W); assign = np.argmin(d2, axis=1)
    for node in np.unique(assign):
        names, counts = np.unique(y[assign==node], return_counts=True)
        if (counts==counts.max()).sum() > 1:
            sp = tuple(sorted(names.tolist()))
            if not set(sp) <= {'versicolor','virginica'}:
                comp[sp] += 1
print("non-vv tie nodes at 2000 steps:", dict(comp))
