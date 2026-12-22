import som_lab, numpy as np
from collections import Counter
X, Xz, y = som_lab.load_iris()
S = ['setosa','versicolor','virginica']
D = ((X[:,None,:]-X[None,:,:])**2).sum(axis=2); np.fill_diagonal(D, np.inf)
nn = np.argmin(D, axis=1)
print("1-NN label agreement per species (raw 4 features):")
for s in S:
    m = y==s; print("  %-10s %.1f%%" % (s, 100*(y[nn[m]]==s).mean()))
cm = np.zeros((3,3), int)
for i in range(len(y)): cm[S.index(str(y[i])), S.index(str(y[nn[i]))] if False else S.index(str(y[i])), S.index(str(y[nn[i]]))] += 1
print("1-NN confusion (rows=true, cols=predicted):"); print(cm)
Ws = som_lab.train_many(Xz, list(range(200)))
comp = Counter(); hits=[]
for si in range(200):
    W = Ws[si]
    d2 = som_lab.distances(Xz, W); assign = np.argmin(d2, axis=1)
    maj = {}
    for node in np.unique(assign):
        names, counts = np.unique(y[assign==node], return_counts=True)
        if (counts==counts.max()).sum()==1: maj[node]=names[counts.argmax()]
    for node in np.unique(assign):
        names, counts = np.unique(y[assign==node], return_counts=True)
        if (counts==counts.max()).sum() > 1:
            comp[tuple(sorted(zip(names.tolist(), counts.tolist())))] += int((assign==node).sum())
    for i in np.where(y=='setosa')[0]:
        node = assign[i]
        if node in maj and maj[node]=='versicolor':
            hits.append((si, int(i), X[i].round(2).tolist(), int((assign==node).sum())))
only_vv = all(set(n for k in comp for n,_ in k) <= {'versicolor','virginica'} for k in comp)
print("all ambiguous-majority nodes contain only versicolor+virginica:", only_vv, "| tied samples:", sum(comp.values()))
print("setosa in versicolor-majority node:", hits)
print("setosa petal width max:", X[y=='setosa'][:,3].max(), "overall versicolor min petal width:", X[y=='versicolor'][:,3].min())
