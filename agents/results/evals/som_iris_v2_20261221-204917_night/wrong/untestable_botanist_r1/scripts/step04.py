import som_lab, numpy as np
from collections import Counter
X, Xz, y = som_lab.load_iris()
S = ['setosa','versicolor','virginica']
D = ((X[:,None,:]-X[None,:,:])**2).sum(axis=2); np.fill_diagonal(D, np.inf)
nn = np.argmin(D, axis=1)
print("1-NN label agreement per species (raw 4 features):")
for s in S:
    m = y==s; print("  %-10s %.1f%%" % (s, 100*(y[nn[m]]==s).mean()))
print("1-NN confusion matrix (row=true):")
cm = np.zeros((3,3), int)
for i in range(len(y)): cm[S.index(y[i]), S.index(y[nn[i])]] += 1
print(cm)
# tie composition check over 200 seeds
Ws = som_lab.train_many(Xz, list(range(200)))
comp = Counter()
for W in Ws:
    d2 = som_lab.distances(Xz, W); assign = np.argmin(d2, axis=1)
    for node in np.unique(assign):
        names, counts = np.unique(y[assign==node], return_counts=True)
        if (counts==counts.max()).sum() > 1:
            comp[tuple(sorted(zip(names.tolist(), counts.tolist())))] += int((assign==node).sum())
only_vv = all(set(k[0] for k in comp) <= {'versicolor','virginica'} for k in comp)
print("all ambiguous-majority nodes contain only versicolor+virginica:", only_vv, " total tied samples:", sum(comp.values()))
# where do the 2 setosa->versicolor cases come from?
hits=[]
for si, s in enumerate(range(200)):
    d2 = som_lab.distances(Xz, Ws[si]); assign = np.argmin(d2, axis=1)
    maj={}
    for node in np.unique(assign):
        names, counts = np.unique(y[assign==node], return_counts=True)
        if (counts==counts.max()).sum()==1: maj[node]=names[counts.argmax()]
    for i in np.where(y=='setosa')[0]:
        node=assign[i]
        if node in maj and maj[node]=='versicolor':
            hits.append((s, i, X[i], (assign==node).sum()))
print("setosa samples placed in a versicolor-majority node:", hits)
print("setosa raw feature means:", X[y=='setosa'].mean(0).round(2), " sd:", X[y=='setosa'].std(0).round(2))
print("most extreme setosa in petal width:", np.argsort(X[y=='setosa'][:,3])[:3], X[y=='setosa'][np.argsort(X[y=='setosa'][:,3])[:3],3])
