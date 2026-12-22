import som_lab, numpy as np
from collections import Counter
X, Xz, y = som_lab.load_iris()
S = ['setosa','versicolor','virginica']
D = ((X[:,None,:]-X[None,:,:])**2).sum(axis=2); np.fill_diagonal(D, np.inf)
nn = np.argmin(D, axis=1)
for s in S:
    m = y==s
    print("1-NN agreement %-10s %.1f%%" % (s, 100*(y[nn[m]]==s).mean()))
cm = np.zeros((3,3), int)
for i in range(len(y)):
    cm[S.index(str(y[i])), S.index(str(y[nn[i]))] if False else S.index(str(y[i])), S.index(str(y[nn[i]))] if False else S.index(str(y[nn[i]))] += 1
print(cm)
