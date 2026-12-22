import som_lab, numpy as np
from collections import Counter
X, Xz, y = som_lab.load_iris()
S = ['setosa','versicolor','virginica']
idx = {s: k for k, s in enumerate(S)}
D = ((X[:,None,:]-X[None,:,:])**2).sum(axis=2)
np.fill_diagonal(D, np.inf)
nn = np.argmin(D, axis=1)
for s in S:
    m = y==s
    agree = (nn[m] == np.where(m)[0]).mean()  # labels equal by index? no: compare labels
    agree = (y[nn[m]] == s).mean()
    print("1NN agreement %-10s %.1f%%" % (s, 100*agree))
cm = np.zeros((3,3), dtype=int)
for i in range(len(y)):
    cm[idx[str(y[i])], idx[str(y[nn[i]])]] += 1
print("1NN confusion rows=true cols=pred:"); print(cm)
