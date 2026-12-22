import som_lab, numpy as np
from collections import Counter
X, Xz, y = som_lab.load_iris()

# --- reconcile step02 vs step08 on the SAME 200 baseline seeds ---
Ws200 = som_lab.train_many(Xz, list(range(200)))
def maj_old(W):   # step02 rule: counts.max() > (#tied maxima)
    d2 = som_lab.distances(Xz, W); assign = np.argmin(d2, axis=1); maj = {}
    for node in np.unique(assign):
        names, counts = np.unique(y[assign == node], return_counts=True)
        maj[node] = names[counts.argmax()] if counts.max() > (counts == counts.max()).sum() else 'tie'
    return assign, maj
def maj_new(W):   # correct: unique winner iff exactly one node reaches the max
    d2 = som_lab.distances(Xz, W); assign = np.argmin(d2, axis=1); maj = {}
    for node in np.unique(assign):
        names, counts = np.unique(y[assign == node], return_counts=True)
        if (counts == counts.max()).sum() == 1: maj[node] = names[counts.argmax()]
    return assign, maj
tie_old = tie_new = strict_old = strict_new = 0
for W in Ws200:
    a, m = maj_old(W);  tie_old  += sum(m[W and 0] is not None and 0 for _ in []) # placeholder
    a, m = maj_old(W)
    tie_old  += sum(1 for i in range(150) if m[a[i]] == 'tie')
    strict_old += sum(1 for i in range(150) if m[a[i]] != y[i])
    a, m = maj_new(W)
    tie_new  += sum(1 for i in range(150) if a[i] not in m)
    strict_new += sum(1 for i in range(150) if a[i] in m and m[a[i]] != y[i])
print("200 seeds: step02 rule -> tied samples %d, mismatches %d | correct rule -> tied samples %d, strict mismatches %d"
      % (tie_old, strict_old, tie_new, strict_new))

# --- 500 baseline seeds: per-pair split AND trace every setosa case ---
Ws500 = som_lab.train_many(Xz, list(range(500)))
pairs = Counter(); setosa_cases = []
for si, W in enumerate(Ws500):
    a, m = maj_new(W)
    for i in range(150):
        n = a[i]
        if n in m and m[n] != y[i]:
            pairs[(str(y[i]), str(m[n]))] += 1
            if str(y[i]) == 'setosa':
                setosa_cases.append((si, int(i), X[i].tolist(), int((a == n).sum()), sorted(np.unique(y[a == n]).tolist())))
tot = sum(pairs.values()); vv = sum(v for k, v in pairs.items() if set(k) <= {'versicolor','virginica'})
print("500 seeds: strict mismatches %d (%.2f/seed), vv share %d/%d = %.2f%%, setosa-involved %d"
      % (tot, tot/500, vv, tot, 100*vv/tot, tot-vv))
print("per-pair split:", dict(pairs))
print("distinct setosa samples among the %d cases: %s" % (tot-vv, sorted({c[1] for c in setosa_cases})))
for c in setosa_cases: print("  seed %d, sample %d, raw %s, node size %d, node species %s" % c)
# where do these setosa samples sit relative to the species ranges?
for feat, nm in [(2, 'petal length'), (3, 'petal width')]:
    s = X[y == 'setosa', feat]; v = X[y == 'versicolor', feat]
    print("%s: setosa min %.1f max %.1f | versicolor min %.1f max %.1f" % (nm, s.min(), s.max(), v.min(), v.max()))
