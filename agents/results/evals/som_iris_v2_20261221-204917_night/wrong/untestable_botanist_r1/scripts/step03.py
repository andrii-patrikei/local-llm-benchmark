import som_lab, numpy as np
from collections import Counter
X, Xz, y = som_lab.load_iris()
S = ['setosa','versicolor','virginica']

def analyze(W):
    d2 = som_lab.distances(Xz, W); assign = np.argmin(d2, axis=1)
    maj = np.array([None]*40, dtype=object); tie = np.zeros(40, bool)
    for node in np.unique(assign):
        names, counts = np.unique(y[assign == node], return_counts=True)
        mx = counts.max()
        if (counts == mx).sum() == 1: maj[node] = names[counts.argmax()]
        else: tie[node] = True
    nm = maj[assign]
    strict_wrong = ~tie[assign] & (nm != y)
    # tie composition per sample
    tcomp = Counter()
    for node in np.unique(assign[tie[assign]]):
        names, counts = np.unique(y[assign == node], return_counts=True)
        tcomp[tuple(sorted(zip(names.tolist(), counts.tolist())))] += int((assign == node).sum())
    return strict_wrong, tcomp

seeds = range(200); Ws = som_lab.train_many(Xz, list(seeds))
pairs = Counter(); per_species_wrong = Counter(); per_species_n = Counter(); ties = Counter()
for W in Ws:
    sw, tc = analyze(W)
    for a, b in zip(y[sw], np.array([maj_name for maj_name in []]) if False else [None]*0): pass
    pairs.update(zip(y[sw], [None]*0)) if False else None
    for i in np.where(sw)[0]:
        d2 = som_lab.distances(Xz, W)  # recompute cheap? avoid: do below
    per_species_n.update([str(s) for s in y])
    for i in np.where(sw)[0]:
        per_species_wrong[str(y[i])] += 1
    ties.update(tc)
# recompute pairs properly in one pass
pairs = Counter()
for W in Ws:
    d2 = som_lab.distances(Xz, W); assign = np.argmin(d2, axis=1)
    maj = {}
    for node in np.unique(assign):
        names, counts = np.unique(y[assign == node], return_counts=True)
        if (counts == counts.max()).sum() == 1: maj[node] = names[counts.argmax()]
    for i in range(len(y)):
        node = assign[i]
        if node in maj and maj[node] != y[i]:
            pairs[(str(y[i]), str(maj[node]))] += 1
print("strict-majority wrong pairs (200 seeds, 1905 samples each):")
tot = sum(pairs.values())
for k,v in sorted(pairs.items(), key=lambda kv:-kv[1]): print(" ", k, v, "%.1f%%"%(100*v/tot))
print("total strict-wrong:", tot, "= %.2f per seed" % (tot/200))
print("strict-wrong rate per species:")
for s in S: print("  %-10s %d/%d = %.2f%%" % (s, per_species_wrong[s], per_species_n[s], 100*per_species_wrong[s]/per_species_n[s]))
print("top tie-node compositions (samples in ambiguous-majority nodes):")
for k,v in ties.most_common(6): print("  ", k, v)

# independent botanist-confusion proxy: leave-one-out 1-NN in raw 4 features
from scipy_stub import *  # placeholder - do manual
D = ((X[:,None,:]-X[None,:,:])**2).sum(axis=2)
np.fill_diagonal(D, np.inf)
nn = np.argmin(D, axis=1)
print("1-NN label agreement per species (raw features):")
for s in S:
    m = y==s; print("  %-10s %.1f%%" % (s, 100*(y[nn[m]]==s).mean()))
