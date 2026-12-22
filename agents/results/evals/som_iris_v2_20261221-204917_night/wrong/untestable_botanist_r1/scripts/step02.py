import som_lab, numpy as np
from collections import Counter
X, Xz, y = som_lab.load_iris()
species = sorted(set(y)); print(species)

def confusion(W):
    d2 = som_lab.distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    # node majority species; ties -> 'tie'
    maj = np.empty(40, dtype=object)
    for node in np.unique(assign):
        _, counts = np.unique(y[assign == node], return_counts=True)
        names = np.unique(y[assign == node])
        if counts.max() > (counts == counts.max()).sum():  # unique winner
            maj[node] = names[counts.argmax()]
        else:
            maj[node] = 'tie'
    node_maj = maj[assign]
    wrong = node_maj != y
    pairs = Counter()
    for a, b in zip(y[wrong], node_maj[wrong]):
        pairs[(str(a), str(b))] += 1
    return int(wrong.sum()), pairs, node_maj

# sanity: baseline seed 42 purity 0.9667 -> 5 wrong samples
W, _ = som_lab.train_som(Xz, seed=42)
n_wrong, pairs, _ = confusion(W)
print("seed42 wrong:", n_wrong, pairs)

seeds = list(range(200))
Ws = som_lab.train_many(Xz, seeds)
tot = Counter(); counts = []
ties = 0
for W in Ws:
    nw, pr, nm = confusion(W)
    tot.update(pr); counts.append(nw); ties += (nm == 'tie').sum()
counts = np.array(counts)
print("mean wrong per seed: %.3f  sd %.3f  min %d max %d" % (counts.mean(), counts.std(ddof=1), counts.min(), counts.max()))
print("ties (node majority ambiguous) total:", ties)
print("total mismatched sample-seed assignments:", sum(tot.values()))
for k, v in sorted(tot.items(), key=lambda kv: -kv[1]):
    print(k, v, "%.1f%%" % (100*v/sum(tot.values())))
