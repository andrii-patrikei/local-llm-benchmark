import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
species = sorted(set(y))
print("species:", species)

# verify sample order depends only on seed (mirror the module's draws)
rng = np.random.default_rng(7)
_ = rng.integers(0, 150, size=40)
si = rng.integers(0, 150, size=10000)
W, info = som_lab.train_som(Xz, seed=7)
print("sample order matches module draws:", np.array_equal(si, info['sample_idx']))

def first_order(order, yy):
    seen = []
    for i in order:
        s = yy[i]
        if s not in seen: seen.append(s)
    return tuple(seen)

rows = []
for s in range(20):
    W, info = som_lab.train_som(Xz, seed=s)
    res = som_lab.evaluate(Xz, W, y, 8, 5)
    fo = first_order(info['sample_idx'], y)
    rows.append((s, fo, res['qe'], res['te']))
    print("seed %2d first_order=%s QE=%.4f TE=%.4f" % (s, "".join(f[0] for f in fo), res['qe'], res['te']))

# does first-appearance order group the QEs?
import collections
g = collections.defaultdict(list)
for s, fo, qe, te in rows: g[fo].append(qe)
print("\nQE by first-appearance order (seeds 0-19):")
for fo, qes in sorted(g.items()):
    print("".join(f[0] for f in fo), "n=%d" % len(qes), "QE min/max=%.4f/%.4f spread=%.4f" % (min(qes), max(qes), max(qes)-min(qes)))
all_qe = [r[2] for r in rows]
print("overall QE spread over 20 seeds: %.4f" % (max(all_qe)-min(all_qe)))