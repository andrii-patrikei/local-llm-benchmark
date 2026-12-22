import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()

# Baseline
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline QE %.4f TE %.4f used %d purity %.4f" % (ev["qe"], ev["te"], ev["nodes_used"], ev["purity"]))

species = np.array([s for s in y])  # check ordering
uniq, cnt = np.unique(y, return_counts=True)
print("species:", dict(zip(uniq.tolist(), cnt.tolist())))