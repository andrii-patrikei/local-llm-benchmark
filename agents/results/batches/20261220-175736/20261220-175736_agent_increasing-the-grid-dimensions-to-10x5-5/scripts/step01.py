import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, rows=8, cols=5, steps=10000, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline seed42:", {k: ev[k] for k in ['qe','te','nodes_used','nodes_total','purity']})
print("qe=%.4f te=%.4f" % (ev['qe'], ev['te']))