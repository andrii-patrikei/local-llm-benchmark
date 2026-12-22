import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42, record_every=0)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print("QE %.4f  TE %.4f  nodes_used %d/%d  purity %.4f" % (ev['qe'], ev['te'], ev['nodes_used'], ev['nodes_total'], ev['purity']))