import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
res = som_lab.evaluate(Xz, W, y, 8, 5)
print("QE=%.4f TE=%.4f nodes=%d/%d purity=%.4f" % (res['qe'], res['te'], res['nodes_used'], res['nodes_total'], res['purity']))