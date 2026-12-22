import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline QE %.4f TE %.4f nodes %d purity %.4f" % (ev['qe'], ev['te'], ev['nodes_used'], ev['purity']))