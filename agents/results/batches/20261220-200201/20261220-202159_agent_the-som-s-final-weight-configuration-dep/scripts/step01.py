import numpy as np, inspect, som_lab
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
res = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline seed42: QE=%.4f TE=%.4f nodes=%d purity=%.4f" % (res['qe'], res['te'], res['nodes_used'], res['purity']))
print("sample_idx:", np.shape(info['sample_idx']), info['sample_idx'][:10])
print(inspect.getsource(som_lab.train_som))