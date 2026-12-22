import som_lab
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
r = som_lab.evaluate(Xz, W, y, 8, 5)
print("QE", round(r['qe'],4), "TE", round(r['te'],4), "nodes", r['nodes_used'], "purity", round(r['purity'],4))