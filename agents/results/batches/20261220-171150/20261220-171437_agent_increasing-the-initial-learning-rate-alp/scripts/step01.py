import som_lab
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print(ev)
print("QE %.4f TE %.4f" % (ev["qe"], ev["te"]))