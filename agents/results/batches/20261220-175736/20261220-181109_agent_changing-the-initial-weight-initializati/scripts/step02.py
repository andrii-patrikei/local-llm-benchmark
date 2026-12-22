import numpy as np
import som_lab
X, Xz, y = som_lab.load_iris()
te_d, te_n = [], []
for s in range(10, 20):
    Wd, _ = som_lab.train_som(Xz, seed=s, init="data")
    Wn, _ = som_lab.train_som(Xz, seed=s, init="normal")
    te_d.append(som_lab.evaluate(Xz, Wd, y, 8, 5)["te"])
    te_n.append(som_lab.evaluate(Xz, Wn, y, 8, 5)["te"])
te_d = np.array(te_d); te_n = np.array(te_n)
print("seeds 10-19: TE data mean=%.4f, normal mean=%.4f, max abs diff=%.2e" %
      (te_d.mean(), te_n.mean(), np.abs(te_n-te_d).max()))
print("per-seed TE data:", np.round(te_d,4).tolist())
print("per-seed TE normal:", np.round(te_n,4).tolist())