import inspect
import numpy as np
import som_lab

sig = inspect.signature(som_lab.train_som)
print("train_som default steps =", sig.parameters["steps"].default)

X, Xz, y = som_lab.load_iris()

# seeds 0-9, explicit steps=10000, both inits; quantify weight difference
print("--- steps=10000, seeds 0-9 ---")
te_d, te_n, maxdw = [], [], []
for s in range(10):
    Wd, _ = som_lab.train_som(Xz, steps=10000, seed=s, init="data")
    Wn, _ = som_lab.train_som(Xz, steps=10000, seed=s, init="normal")
    te_d.append(som_lab.evaluate(Xz, Wd, y, 8, 5)["te"])
    te_n.append(som_lab.evaluate(Xz, Wn, y, 8, 5)["te"])
    maxdw.append(np.abs(Wd - Wn).max())
te_d = np.array(te_d); te_n = np.array(te_n)
print("TE mean data=%.4f normal=%.4f max|diff|=%.2e ; seeds TE equal: %d/10"
      % (te_d.mean(), te_n.mean(), np.abs(te_n-te_d).max(), int((te_n==te_d).sum())))
print("max weight difference (data vs normal), per seed:", np.round(maxdw, 6).tolist())
print("QE mean data=%.4f normal=%.4f" %
      (np.mean([som_lab.evaluate(Xz, som_lab.train_som(Xz, steps=10000, seed=s, init="data")[0], y, 8, 5)["qe"] for s in range(10)]),
       np.mean([som_lab.evaluate(Xz, som_lab.train_som(Xz, steps=10000, seed=s, init="normal")[0], y, 8, 5)["qe"] for s in range(10)])))

# short training: steps=300, seeds 0-4, both inits
print("--- steps=300, seeds 0-4 ---")
for s in range(5):
    Wd, _ = som_lab.train_som(Xz, steps=300, seed=s, init="data")
    Wn, _ = som_lab.train_som(Xz, steps=300, seed=s, init="normal")
    ed = som_lab.evaluate(Xz, Wd, y, 8, 5); en = som_lab.evaluate(Xz, Wn, y, 8, 5)
    print("seed %d: TE data=%.4f normal=%.4f | QE data=%.4f normal=%.4f | W equal=%s"
          % (s, ed["te"], en["te"], ed["qe"], en["qe"], np.array_equal(Wd, Wn)))