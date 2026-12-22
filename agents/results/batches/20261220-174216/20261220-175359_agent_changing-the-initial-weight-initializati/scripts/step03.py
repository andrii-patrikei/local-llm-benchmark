import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
for seed in [0, 3, 9, 42]:
    Wd,_ = som_lab.train_som(Xz, seed=seed, init="data")
    Wn,_ = som_lab.train_som(Xz, seed=seed, init="normal")
    d = np.abs(Wd - Wn)
    print(seed, "max |dW| = %.3e, mean = %.3e" % (d.max(), d.mean()))